# Chapter 46: The Hugging Face ecosystem end to end: hub, datasets, tokenizers, transformers, accelerate, peft, trl

> **Level:** 301. Assumes Chapters 11, 14, 17, 19, 24 and Part III; this is Part V, Going deeper.
> **Goal:** Rebuild the tutorial's data, tokenization, supervised fine-tuning, adapters, preference training and verifiable-reward training with standard libraries, while being able to explain the work those libraries perform.
> **Code:** `code/hf/{build_sft_dataset.py, train_tokenizer_hf.py, trainer_sft.py, peft_lora.py, trl_sft_dpo_grpo.py, safetensors_reader.py, inspect_hf.py, compare_ch24.py, test_hf.py}`. Artifacts and full logs: `runs/46/`. · notebook: [notebooks/nb46_huggingface_ecosystem.ipynb](../notebooks/nb46_huggingface_ecosystem.ipynb)

---

The Hub versions files; Datasets presents records; Tokenizers maps text to IDs; Transformers constructs and runs networks; Accelerate organizes workers/devices; PEFT changes trainable parameters; TRL supplies post-training objectives. Each owns a distinct transformation. We will inspect those boundaries rather than treating one successful import as an end-to-end proof.

We use the sorting world from [Chapter 24](24_post_training.md). A prompt asks to sort digits, including repeated digits. A demonstration contains the exact answer. A preference pair contains two sampled answers and the lazy rater's choice. A reward checker compares the generated answer with the exact sorted input. Keeping these distinctions visible is more educational than replacing them with unrelated internet datasets.

All measured outputs below are **[run on the Spark]**, on Linux `example-gpu-host`, aarch64, using the shared `.venv`. CPU demonstrations also ran on that host. A sandbox-level driver check failed; a host-level check succeeded. That difference describes shell visibility, not a driver installation problem. No packages were installed, no authentication was performed, and no cloud instance or container was created. The scripts live in `code/hf/`. The author's runs wrote under `runs/46/`, so some pasted outputs show `runs/46/` paths where your commands use `work/chapters/ch46/`.

Every GPU command uses `flock` outside `timeout`. The shell opens the lock file; the kernel grants an advisory exclusive lock on its inode; only then does `timeout` launch the child and start its clock. Another cooperating caller waits before starting its own timeout. A lock is **advisory**: it coordinates participating jobs rather than preventing all possible GPU use. The outer shell's output redirection creates the log even while the job waits. An empty log therefore does not establish that training has started.

### 🧠 Think: the question behind this chapter

Does your library optimize the answer you think it does? [Ouyang and colleagues](../paper/explainers/ouyang_instructgpt_2203.02155.md) distinguished text continuation from instruction-following behavior and changed its training signal. That makes the supervised target boundary consequential. The tempting prior is that a plausible chat string and successful Trainer call establish correct supervision. Here we trace a real tokenizer and collator into the causal loss, testing what happens when the same token ID means both padding and a genuine end.

Prediction: ____ (write it in your log before continuing). Two sorting examples are padded with the end-of-sequence ID. Write how many genuine end targets stay supervised under (a) position-based masking and (b) masking every occurrence of the pad ID; whether the direct gradient at the end-predicting positions in (b) will be exactly zero, smaller, or unchanged; and how much you expect the scalar loss to change, in nats.

## 46.1 The map: repositories, files, revisions and cache

> **Mental model — what/why/how**
>
> ```text
> Python call or hf CLI
>     -> huggingface_hub -> HTTPS metadata/file request -> Hub repository
>                              |
>                              v
>     local refs -> revision snapshot -> symlink -> content blob
>                              |
>                              v
>                    config/tokenizer/weight reader
> ```
>
> **What:** A Hub model is a versioned collection of files that a library interprets.
>
> **Why:** This replaces the misconception that downloading a model automatically runs inference or obtains an executable intelligence service.
>
> **How to prove it:** The next command resolves a cached configuration file, follows its symlink, and separately queries public repository metadata. The model weights are never loaded. It also checks only the presence of an environment token, without printing credentials.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/hf/inspect_hf.py hub
```

**[run on the Spark; stdout excerpt]**

```text
host example-gpu-host architecture aarch64
snapshot 607a30d783dfa663caf39e06633721c8d4cfcd7e symlink True
blob 10c66461e4c109db5a2196bff4bb59be30396ed8 config bytes 665
HF_TOKEN present False
API id openai-community/gpt2 revision 607a30d783dfa663caf39e06633721c8d4cfcd7e gated False
```

A **repository** is a named collection with change history. Model repositories hold network artifacts; dataset repositories hold data; **Spaces** host demonstration applications. A **model card**, normally the README, explains provenance, uses and limitations. Inspect the evidence behind its claims. **[from docs]**: [repositories](https://huggingface.co/docs/hub/repositories), [cards](https://huggingface.co/docs/hub/model-cards).

A **revision** identifies repository state. `main` can move; a commit fixes file versions. The measured revision is already cached here. Pin tokenizer and weight revisions together because changed IDs select different embedding rows.

What actually happens in the central command? Python locates the installed Hub package through the venv's import path. `hf_hub_download(..., local_files_only=True)` looks for the named repository, revision and filename in the local cache. It returns a path; it does not parse the model configuration. `Path.is_symlink()` asks the filesystem about that directory entry. `Path.resolve()` follows the entry to the actual blob. The separate `HfApi.model_info` call creates an HTTPS request for metadata, with `token=False` explicitly requesting anonymous access. The server returns repository information, and Python prints selected fields. Reading metadata and reading weight bytes are different operations.

A **ref** records a resolved commit; a **snapshot** presents its filenames; a **blob** stores shared contents. Our symlink proves that separation. Do not delete arbitrary blobs that snapshots still reference. **[from docs]**: [cache layout](https://huggingface.co/docs/huggingface_hub/guides/manage-cache); see [Chapter 29.8](29_nvidia_dev_environment.md#298-project-hygiene-for-ml-experiments).

`HF_HOME` selects the Hugging Face state root; `HF_HUB_CACHE` can select the Hub cache separately. Export them before launching Python: the child receives an environment snapshot, not live updates from its parent. Our narrower dataset `cache_dir=` keeps new files under the chapter directory. **[from docs]**: [environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables).

A **gated model** requires an account access grant. A token identifies permitted actions; it does not bypass the gate. Missing `HF_TOKEN` establishes only that this environment variable is absent, not that no saved credential exists. **[from docs]**: [gated models](https://huggingface.co/docs/hub/models-gated).

`hf auth login` interactively enters a token into the CLI credential workflow. We did not run it because the required environment token was absent. Never print credentials through shell tracing or paste them into the tutorial. **[from docs]**: [authentication](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-auth-login).

## 46.2 Datasets: records, Arrow and iterable streams

> **Mental model — what/why/how**
>
> ```text
> Ch24 seeded list generator -> prompt/completion Python records
>     -> Dataset -> Arrow columns -> saved Arrow file
>                                       |
>                             mmap virtual address mapping
>                                       |
>                          row selection -> torch formatting
> JSONL file -> streaming reader -> next record -> next record ...
> ```
>
> **What:** A Dataset is a record interface backed by a storage representation; a streaming dataset is a recipe for yielding records.
>
> **Why:** This replaces “the whole dataset is a list of GPU tensors” and “streaming is ordinary random access with a smaller cache.”
>
> **How to prove it:** Build and save the original SFT examples, reload them, inspect the backing table, and read this process's `/proc/self/maps`. Then compare the first streamed record with the first indexed record.

The command writes only this chapter's datasets, JSONL file and local data cache, under `work/chapters/ch46/` (`--out` chooses another folder; the author's copies are in `runs/46/`). **JSONL** means one JSON record per line. It is a convenient interchange format because a reader can process each line separately.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl \
  CUDA_VISIBLE_DEVICES='' .venv/bin/python code/hf/build_sft_dataset.py
```

**[run on the Spark; stdout excerpts, progress bars omitted]**

```text
rows 256 first {'prompt': 'sort 5 7 9 0', 'completion': '0 5 7 9', 'digits': [5, 7, 9, 0]}
filter length=3 63 shard 64
concat 512 interleave 512
storage MemoryMappedTable cache files 1
stream class IterableDataset first equal True
torch digits [5, 7, 9, 0]
Arrow mappings 1
preferences 2324 train 1836
preference first {'prompt': 'sort 7 9 7 2 3', 'chosen': '2 3 7 8', 'rejected': '3 2 5 7 8', 'prompt_index': 5, 'split': 'train'}
original split duplicate prompt strings 9
```

The bridge imports Chapter 24's existing `random_list`, `sort_prompt` and `sort_answer` functions. It uses the same SFT generator seed and example count. It stores the digits as an additional field so we can audit the answer without reparsing the prompt. The first example's output is evidence of a useful distinction: record fields are ordinary logical values; the dataset need not know what model will later use them.

```python
lists = [old.random_list(rng) for _ in range(n)]
records = [dict(prompt=old.sort_prompt(xs),
                completion=old.sort_answer(xs), digits=xs) for xs in lists]
dataset = Dataset.from_list(records)
```

The generator produces lists, the dictionary names each field, and `Dataset.from_list` creates a table. No CUDA tensor is allocated. `set_format("torch", columns=["digits"])` later changes returned values to CPU tensors without rewriting the saved data.

**Arrow** is a column-oriented representation: values in a field are stored together, with offsets and validity information where needed. A row-oriented Python list of dictionaries repeats object-management overhead. Arrow makes many scans and batch conversions more direct. **Memory mapping**, or `mmap`, lets the operating system associate a file's ranges with a process's virtual address space. Pages can be brought into physical memory as they are accessed. It does not make disk latency vanish or force every byte to stay resident. The measured `MemoryMappedTable` and Arrow mapping line prove the saved dataset is using this path. Mapping behavior is also **[from docs]**: [Datasets and Arrow](https://huggingface.co/docs/datasets/about_arrow).

Step by step, `save_to_disk` writes the table and metadata to the chapter directory. `load_from_disk` reads the metadata and opens the Arrow storage. The OS creates a mapping. Indexed row access selects field values from the table, including any active row-index mapping. Formatting converts selected values to the requested Python, NumPy or torch representation. The `set_format` setting changes those returns; the saved file is not rewritten by that call. A DataLoader or Trainer later collates returned rows into batches and moves tensors to a device.

`map` applies a transformation and can add or replace fields. Our transformation computes `n_digits`. `filter` retains rows that satisfy a condition. Our condition tests the length, so it does not secretly train on the correct answer. `shard(num_shards=4, index=0)` selects one partition. The measured shard size follows from distributing the measured example count across the requested partitions; it is a partition of the data, not a smaller vocabulary. The scripts specify the actual values, rather than relying on an undocumented default.

Filtering may produce row indices; mapping may materialize new Arrow storage with a transformation **fingerprint**. That cache identifier avoids repeated work, but provenance still needs the generator seed, code, input revision and split policy. **[from docs]**: [processing datasets](https://huggingface.co/docs/datasets/process).

`concatenate_datasets` appends compatible sources; `interleave_datasets` alternates or samples from them. Our equal-length sources produce the printed lengths. For unequal sources, explicitly choose whether exhaustion stops iteration or shorter sources are revisited; mixing probabilities alone do not determine final counts.

The local streaming reader yields an `IterableDataset`: records are obtained through iteration, not ordinary table indexing. Map/filter operations execute as records are consumed; shuffle uses a buffer. This test does not establish remote throughput. **[from docs]**: [streaming](https://huggingface.co/docs/datasets/stream).

The preference extraction requires Chapter 24’s sample cache. The initial full reruns hit their CPU timeout and are archived as partial attempts; a bounded cache/bootstrap run then completed with the existing cached states. This command stops after the reward-model stage, before its long evaluation/RL tail. On a fresh clone it must also build base/SFT state, so check the timeout result before proceeding.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl \
  CUDA_VISIBLE_DEVICES='' timeout 180 .venv/bin/python code/16_post_training.py \
  --cache work/chapters/ch46/ch24 --stop-after rm
```

**[run on the Spark; completed cached-run stdout excerpt]**

```text
   (loaded cached base model)
   (loaded cached SFT model)
   2324 pairs with a preference, 6892 ties dropped; train 1836 pairs (prompts 1-1228) / held-out 488 pairs (the other 308 prompts)
[3s elapsed]
```

Run that bootstrap before the dataset command when the cache does not yet exist. The bridge looks for the cache in `work/chapters/ch46/ch24` first, then in `runs/46/ch24`. Then it can save `work/chapters/ch46/preferences` for DPO (the author's copy is the tracked `runs/46/preferences`).

The preference bridge reads Chapter 24’s actual sample cache, decodes with its original tokenizer, reapplies the lazy sortedness rater, and preserves the sampled-index split. Replacing these samples with “correct versus reversed” answers would change the experiment. The printed chosen answer is sorted but contains wrong digits.

## 46.3 Tokenizers: text boundaries are part of the objective

> **Mental model — what/why/how**
>
> ```text
> raw Unicode text -> byte-level pre-tokenizer -> BPE merge rules -> IDs
> messages -> chat template -> serialized text --------------------^
> prompt prefix length + full IDs -> completion target mask
> IDs -> decoder -> reconstructed text
> ```
>
> **What:** A tokenizer is a reversible text-to-ID convention plus segmentation rules; a chat template serializes roles before tokenization.
>
> **Why:** This replaces “BPE is the model,” “role dictionaries go directly into attention,” and “a correct answer string automatically gives a correct loss mask.”
>
> **How to prove it:** Train both implementations on the same paper text, inspect their tokens and Unicode round trips, then print the actual labels used by completion-masked training.

The tokenizer command writes its artifact to `work/chapters/ch46/tokenizer/`; the mask command uses CPU objects. **Rust** is the compiled implementation language of the backend. Python passes options/data into that implementation rather than executing the merge loop itself.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/hf/train_tokenizer_hf.py
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/hf/inspect_hf.py mask
```

**[run on the Spark; stdout excerpts]**

```text
Rust train 0.045729s vocab 512; Python train 1.094455s vocab 512
Rust tokens ['A', 't', 'tention', 'Ġis', 'Ġall', 'Ġ', 'y', 'o', 'u', 'Ġne', 'ed', '.']
Python tokens ['Attention</w>', ' ', 'is</w>', ' ', 'all</w>', ' ', 'y', 'ou', '</w>', ' ', 'ne', 'ed', '.</w>']
Unicode roundtrip True
chat <|user|>sort 4 1 3<|assistant|>1 3 4<|end|>
pad/end ids 0 3
tokens ['<|user|>', 'sort', 'Ġ4', 'Ġ1', 'Ġ3', '<|assistant|>', '1', 'Ġ3', 'Ġ4', '<|end|>']
labels [-100, -100, -100, -100, -100, -100, 21, 270, 266, 3]
batch shape [2, 12] supervised 9
eos supervised True
masked CE 1.0397207736968994 denominator 2
```

Byte-pair encoding, **BPE**, repeatedly merges frequently adjacent units into vocabulary entries. [Chapter 14.2](14_tokenization_from_scratch.md#142-the-bpe-training-algorithm-step-by-step) exposed that loop. Here the Rust library supplies implementations, serialization, token-boundary handling and a fast execution path. **ByteLevel** pre-tokenization begins from a representation of UTF-8 bytes, rather than assuming the training text already contains every future Unicode character. Including the ByteLevel alphabet in training supplies those initial byte symbols. The successful accented-character, emoji and indentation round trip is a concrete check on that choice.

```python
backend = Tokenizer(models.BPE(unk_token="<|unk|>"))
backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
backend.decoder = decoders.ByteLevel()
backend.train_from_iterator(texts, trainer)
```

The BPE model owns learned merges; ByteLevel supplies initial pieces, with no invented prefix space; the decoder reconstructs text; training consumes the iterator. Our trainer supplies the full byte alphabet, special tokens and vocabulary budget. **[from docs]**: [pipeline](https://huggingface.co/docs/tokenizers/main/en/pipeline).

The timings compare these implementations on this input, not language runtimes in isolation. Their pre-tokenizers, boundary conventions and initial vocabularies differ. Equal vocabulary budgets do not imply equal token meanings; the printed pieces prove this. For a larger SentencePiece BPE trained on real corpus text, see Chapter 39.5.

A **special token** represents a structural event rather than ordinary text: a user-role boundary, assistant-role boundary, end of response, padding or unknown input. Registering a special token changes tokenizer state. If a pretrained model lacks its embedding row, resize the model's token embeddings before using the new identifier. Resizing creates new rows; it does not make the pretrained network understand the new role convention. Our GPT-2 experiment learns a deliberately new convention, which explains why its initial chat-format loss can be much worse than ordinary pretrained-language loss.

`PreTrainedTokenizerFast` adapts the Rust backend to Transformers. Its chat template is a Jinja text-rendering program. Training includes the answer and end marker; `add_generation_prompt=True` emits only the assistant prefix. Keep a pretrained instruct model’s own published template. **[from docs]**: [chat templates](https://huggingface.co/docs/transformers/chat_templating).

What happens during `apply_chat_template`? The template engine receives the role/content dictionaries and special-token variables. It renders a single string. If tokenization is requested, the tokenizer backend then converts that string to identifiers. Attention sees those identifiers through embeddings; it does not see a Python dictionary or an independent “role channel.” The role behavior comes from learning patterns in that serialization. Adding a different newline or duplicating an end token changes the actual sequence.

The SFT loss supervises the **targets** corresponding to answer tokens and the end token. It ignores user text, role markers and padded positions by assigning the PyTorch ignored-target sentinel `-100` to their labels. Let $p_t$ be the model's probability of the correct token at target position $t$, let $m_t$ be the inclusion mask, and let $N=\sum_t m_t$ count supervised targets. Then

$$\mathcal L=-\frac{1}{N}\sum_t m_t\log p_t.$$

The measured arithmetic example uses two supervised targets with probabilities $0.5$ and $0.25$. Their negative logs sum to the total surprise; dividing by the measured denominator gives the printed loss. Ignored prompt tokens contribute neither a loss term nor the denominator. In a causal model the logits at the preceding position predict the next target. Our stored label sequence has the same alignment as `input_ids`; Transformers performs the causal shift inside its loss implementation. Do not shift those labels again. The printed first unmasked target sits after the assistant marker.

We validate two boundaries: the full rendered text must extend the generation prompt, and the full token list must start with the tokenized prompt. The second check matters because tokenizing pieces separately can otherwise split a merge that tokenization of the joined string would retain. A role marker registered as a special token helps create a stable boundary; the assertion proves it for each example rather than assuming it.

**Padding** adds filler positions so variable-length sequences form a rectangular batch. Right padding is convenient for our supervised batches. For batched decoder-only generation we temporarily use left padding, so each sequence's real prompt ends at the batch's final prompt position. An **attention mask** distinguishes real input positions from padding; a **loss mask** distinguishes supervised targets from ignored targets. These answer different questions. A prompt is attended to even though it is not a supervised target.

GPT-2 has no dedicated pad token in this example, so we use its end token as the padding value. That is safe only with the explicit masks used here. A collator that masks every occurrence of the pad identifier would also erase the real end-of-response target. Our collator masks by position and length, and a regression test checks the collision explicitly. The model needs to learn when to stop, so preserving the genuine end target is part of the task definition. This is the 🧠 question in its smallest form: does the library optimize the answer you think it does? Reading the collator cannot settle it; a measurement can. Count the supervised targets under each masking rule and look at the gradient that reaches the end-predicting positions. The 🔬 block does exactly that, and its result decides between "the shared ID is harmless" and "the shared ID silently deletes stop supervision".

## 46.4 Transformers: architecture, weights, generation and Trainer

> **Mental model — what/why/how**
>
> ```text
> config -> Auto class selects architecture -> modules with parameters
> weights file -----------------------------> parameter values
> tokenized examples -> collator -> Trainer -> Accelerate -> torch
>                                  loss/backward/optimizer/schedule
> prompt IDs -> generate -> forward/cache -> select next ID -> repeat
> ```
>
> **What:** Configuration defines a computation; pretrained weights supply its learned values; Trainer runs an optimization protocol around it.
>
> **Why:** This replaces “from_config is a cheaper pretrained load” and “generate is one forward pass returning a complete sentence.”
>
> **How to prove it:** Inspect the cached GPT-2 configuration, instantiate a tiny model from configuration, inspect its parameter count, and run a CPU pipeline on that random model before executing the pretrained SFT job.

The probe reads a local configuration and allocates a tiny CPU network. The pipeline output intentionally shows that a correctly shaped random network has not learned the task.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/hf/inspect_hf.py config
```

**[run on the Spark; stdout excerpt]**

```text
config class GPT2Config layers 12 width 768 vocab 50257
from_config params 39808 dtype torch.float32 attention sdpa
generation {'do_sample': True, 'temperature': 0.7, 'top_k': 10, 'top_p': 0.9, 'max_new_tokens': 8}
softmax T=1 [0.6652409434318542, 0.2447284758090973, 0.09003057330846786] T=.5 [0.8668133020401001, 0.11731041967868805, 0.01587623916566372]
effective batch 8 DDP batch 16
pipeline sort 4 1 3 3N
```

An **Auto class** selects an implementation from the model type. Its suffix selects the task interface: base hidden states, causal vocabulary predictions, classification, or encoder–decoder generation. Match that head to the task before choosing optimizer settings; see [Chapter 11.3](11_using_transformers_in_practice.md#auto-classes).

`AutoConfig.from_pretrained` reads architecture choices. `from_config` initializes new parameters; `from_pretrained` loads saved values. Our tiny CPU path needs neither network nor GPU; the actual GPT-2 path reads cached pretrained weights.

For the complete CPU smoke loop and the tiny sharing artifact, run the same Trainer on its random-initialized small configuration. This writes weights, tokenizer and metrics without accessing CUDA.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl \
  CUDA_VISIBLE_DEVICES='' timeout 90 .venv/bin/python code/hf/trainer_sft.py \
  --tiny --steps 2 --device cpu --output work/chapters/ch46/tiny-cpu
```

**[run on the Spark; rank stdout excerpt; full metrics in `runs/46/tiny-cpu.log`]**

```text
RANK 0 WORLD 1 TYPE DistributedType.NO
```

The pretrained loading call specifies `dtype=torch.float32`, `local_files_only=True` and `attn_implementation="sdpa"`. **Dtype**, data type, controls a tensor's numerical representation. We load float32 parameters and use bf16 mixed precision for the GPU training computation. These are distinct choices: a bf16 autocast region does not imply that every stored parameter or optimizer state has become bf16. **SDPA** is PyTorch's scaled dot-product attention interface. Selecting it lets PyTorch choose a compatible implementation for the actual shapes, device and masks. It does not prove that a particular fused kernel ran; that requires profiling as in Chapter 32. Loading options are **[from docs]**: [model loading](https://huggingface.co/docs/transformers/main_classes/model), [attention interfaces](https://huggingface.co/docs/transformers/attention_interface).

`device_map="auto"` asks loading machinery to distribute/offload components for inference. Our training leaves placement to Trainer/Accelerate. Automatic inference dispatch does not synchronize training gradients. **[from docs]**: [big-model inference](https://huggingface.co/docs/accelerate/usage_guides/big_modeling).

`generate` chooses successive tokens. **Prefill** processes the prompt; decoding reuses the **KV cache**, stored attention keys/values from Chapter 19. Disable that temporary generation state for teacher-forced training. A saved training checkpoint is a separate, persistent experiment artifact.

A `GenerationConfig` stores choices such as output-length budget and sampling policy. The measured probe sets all sampling knobs explicitly. **Temperature** divides logits before softmax. For logits $z_i$, temperature $T>0$ and token index $i$, the sampled distribution is

$$p_i(T)=\frac{\exp(z_i/T)}{\sum_j\exp(z_j/T)}.$$

The probe prints the distributions for the measured logits and temperatures. Lowering the temperature increases the leading token's probability. **Top-k** restricts sampling to a fixed number of candidates. **Top-p**, also called nucleus sampling, retains a probability-mass prefix of candidates. These filters act on the token distribution; they do not check mathematical correctness. `do_sample=False` requests greedy decoding, so sampling temperature is not a useful accuracy-control knob for that evaluation. [Chapter 19](19_build_a_modern_gpt.md) contains the underlying sampling code. Generation settings are **[from docs]**: [GenerationConfig](https://huggingface.co/docs/transformers/main_classes/text_generation).

The actual pretrained SFT command starts from cached GPT-2 and writes its trained model, tokenizer and metrics into the chapter directory. The short step count bounds the experiment; the outer lock prevents overlapping cooperating GPU jobs.

```bash
flock ~/file.transformer/.gpu.lock timeout 480 env OMP_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl HF_HUB_OFFLINE=1 \
  .venv/bin/python code/hf/trainer_sft.py \
  --device cuda --steps 40 --output work/chapters/ch46/trainer
```

**[run on the Spark; stdout excerpt]**

```text
RESULT {"accuracy": 0.25, "after_loss": 0.5979238748550415, "base_params": 124441344, "before_loss": 82.12438201904297, "correct": 8, "distributed_type": "DistributedType.NO", "first": {"expected": "1 5 5 5 7 9", "generated": "1 5 7 9", "prompt": "sort 5 7 5 1 5 9"}, "mode": "trainer", "peak_allocated_bytes": 2564613120, "process_index": 0, "seconds": 5.046233013999881, "steps": 40, "total": 32, "trainable": 124441344, "trainable_percent": 100.0, "training_loss": 6.402412557601929, "world_size": 1}
RANK 0 WORLD 1 TYPE DistributedType.NO
```

What happens during a training step? The script loads tokenizer/configuration/weights, registers role tokens and resizes embeddings. It converts every demonstration into IDs and aligned labels. Trainer obtains rows through a sampler, and our collator pads each batch while keeping end targets intact. Accelerate selects the process's device and supplies the mixed-precision context. The model's Python forward calls torch operators; the dispatcher chooses CUDA implementations. Matrix operations launch compatible library kernels, while attention and elementwise work use their selected torch backend paths. CUDA queues work on a stream; the GPU reads and writes allocations backed by Spark's unified physical memory. This is a logical CPU/device programming boundary even though the machine shares physical memory.

The causal loss ignores the masked labels and returns a scalar. Backward computes gradients through the graph. Trainer accumulates microbatch gradients, clips their norm, calls AdamW, advances the learning-rate schedule and clears gradients at an update boundary. CUDA execution is asynchronous; our timing calls synchronize before reporting training duration. Logging a Python wall time without this synchronization can otherwise omit queued work. We have not profiled the exact kernel sequence here; Chapter 31 explains streams and Chapter 32 provides the measurement tools.

**Gradient accumulation** combines multiple microbatches before an optimizer update. For microbatch size $b$, accumulation count $a$ and data-parallel process count $w$, the example-count effective batch is $baw$. The probe reproduces the values for our single-process and CPU DDP settings. With variable response lengths, this does not automatically mean identical target-token weighting across configurations. Inspect how a trainer normalizes the loss and counts valid targets when comparing it to a handwritten loop.

`TrainingArguments` specifies batching, accumulation, schedule, clipping, precision, evaluation and saving. Trainer adds orchestration to [Chapter 19’s loop](../code/lab_gpt/train_gpt.py), including samplers, callbacks and checkpoint conventions. It does not infer honest masks or metrics. **[from docs]**: [Trainer](https://huggingface.co/docs/transformers/main_classes/trainer).

Our short run disables automatic checkpoints and saves final weights explicitly. Resuming optimization additionally needs optimizer, scheduler, RNG and trainer state. Loss-only evaluation avoids retaining vocabulary logits; separate generation measures exact accuracy. The new chat convention explains the high initial loss, while exact answers determine task success.

## 46.5 Accelerate: a launcher and a process/device adapter

> **Mental model — what/why/how**
>
> ```text
> config/launch options -> launcher -> worker process(es)
>                                      rank/local_rank/world_size
> Trainer -> Accelerator -> model/optimizer/DataLoader preparation
>                         -> device placement, autocast, distributed wrapper
> worker gradients -> DDP all-reduce -> consistent optimizer updates
> ```
>
> **What:** Distributed execution requires actual workers and a communication protocol, not merely a number in a command.
>
> **Why:** This replaces “num_processes always means that many children” and “launching with Accelerate changes the learning objective.”
>
> **How to prove it:** Run the Accelerate CPU launch and inspect the reported world size; then launch actual CPU workers with torchrun and inspect both ranks.

**DDP**, DistributedDataParallel, keeps a model replica in each worker and synchronizes gradients. A **rank** identifies a worker within the distributed group. **World size** counts workers. **Local rank** identifies a worker on its host. Our first command uses the installed Accelerate CLI and the CPU flag; the second uses PyTorch's launcher and a local rendezvous socket so the workers can form a group. Both train only the tiny CPU model.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/accelerate launch --cpu --num_processes 2 --num_machines 1 \
  --mixed_precision no --dynamo_backend no --num_cpu_threads_per_process 4 \
  code/hf/trainer_sft.py --tiny --steps 2 --device cpu \
  --output work/chapters/ch46/accelerate-cpu
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  timeout 90 .venv/bin/torchrun --standalone --nnodes 1 --nproc_per_node 2 \
  code/hf/trainer_sft.py --tiny --device cpu --steps 2 \
  --output work/chapters/ch46/torchrun-cpu
```

**[run on the Spark; rank-line excerpts]**

```text
RANK 0 WORLD 1 TYPE DistributedType.NO
RANK 1 WORLD 2 TYPE DistributedType.MULTI_CPU
RANK 0 WORLD 2 TYPE DistributedType.MULTI_CPU
```

The Accelerate command really ran, but the observed worker count is the evidence. Inspection of the installed `accelerate/commands/launch.py` showed that its `launch_command` selects `simple_launcher` when this CPU invocation does not select another supported launcher. The simple launcher starts a script subprocess rather than implementing the intended CPU DDP group merely because the option contains a larger process count. The documentation separately describes multi-CPU MPI launching. This is a version-sensitive behavior; inspect the resulting world size after upgrading. Launcher behavior is **[from docs]**: [Accelerate launch](https://huggingface.co/docs/accelerate/basic_tutorials/launch), [launcher source](https://github.com/huggingface/accelerate/blob/main/src/accelerate/commands/launch.py).

Torchrun supplies separate workers, ranks and rendezvous information. Accelerator detects that context, prepares CPU distributed execution and shards training batches. DDP combines gradients before consistent replica updates. Only the main worker writes the final artifact; the output establishes both ranks.

Every rank evaluates this tiny demonstration. Larger runs should distribute evaluation deliberately. With these arguments DDP doubles the example-count effective batch, so matching step counts do not imply matching data consumption or losses.

`accelerate config` writes launch preferences; it does not install drivers. Our noninteractive `config default` writes an explicit chapter-local file, preserving global defaults. The lock covers CUDA device discovery.

```bash
flock ~/file.transformer/.gpu.lock timeout 600 env OMP_NUM_THREADS=4 \
  .venv/bin/accelerate config default --config_file work/chapters/ch46/accelerate.yaml
```

**[run on the Spark; stdout excerpt]**

```text
accelerate configuration saved at runs/46/accelerate.yaml
```

```bash
flock ~/file.transformer/.gpu.lock timeout 480 env OMP_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl HF_HUB_OFFLINE=1 \
  .venv/bin/accelerate launch --config_file work/chapters/ch46/accelerate.yaml \
  --num_processes 1 --num_machines 1 --mixed_precision bf16 --dynamo_backend no \
  code/hf/trainer_sft.py --device cuda --steps 8 \
  --output work/chapters/ch46/accelerate-gpu
```

**[run on the Spark; stdout excerpt]**

```text
RESULT {"accuracy": 0.0, "after_loss": 2.133451461791992, "base_params": 124441344, "before_loss": 82.12438201904297, "correct": 0, "distributed_type": "DistributedType.NO", "first": {"expected": "1 5 5 5 7 9", "generated": " 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5", "prompt": "sort 5 7 5 1 5 9"}, "mode": "trainer", "peak_allocated_bytes": 2564613120, "process_index": 0, "seconds": 1.0629197329981253, "steps": 8, "total": 32, "trainable": 124441344, "trainable_percent": 100.0, "training_loss": 27.40834891796112, "world_size": 1}
RANK 0 WORLD 1 TYPE DistributedType.NO
JOB_SECONDS 10.16
```

Step by step, the CLI reads options, resolves its configuration and chooses a launcher. The launcher starts the worker with the selected environment. Python imports the same script and constructs the same Trainer. Accelerator prepares its model, optimizer and loaders for the process/device configuration and handles autocast and backward bookkeeping. The loss still comes from our completion labels and causal model. Merely using the launcher does not add preference optimization, change the data or create a reward model.

**FSDP**, Fully Sharded Data Parallel, partitions training state; **DeepSpeed** offers configurable partitioning/offloading strategies. Neither follows automatically from installing Accelerate. We did not run these backends. **[from docs; unverified here]**: [FSDP](https://huggingface.co/docs/accelerate/usage_guides/fsdp), [DeepSpeed](https://huggingface.co/docs/accelerate/usage_guides/deepspeed).

Torchrun supplies workers while Accelerate prepares Trainer’s distributed objects. Accelerate can supply both when its selected launcher supports the topology. Runtime rank evidence establishes which path actually ran.

## 46.6 PEFT: freeze the base, train an explicit delta

> **Mental model — what/why/how**
>
> ```text
> pretrained projection W -> frozen base branch ------+
> input x                                               + -> output
> trainable A -> trainable B -> scale alpha/r ----------+
> LoRA gradients -> adapter optimizer state -> adapter files
> merge: W <- W + (alpha/r)BA -> ordinary projection
> ```
>
> **What:** LoRA changes the parameterization of an update while leaving the base model's stored weights frozen during training.
>
> **Why:** This replaces “LoRA makes the whole model disappear from memory” and “an adapter checkpoint is a complete standalone model.”
>
> **How to prove it:** Count actual trainable parameters, reproduce the projection arithmetic, then compare measured memory and logits before and after a merge.

The CPU probe inserts adapters, counts `requires_grad` parameters and writes no model.

[Chapter 57 §57.8](57_nemotron.md#578-fine-tuning-nemotron-a-feasible-plan-with-an-explicit-boundary) explains architecture-specific adapter targeting and the (unrun) Nemotron LoRA smoke plan.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/hf/inspect_hf.py lora
```

**[run on the Spark; stdout excerpt]**

```text
tiny base 39808 LoRA trainable 1024 formula 1024
GPT2 per projection 12288 all layers 147456
scale alpha/r 2.0
LoRA toy [[0.800000011920929, 1.600000023841858]]
```

**PEFT**, parameter-efficient fine-tuning, is the general category and the library name. **LoRA**, low-rank adaptation, writes an update to a projection as a product of smaller matrices. Chapter 17.9 derived it and Chapter 17.10 implemented it by wrapping a linear layer. Define $W_0\in\mathbb R^{d_o\times d_i}$ as the frozen projection, $A\in\mathbb R^{r\times d_i}$ and $B\in\mathbb R^{d_o\times r}$ as trainable matrices, $r$ as adapter rank, $\alpha$ as its scale parameter, and $x$ as a row-vector input. Then

$$W=W_0+\frac{\alpha}{r}BA,\qquad xW^\top=xW_0^\top+\frac{\alpha}{r}(xA^\top)B^\top.$$

The probe's toy has an identity base projection, input components printed in the source, a rank-one $A$, and a $B$ with small entries. The measured scale and output show the low-rank branch subtracting from the base output. All toy matrix entries live in the runnable probe. This is the same algebra as `LoRALinear`; PEFT adds insertion, configuration, serialization and model-family integration.

For a projection the adapter parameter count is $r(d_i+d_o)$, compared with $d_i d_o$ entries in the base matrix, excluding any bias. The printed GPT-2 arithmetic uses the actual combined attention-projection dimensions: a single `c_attn` maps the hidden representation to concatenated query, key and value channels. Multiplying the measured per-projection adapter count by the measured layer count gives the trainable adapter total. This target differs from Chapter 17's DistilBERT query/value projections, so compare the algebra rather than copying that chapter's percentage into a new architecture.

```python
config = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.,
                    target_modules=["c_attn"], fan_in_fan_out=True,
                    task_type="CAUSAL_LM")
model = get_peft_model(model, config)
```

The configuration chooses rank, scale, dropout and concrete target names. GPT-2’s Conv1D projection stores axes differently from `nn.Linear`, requiring `fan_in_fan_out=True`. Wrapping freezes base weights and exposes adapters. Check actual counts and names. **[from docs]**: [LoRA API](https://huggingface.co/docs/peft/package_reference/lora).

```bash
flock ~/file.transformer/.gpu.lock timeout 480 env OMP_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl HF_HUB_OFFLINE=1 \
  .venv/bin/python code/hf/peft_lora.py \
  --device cuda --steps 40 --output work/chapters/ch46/peft
```

**[run on the Spark; stdout excerpt]**

```text
RESULT {"accuracy": 0.0, "after_loss": 4.574254035949707, "base_params": 124441344, "before_loss": 82.12438201904297, "correct": 0, "distributed_type": "DistributedType.NO", "first": {"expected": "1 5 5 5 7 9", "generated": "sort 6 7 5 1 5 9\nsort 7 7sort 8 7", "prompt": "sort 5 7 5 1 5 9"}, "merge_max_abs": 4.57763671875e-05, "mode": "peft", "peak_allocated_bytes": 907599360, "process_index": 0, "seconds": 1.410502359001839, "steps": 40, "total": 32, "trainable": 147456, "trainable_percent": 0.1183541377716135, "training_loss": 28.189351272583007, "world_size": 1}
RANK 0 WORLD 1 TYPE DistributedType.NO
JOB_SECONDS 7.84
```

Step by step, the base model is loaded before wrapping. PEFT marks its original parameters as frozen and creates adapter parameters. Forward still runs the base projections and adds the low-rank contribution. Backward traverses the computation needed to reach the adapter parameters, but it does not create gradients for frozen weights. AdamW stores optimizer state for trainable parameters. The frozen weight tensors still occupy memory, and intermediate activations can still dominate for long sequences. Freezing parameters reduces particular components of training memory; it does not eliminate the forward computation.

**[run on the Spark; derived directly from saved metrics]**

| Run | Trainable parameters | Trainable % | Peak allocated bytes | Exact held-out answers |
|---|---:|---:|---:|---:|
| Full Trainer | 124441344 | 100.000000 | 2564613120 | 8/32 |
| PEFT LoRA | 147456 | 0.118354 | 907599360 | 0/32 |

**What this table answers.** The question was whether training 0.118% of the parameters buys the same held-out behavior for less memory. The measurement is two columns read together: LoRA's peak allocation was about 35% of full fine-tuning's (907,599,360 against 2,564,613,120 bytes), and it answered 0 of 32 held-out prompts exactly against 8 of 32. That rules out "LoRA matched full fine-tuning on this task at this budget". It does not rule out LoRA matching it with more steps, a higher rank or a different learning rate: each arm is one run with one setting, and 32 prompts give a wide interval (Chapter 42 §42.1).

The percentage includes base plus adapter parameters. Peak memory is torch’s allocated-byte counter, reset after Trainer construction; it includes live weights and subsequent allocations, not total system RAM. Both runs use this definition. A trainable fraction is not a proportional total-memory saving.

An adapter requires the matching base revision, tokenizer and settings. Here added role embeddings are frozen and reproducibly initialized; publishing this adapter would also need those rows. The saved merged model and tokenizer provide the self-contained artifact.

`merge_and_unload` forms the updated base projection and removes the adapter wrapper. The measured `merge_max_abs` compares float32 evaluation logits before and after merging, after removing Accelerator’s retained mixed-precision wrapper. Leaving that wrapper in place produced a misleading difference of 1.4957733154296875 in the archived first attempt; the corrected check is bounded by the script’s explicit 0.001 tolerance. Floating-point operation ordering can change the last bits, so test with a numerical tolerance instead of requiring byte identity. The CPU regression test changes adapter values before comparing, ensuring it does not merely test a zero-initialized no-op. A merged model no longer contains a separately switchable adapter branch.

**QLoRA** combines low-rank updates with a quantized frozen base. PEFT wrapping alone neither quantizes weights nor proves backend support on aarch64/GB10. Chapter 41.5 measures bitsandbytes NF4 loading on this GB10; QLoRA training itself was not run here. **[from docs; unverified here]**: [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization).

## 46.7 TRL: changing the objective, not just the training interface

> **Mental model — what/why/how**
>
> ```text
> demonstrations -> SFTTrainer -> answer-token cross-entropy
> fixed preferences -> DPOTrainer -> policy/reference log-prob differences
> prompts -> GRPOTrainer -> sample group -> exact checker -> advantages
>                                                -> policy-gradient update
> all routes -> torch/Accelerate optimization -> independent task evaluation
> ```
>
> **What:** Post-training methods differ in the data and objective that create a gradient.
>
> **Why:** This replaces “DPO is SFT with another field” and “a lower RL loss necessarily means more correct answers.”
>
> **How to prove it:** Reproduce the objective arithmetic on CPU, then run the actual trainers on the preserved sorting data and evaluate generated answers independently.

The CPU probe reproduces Chapter 24’s DPO arithmetic and mixed-success/all-failure reward groups. These are objective calculations, not model scores.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/hf/inspect_hf.py objectives
```

**[run on the Spark; stdout excerpt]**

```text
DPO margin 0.15000000000000002 loss 0.6209570477895321
GRPO mean 0.375 std 0.5175491571426392 advantages [1.20761239528656, 1.20761239528656, 1.20761239528656, -0.7245674133300781, -0.7245674133300781, -0.7245674133300781, -0.7245674133300781, -0.7245674133300781]
all-zero advantages [0.0, 0.0, 0.0, 0.0]
```

**TRL**, Transformers Reinforcement Learning, also supplies supervised and fixed-preference trainers. Its name does not make every method online RL. Each trainer keeps the lower-level model/data/device layers and adds method-specific preparation and state.

`SFTTrainer` accepts our explicit prompt/completion records. We first render both fields with the same chat template used by the handwritten-mask Trainer. `completion_only_loss=True` makes the completion boundary part of the target mask. A conversational assistant-only mask is a different option: it needs a template capable of identifying assistant spans. Merely setting a flag on an arbitrary template does not establish that the returned spans match the intended targets. This TRL release converts completion masks into a prepared `labels` column and can then remove the intermediate mask column. The printed label shape and supervised-target count inspect the actual training representation.

**Packing** combines examples into longer sequences to reduce unused padded positions. It changes batch construction, not the desired answer. Our default measured SFT run leaves packing off to make the comparison easier to audit. A separate tiny CPU run exercises `--packing`, which selects the explicitly configured `wrapped` strategy. Packed boundaries, truncation and attention across examples deserve inspection before adopting packing at scale. A strategy that creates independent position/sequence regions differs from simple concatenation visible through a causal mask. Completion masks must travel with tokens rather than being regenerated from guessed delimiter strings. Packing options are **[from docs]**: [SFTTrainer](https://huggingface.co/docs/trl/sft_trainer).

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl \
  CUDA_VISIBLE_DEVICES='' timeout 90 .venv/bin/python code/hf/trl_sft_dpo_grpo.py \
  sft --tiny --packing --steps 2 --output work/chapters/ch46/packing-cpu
```

**[run on the Spark; prepared-data stdout excerpt]**

```text
SFT prepared keys ['input_ids', 'labels'] label shape [1, 128] supervised targets 50
```

```bash
flock ~/file.transformer/.gpu.lock timeout 480 env OMP_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl HF_HUB_OFFLINE=1 \
  .venv/bin/python code/hf/trl_sft_dpo_grpo.py sft \
  --device cuda --steps 40 --output work/chapters/ch46/trl-sft
```

**[run on the Spark; stdout excerpts]**

```text
SFT prepared keys ['completion', 'input_ids', 'labels', 'prompt'] label shape [1, 12] supervised targets 5
RESULT {"accuracy": 0.34375, "correct": 11, "first": {"expected": "1 5 5 5 7 9", "generated": "1 5 7 9", "prompt": "sort 5 7 5 1 5 9"}, "mode": "sft", "peak_allocated_bytes": 2566710272, "seconds": 4.684971824000968, "steps": 40, "total": 32, "training_loss": 6.399960616230965}
JOB_SECONDS 10.78
```

What happens? SFTTrainer validates dataset fields, tokenizes rendered prompt/completion sequences and attaches completion masks. Its collator turns those into padded tensors and ignored-label positions. The causal model computes answer-token cross-entropy. The ordinary training machinery handles gradient accumulation, backward, optimizer and schedule. The objective remains supervised maximum likelihood; the library has taken ownership of data preparation that our earlier collator spelled out. Compare prepared examples before comparing numerical results.

**DPO**, direct preference optimization, uses a frozen reference policy and fixed winner/loser responses. Let $\pi_\theta$ be the trainable policy, $\pi_{\rm ref}$ the reference, $x$ the prompt, $y_w$ the chosen response, $y_l$ the rejected response, and $\beta$ the preference scale. Define

$$\Delta=\beta\left[(\log\pi_\theta(y_w|x)-\log\pi_{\rm ref}(y_w|x))-(\log\pi_\theta(y_l|x)-\log\pi_{\rm ref}(y_l|x))\right],$$

$$\mathcal L_{\rm DPO}=-\log\sigma(\Delta).$$

Here $\sigma$ is the logistic sigmoid from Chapter 3. The measured example inserts the policy and reference log-probabilities from Chapter 24, producing the printed margin and loss. These are **sequence** log-probabilities: sum target-token log-probabilities over the completion. Taking a token average instead changes length weighting and the objective. When comparing implementations, inspect this reduction as well as the value of $\beta$.

DPO begins at the saved SFT model with a frozen initial reference. It uses Chapter 24’s actual sampled preferences, explicit sigmoid loss and preference scale. The script reads your `work/chapters/ch46/preferences` when the dataset command saved it, otherwise the tracked `runs/46/preferences`, and prints the folder it used (`DPO preferences from …`).

```bash
flock ~/file.transformer/.gpu.lock timeout 480 env OMP_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl HF_HUB_OFFLINE=1 \
  .venv/bin/python code/hf/trl_sft_dpo_grpo.py dpo \
  --source work/chapters/ch46/trainer --device cuda --steps 10 --output work/chapters/ch46/trl-dpo
```

**[run on the Spark; stdout excerpts]**

```text
DPO actual Chapter24 training pairs 1836 beta 0.2
RESULT {"accuracy": 0.28125, "correct": 9, "first": {"expected": "1 5 5 5 7 9", "generated": "1 5 7 9", "prompt": "sort 5 7 5 1 5 9"}, "mode": "dpo", "peak_allocated_bytes": 3264816640, "seconds": 2.417950180999469, "steps": 10, "total": 32, "training_loss": 0.5499400556087494}
JOB_SECONDS 8.80
```

Step by step, DPOTrainer constructs chosen and rejected sequences with their common prompt, computes policy completion likelihoods, obtains reference likelihoods without updating the reference, forms preference margins and backpropagates the selected loss into the policy. It does not sample new answers to make the training labels. Its logged implicit reward or pair accuracy describes ordering under this objective. Independent generated-answer accuracy asks a different question. DPO behavior is **[from docs]**: [DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer).

**GRPO**, group relative policy optimization, samples several completions for a prompt and compares their rewards within that group. A **policy** is the model's probability distribution over generated tokens. An **advantage** measures a sample's reward relative to a baseline; here the baseline comes from its group. For rewards $r_i$, group mean $\bar r$, group standard deviation $s$ and small stabilizer $\epsilon$, the illustrative normalized advantage is

$$A_i=\frac{r_i-\bar r}{s+\epsilon}.$$

The measured example prints $\bar r$, $s$ and every advantage for the explicit reward group. It uses the sample-standard-deviation convention, matching the illustrative Chapter 24 calculation. The all-zero group gives zero advantages. Without success variation, a relative-reward update has no signal about which completion to prefer. TRL offers different reward-scaling and loss-reduction choices; our code sets `scale_rewards="group"` and `loss_type="grpo"` explicitly.

We supply the exact-string sorting checker as the reward function. It compares the complete decoded answer with the expected sorted digits. It rejects a shorter sorted list, additional explanations and an otherwise correct answer with an extra newline. That strictness reproduces this task's criterion; an application that intends to accept formatting variants should define and test a different checker rather than quietly stripping text during reporting.

```bash
flock ~/file.transformer/.gpu.lock timeout 480 env OMP_NUM_THREADS=4 \
  PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl HF_HUB_OFFLINE=1 \
  .venv/bin/python code/hf/trl_sft_dpo_grpo.py grpo \
  --source work/chapters/ch46/trainer --device cuda --steps 4 --output work/chapters/ch46/trl-grpo
```

**[run on the Spark; stdout excerpts]**

```text
GRPO generations 4 checker exact-string vllm False
RESULT {"accuracy": 0.21875, "correct": 7, "first": {"expected": "1 5 5 5 7 9", "generated": "1 5 7 9", "prompt": "sort 5 7 5 1 5 9"}, "mode": "grpo", "peak_allocated_bytes": 3063698432, "seconds": 1.4409949970031448, "steps": 4, "total": 32, "training_loss": 0.06145246792584658}
JOB_SECONDS 7.08
```

What actually happens? The trainer samples a group from the current policy, decodes completions, repeats the associated answer field to match sampled members, and calls the reward function. It computes group-relative advantages, obtains token likelihoods for the sampled actions, and uses the configured policy-gradient objective and reference regularization to update the policy. Generation is inside the training loop, so sampling length and group size affect runtime and memory. We disable vLLM integration: this run uses the Transformers generation path and does not launch a serving engine. GRPO configuration is **[from docs]**: [GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer).

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl \
  CUDA_VISIBLE_DEVICES='' timeout 120 .venv/bin/python code/hf/compare_ch24.py
```

**[run on the Spark; stdout excerpts]**

```text
RESULT {"accuracy": 0.09375, "correct": 3, "mode": "hand-SFT-cached", "params": 742528, "seconds": null, "steps": 150, "total": 32}
RESULT {"accuracy": 0.1875, "correct": 6, "mode": "hand-DPO-sequence-sum", "params": 742528, "seconds": 1.6282312119983544, "steps": 10, "total": 32}
RESULT {"accuracy": 0.09375, "correct": 3, "mode": "hand-RLVR-REINFORCE", "params": 742528, "seconds": 0.4832301370006462, "steps": 4, "total": 32}
```

**[run on the Spark; CPU hand-written runs and GPU library runs]**

| Implementation | Steps | Exact answers on the same 32 held-out lists | Accuracy | Training seconds |
|---|---:|---:|---:|---:|
| hand-SFT-cached | 150 | 3/32 | 0.09375 | cached; not timed |
| hand-DPO-sequence-sum | 10 | 6/32 | 0.18750 | 1.628 |
| hand-RLVR-REINFORCE | 4 | 3/32 | 0.09375 | 0.483 |
| trainer | 40 | 8/32 | 0.25000 | 5.046 |
| sft | 40 | 11/32 | 0.34375 | 4.685 |
| dpo | 10 | 9/32 | 0.28125 | 2.418 |
| grpo | 4 | 7/32 | 0.21875 | 1.441 |

The hand-written rows use Chapter 24’s cached tiny model and its actual loop functions on CPU. Both paths evaluate the same digit lists generated with seed 99, but their model, tokenizer, generation implementation and optimization history differ. The hand DPO comparison explicitly selects sequence-summed likelihoods; Chapter 24’s original default used per-token averages. Its RL loop is on-policy REINFORCE with an exact vocabulary KL, not TRL’s clipped GRPO objective. This is an implementation/protocol comparison, not a ranking of algorithms. Losses between SFT, DPO and GRPO have different definitions and must not be plotted as if they shared a common scale. The useful common question is exact task accuracy under each stated protocol.

Accuracy changes discretely on this finite set. Inspect reward diversity and repeat runs before generalizing an improvement. Chapter 42 covers evaluation protocol, and Chapter 43 derives the policy-gradient, PPO and GRPO objectives used here.

## 46.8 Sharing, offline operation and inspecting safetensors

> **Mental model — what/why/how**
>
> ```text
> local config + tokenizer + weights + card -> authenticated upload -> revision
> revision -> hf download -> local files -> offline readers
> safetensors file -> length prefix -> JSON header -> tensor byte ranges
>                                      (payload need not be loaded)
> ```
>
> **What:** Sharing publishes a reproducible file contract; offline operation consumes a complete local copy of that contract.
>
> **Why:** This replaces “a weight file alone is a usable release” and “an offline flag can download a missing file.”
>
> **How to prove it:** Load the cached configuration/tokenizer without network access, write a tiny tensor file and inspect only its header.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  HF_HUB_OFFLINE=1 .venv/bin/python code/hf/inspect_hf.py offline
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/hf/safetensors_reader.py work/chapters/ch46/toy.safetensors
```

**[run on the Spark; stdout excerpts]**

```text
offline model type gpt2 tokenizer size 50257 revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
toy bytes 96 payload bytes 24
header bytes 64 tensors 1
first ('weight', {'dtype': 'F32', 'shape': [2, 3], 'data_offsets': [0, 24]})
```

```python
prefix = stream.read(8)
size = struct.unpack("<Q", prefix)[0]
header = json.loads(stream.read(size))
```

The first line obtains the fixed-size length prefix. `struct.unpack` interprets it as an unsigned little-endian integer; little-endian means lower-significance bytes come first. That integer counts header bytes, not tensor elements. The last line reads and parses just that header. The full script checks truncation and bounds the header length before reading, which prevents a malformed length from requesting an arbitrary allocation. It excludes optional metadata when counting tensor entries.

Each tensor header entry names its dtype, shape and payload offsets. Offsets are relative to the payload beginning after prefix and header. For the measured file, the tensor shape and dtype imply the printed payload byte count. Let $n$ be the product of the shape dimensions and $b$ the bytes per element. Then tensor bytes are $nb$; the probe reproduces that multiplication and the header's offsets. Total file bytes additionally include the measured prefix and header. This makes the difference between a logical tensor and its storage representation concrete.

Safetensors avoids general pickle’s arbitrary Python-object loading. Provenance, resource limits and executable model code still require judgment. Our reader inspects a bounded header; use the production library for validated tensor loading. **[from docs]**: [format](https://github.com/safetensors/safetensors#format).

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=work/chapters/ch46/hub-cache timeout 60 \
  .venv/bin/hf download gpt2 config.json \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --local-dir work/chapters/ch46/offline-model
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_CACHE=work/chapters/ch46/hub-cache timeout 60 \
  .venv/bin/hf download lhoestq/demo1 --repo-type dataset \
  --include 'data/*.csv' --local-dir work/chapters/ch46/offline-dataset
```

**[run on the Spark; stdout excerpts]**

```text
path=/home/learner/file.transformer/runs/46/offline-model/config.json
path=/home/learner/file.transformer/runs/46/offline-dataset
```

The CLI resolves repository metadata and selected patterns, checks local state, downloads missing files over HTTPS and records them locally. Offline readers then consume local artifacts. Downloaded dataset source files are distinct from processed Arrow tables. **[from docs]**: [downloads](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-download).

A complete offline bundle needs weight shards/index, configuration and tokenizer files. Test the exact loading call in a fresh offline process. For processed data, `save_to_disk` preserves the table/schema. An offline flag cannot synthesize a missing artifact.

The saved tiny CPU model includes configuration, tokenizer and weights. Its card should describe random initialization, sorting generator/seed, masking, measured accuracy, versions and limitations. Review licensing for the actual included artifacts before publication.

**[expected; unverified — no environment token; [Hub upload CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-upload)]**

```bash
.venv/bin/hf upload YOUR_ACCOUNT/ch46-tiny work/chapters/ch46/tiny-cpu \
  --include '*.json' --include '*.safetensors' --include '*.txt' --include 'README.md'
```

**[expected; unverified]** Successful upload would report an uploaded revision or commit link. No link or successful-upload output was observed here. A concrete card was written to `runs/46/tiny-cpu/README.md`; review it and the licensing before running this workflow. [Chapter 34.8](34_brev_cloud_gpus.md) (portable overview) uses `hf upload` as a checkpoint-transfer route; publishing a reusable model needs the additional tokenizer/configuration/card contract described here.

## 46.9 What the libraries hide, version pinning and troubleshooting

> **Mental model — what/why/how**
>
> ```text
> experiment contract: data/revisions/template/objective/eval
>             |
> installed versions -> public API -> internal defaults/implementation
>             |
> runtime evidence: prepared rows, masks, ranks, losses, generated answers
>             |
> saved artifact + provenance + tests -> reviewable reproduction
> ```
>
> **What:** A reproducible experiment fixes both its mathematical contract and the software interpreting it.
>
> **Why:** This replaces “pip package names are enough provenance” and “passing a library call proves the experiment is correct.”
>
> **How to prove it:** Record the versions actually imported and run CPU regression tests for the boundaries that could silently change the experiment.

Version inspection reads installed distribution metadata. Pytest runs small CPU cases; it does not benchmark the GPU or certify the model's task performance. We disable pytest's repository cache provider and put temporary files under the chapter directory to respect the write boundary.

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/hf/inspect_hf.py versions
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=work/chapters/ch46/mpl \
  CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest code/hf/test_hf.py \
  -q -p no:cacheprovider --basetemp work/chapters/ch46/pytest-tmp
```

**[run on the Spark]**

```text
Python 3.12.3
torch 2.14.1+cu130
transformers 5.18.0
datasets 5.1.0
huggingface_hub 1.33.0
accelerate 1.15.0
peft 0.21.2
trl 1.14.1
tokenizers 0.23.2
safetensors 0.8.0
pytest 9.1.1
CUDA_VISIBLE_DEVICES 
...............                                                          [100%]
15 passed in 5.15s
```

A **version pin** fixes a package release. The measured list is this chapter’s software contract, not an instruction to change shared torch. Reproduction needs compatible Python/platform wheels and the actual torch CUDA build; successful installation does not prove optional GPU-backend compatibility.

What happens during a test run? Python imports the scripts through the venv. Pytest discovers test functions and fixtures, creates tiny model/data objects on the CPU, checks the assertions and reports results. One test reproduces every SFT example through the original Chapter 24 generator. Another reconstructs and validates lazy-rater preferences. Mask tests verify the causal target convention and the pad/end collision. A merge test modifies the adapter before comparing logits. Serialization tests reject bad lengths and check payload offsets. A reward test rejects sorted-but-wrong and extra-text answers. These tests protect meaning, not just whether an import exists.

Use custom code to change objectives, expose per-token contributions, test attention ideas or isolate numerical behavior. Keep standard datasets, tokenizers and serialization where useful: understanding mathematics and using library contracts are compatible choices.

Choose a probe that distinguishes hypotheses: inspect labels for high SFT loss, world size for unexpectedly fast DDP, generated strings for suspicious rewards, and missing files for offline failures before changing unrelated settings.

| Symptom | Likely boundary to inspect | Correct lever and reason |
|---|---|---|
| Float dtype or device mismatch | Parameter and input dtype/device; autocast context | Let Trainer/Accelerate own placement; inspect custom tensors created outside the prepared forward. Casting token IDs to floating point is not a fix. |
| Chat looks valid but answer loss is wrong | Rendered template, tokenized prefix and target labels | Compare generation prefix with full training IDs; preserve target alignment and reject boundary mismatches. |
| Missing `pad_token` | Variable-length collator needs a filler identifier | Choose a compatible pad convention and attention mask; when pad equals end, mask by positions rather than identifier equality. |
| Model never stops | Real end targets may have been erased | Inspect end-token labels and generation end IDs; changing output length only hides the symptom. |
| OOM during Trainer evaluation | Retained prediction logits, eval batch, generation cache | Use loss-only evaluation when appropriate, smaller batches and deliberate metric gathering; full-vocabulary predictions can dominate memory. |
| LoRA count differs from expectation | Target names, frozen flags, extra saved modules | List trainable parameters and check module shapes; configuration names alone do not prove insertion. |
| Adapter loads but behavior differs | Base revision and resized tokenizer embeddings | Load the matching base/tokenizer state or the merged artifact; adapter weights do not contain all base state. |
| CPU launch reports one worker | Selected launcher and runtime world size | Use the measured torchrun CPU route or configured MPI support; a process-count argument is not a worker census. |
| GRPO has no learning signal | All rewards equal within groups | Check reward diversity and policy success rate; scaling a zero advantage does not create information. |
| DPO margin improves but truth worsens | Preference labels and absolute likelihoods | Evaluate the actual task and inspect chosen/rejected log-probabilities; a flawed proxy remains flawed. |
| Offline load asks for files | Incomplete local artifact | Prepare and test the complete model/tokenizer contract before disconnecting. |
| Data reader tries to write outside the repo | Default datasets cache location | Pass the measured chapter-local `cache_dir`; changing global settings is unnecessary for this call. |

The lock limits cooperating concurrency; timeout bounds execution; the protocol bounds conclusions. Saved logs distinguish successful local examples from unexecuted publication, gating and large distributed workflows.

### 🔬 Do: an experiment, end to end

**Research move: a two-arm ablation of one masking rule.** Inputs, attention masks, weights and evaluation mode are identical; only the label-masking rule differs, so any change in supervised targets or gradients belongs to that rule.

**Hypothesis.** when PAD and EOS share one token ID, masking by ID removes the genuine end targets and their direct gradients, while masking by position keeps them; the scalar loss barely moves. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch46/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** Reuse `code/hf/train_tokenizer_hf.py:train` and `trainer_sft.py:encode_row,CompletionCollator`. Build a local tokenizer on two fixed sorting examples of different lengths, set PAD to EOS, and construct a small random GPT-2 with seed zero. Keep input IDs, attention masks, weights and evaluation mode identical. Compare the chapter's position-based labels with a copy that replaces every occurrence of the shared pad ID by -100. The model performs the causal shift internally. Retain gradients on returned logits and measure their absolute sum at positions predicting real end tokens. Backward runs, but no optimizer changes weights. The full experiment uses two layers; smoke uses one.

**Run it** **[run here]** (CPU, a few seconds; a local tokenizer and a random GPT-2, no download). Your output goes to `work/chapters/ch46/mine/`. The tracked files directly under `runs/research/reference/ch46/` (`raw.txt`, `results.json`, `environment.json`) are the author's reference run; the driver refuses any directory that already holds a `results.json`, so the reference cannot be overwritten.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/research/experiments/ch46_completion_contract.py --out work/chapters/ch46/mine
```

**[run on the Spark]** — CPU reference summary from this driver; full records in `runs/research/reference/ch46/`.

```text
arm supervised_targets EOS_targets loss_nats EOS_position_gradient_L1
position_mask 8 2 5.655553 0.498221
ID_mask 6 0 5.660477 0.000000
```

**[run here]** On an x86 laptop every printed value in both rows matched exactly.

**Metric:** supervised targets, genuine EOS targets, scalar loss in nats, and the absolute sum of logit gradients at the positions that predict a genuine EOS. **Error bar / variance source:** nothing is sampled: inputs, weights (seed 0) and evaluation mode are fixed, so the counts are exact and replicate exactly. The gradient magnitude in the position-mask arm depends on the random initialization and would change with the seed; the structural result, an exact zero in the ID-mask arm, should not. **What would change your mind:** a genuine EOS target that stays supervised in the ID-mask arm, or a nonzero direct EOS-position gradient there, would overturn the diagnosis. The loss cannot falsify it either way: the two arms average over different sets of targets. **What this does not show:** that a model trained with ID masking fails to stop. No optimizer step ran; that is a follow-up prediction, not a result.

Fill this table in your log from `work/chapters/ch46/mine/raw.txt` (one row per arm; keep the reference as separate rows, never overwrite it):

| Label policy | Supervised targets | Genuine EOS targets | Loss (nats) | Direct EOS-position gradient L1 |
|---|---:|---:|---:|---:|

Why is the small loss difference weaker evidence than the disappearance of the end-position gradients? Identify which earlier hidden states can still receive gradients through other supervised tokens; zero direct end-logit gradients do not disconnect the prompt.

### 🛠 Build: the artefact

Keep in `work/chapters/ch46/`: the driver output in `mine/` (its `results.json` carries the exact `input_ids` and `labels`); a `card.md` supervision contract card with the two examples' token IDs, which positions are genuine EOS, the labels under each policy, your gradient table, and a line separating measured gradients from untested generation behavior; and your `log.md` and `abstract.md`. Compare with the author's reference files directly under `runs/research/reference/ch46/` — compare, do not copy; your files stay under the names above in your chapter folder. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, math, pathlib, re
d = pathlib.Path('work/chapters/ch46')
r = json.loads((d / 'mine/results.json').read_text())  # absent until you run the 🔬 command
assert not r['smoke'], 'run the full driver, not --smoke'
good, bad = r['rows']
assert r['pad_equals_eos'] and (good['arm'], bad['arm']) == ('position_mask', 'ID_mask')
assert good['eos_targets'] == 2 and bad['eos_targets'] == 0
assert good['eos_position_grad_l1'] > 0 and bad['eos_position_grad_l1'] == 0
note = (d / 'card.md').read_text().lower()
assert 'eos' in note and 'generation' in note, 'card.md: EOS positions and the untested generation claim'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert "We traced completion supervision through the chapter" not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 46 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 46 done-when: PASS`. On a fresh clone it fails at its first line, because `mine/results.json` does not exist until you run the 🔬 command; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and `card.md` marks the genuine EOS positions and separates gradients from generation behavior. The portfolio index (local/historical artifact omitted) collects it for Chapter 50.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — masking padding by ID silently deletes stop supervision when PAD equals EOS; **why** — a token ID does not say whether a position is filler or a real end; **evidence** — your target counts and the zeroed gradient; **caveat** — one backward pass on two examples; no trained behavior. Fill the transitions with your own numbers from `work/chapters/ch46/mine/raw.txt`, then name the strongest extension of the claim that your evidence does not support.

Whiteboard task: draw prompt, answer, EOS and filler positions; align each label with its preceding predicting logit and distinguish attention masks from loss masks. Do it from memory before reopening the code.

Write a 150-word abstract of your own result in `work/chapters/ch46/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We traced completion supervision through the chapter's tokenizer, encoder, collator and a small random Hugging Face GPT-2. Two sorting examples shared the same token identifier for padding and genuine response termination. With position-based masking, the batch contained eight supervised targets, including two end tokens. Masking every occurrence of the padding identifier reduced supervision to six targets and removed both genuine end targets. The absolute logit-gradient sum at their predicting positions fell from 0.498221 to zero, while scalar loss changed only from 5.655553 to 5.660477 nats. This demonstrates an objective change that a successful forward call or a similar-looking loss can conceal. Inputs, weights and attention masks remained fixed, and no optimizer step occurred. The result establishes loss and gradient accounting rather than trained generation behavior. A subsequent matched training study could test whether losing termination supervision changes stopping, while preserving the same tokenizer, examples, initialization and declared generation-length evaluation protocol.

Research discussion:

- “Why not give padding a distinct token immediately?” *That can avoid the collision, but the experiment diagnoses a legitimate shared-ID convention used by existing models.*
- “Why is eval mode appropriate during backward?” *It disables dropout randomness while retaining autograd. Mode and gradient recording are separate controls.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “So what? Does a model trained this way actually fail to stop, and how would you show it?” *A good answer turns the mechanism into a falsifiable behavioral prediction: train two matched arms (same data, seed and steps), generate with a fixed length cap, and measure the fraction of outputs that emit EOS before the cap, with several seeds as the error bar. It also says which result would mean the mechanism does not matter in practice.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch46/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, source hashes from `work/chapters/ch46/mine/environment.json`), result (every arm, with a link to `work/chapters/ch46/mine/raw.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line: **hit** if you predicted 2 and 0 genuine EOS targets and an exactly zero direct gradient in the ID-mask arm, **near** if the targets were right but you expected a smaller-but-nonzero gradient, **miss** if you expected both arms to supervise the end token; score your loss-change guess separately. Do not rewrite the prediction after seeing the table; a miss you can explain teaches more than a hit you edited into existence.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; `code/research/anki_export.py` turns it into a card. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [How should you frame a mechanism result as a research claim?](47_how_research_works.md)
- [What would make the follow-up a useful reproduction?](49_reproducing_papers.md)
- [How do you defend the claim in a short abstract?](54_communicating_like_a_researcher.md)

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch46/log.md ABSTRACT=work/chapters/ch46/abstract.md \
  RESULTS=work/chapters/ch46/card.md RAW=work/chapters/ch46/mine/raw.txt \
  > work/chapters/ch46/critique_prompt.txt
```

Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

## ✅ Check yourself

1. Why does `AutoModelForCausalLM.from_config` not reproduce a pretrained model's behavior? *(It constructs the architecture with newly initialized parameters; configuration specifies shapes and choices, while the weight artifact supplies learned values.)*
2. What does the Arrow mapping experiment establish? *(The saved table is mapped into the process's virtual address space. It does not establish that every page is resident, that disk reads are free, or that data is already on the GPU.)*
3. Why validate the tokenized prompt prefix as well as the rendered text prefix? *(Token merges can cross a text join. The loss boundary must correspond to actual identifiers, not merely a substring boundary.)*
4. If pad and end share an ID, why must the loss mask use positions? *(Masking every occurrence of that ID would remove genuine end-of-response targets as well as filler positions.)*
5. What proves that the CPU demonstration ran distributed workers? *(The runtime output reports separate ranks and a multi-CPU world size; the launcher command's requested count alone does not prove it.)*
6. Why is LoRA's trainable percentage not its total-memory saving? *(The frozen base still occupies memory and executes; activations, temporary tensors and adapter optimizer state also contribute to the measured peak.)*
7. How can DPO learn the preference data while harming sorting? *(The lazy rater rewards sorted-looking strings rather than exact input digits. DPO optimizes those labels, and relative margins do not require either response's absolute likelihood to increase.)*
8. Why can an all-failure GRPO group give no useful policy gradient? *(Every member has the same reward, so the group-relative advantages vanish. A checker and an optimizer cannot prefer a success the group never produced.)*

## Sources

All URLs were opened on 2026-12-08. The table of claims, pages and supporting phrases is in `runs/review_20261208/cite-f/sources_checked_ch46_hf.md` (local/historical artifact omitted). The Hugging Face documentation pages are unversioned: they describe the libraries as they are today, and the chapter's runs used the versions printed in §46.9. The chapter's own outputs were not re-checked.

**Primary sources**

1. *Hugging Face Hub documentation*, Hugging Face: [Repositories](https://huggingface.co/docs/hub/repositories) (models, Spaces and datasets “are hosted on the Hugging Face Hub as Git repositories”), [Model Cards](https://huggingface.co/docs/hub/model-cards) (“simple Markdown files with additional metadata”) and [Gated models](https://huggingface.co/docs/hub/models-gated) (“users must submit an access request to access the model files”) (§46.1). Accessed 2026-12-08.
2. *huggingface_hub documentation*, Hugging Face: [Understand caching](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) (the `refs`, `blobs` and `snapshots` folders; “The snapshots folder contains symlinks to the blobs”), [Environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) (`HF_HOME`; `HF_HUB_CACHE` “Defaults to "$HF_HOME/hub"”) and the [CLI guide](https://huggingface.co/docs/huggingface_hub/guides/cli) (`hf auth login`, `hf download`, `hf upload`) (§46.1, §46.8). Accessed 2026-12-08.
3. *Datasets documentation*, Hugging Face: [Datasets and Arrow](https://huggingface.co/docs/datasets/about_arrow) (“a columnar memory layout”; an on-disk cache “which is memory-mapped for fast lookup”), [The cache](https://huggingface.co/docs/datasets/about_cache) (the fingerprint), [Process](https://huggingface.co/docs/datasets/process) (shard; `interleave_datasets` and its `stopping_strategy`, whose default `first_exhausted` stops “as soon one of the dataset runs out of samples”) and [Stream](https://huggingface.co/docs/datasets/stream) (“work with a dataset without downloading it”; `shuffle(buffer_size=...)`) (§46.2). Accessed 2026-12-08.
4. *Tokenizers documentation*, Hugging Face: [index](https://huggingface.co/docs/tokenizers/index) (“Extremely fast (both training and tokenization), thanks to the Rust implementation”) and [The tokenization pipeline](https://huggingface.co/docs/tokenizers/main/en/pipeline) (normalization, pre-tokenization, the core model, post-processing, decoding) (§46.3). Accessed 2026-12-08.
5. *Transformers documentation*, Hugging Face: [Chat templates](https://huggingface.co/docs/transformers/chat_templating) (`add_generation_prompt` “adds tokens to the end of the chat that indicate the start of an assistant response”), [Writing a chat template](https://huggingface.co/docs/transformers/main/en/chat_templating_writing) (“A chat template is a Jinja template”), [Models](https://huggingface.co/docs/transformers/main_classes/model) (`local_files_only`), [Attention interface](https://huggingface.co/docs/transformers/attention_interface) (`"sdpa"`: “built-in PyTorch implementation of scaled dot product attention”), [Generation](https://huggingface.co/docs/transformers/main_classes/text_generation) (`do_sample`, `temperature`, `top_k`, `top_p`) and [Trainer](https://huggingface.co/docs/transformers/main_classes/trainer) (§46.3, §46.4). Accessed 2026-12-08.
6. *Accelerate documentation and source*, Hugging Face: [Big model inference](https://huggingface.co/docs/accelerate/usage_guides/big_modeling) (`device_map="auto"` fills the GPUs, then the CPU, then the disk), [Launching scripts](https://huggingface.co/docs/accelerate/basic_tutorials/launch), [`commands/launch.py`](https://github.com/huggingface/accelerate/blob/main/src/accelerate/commands/launch.py) (`simple_launcher` runs one subprocess; the “MPI Arguments” group is “related to mpirun for Multi-CPU”), [FSDP](https://huggingface.co/docs/accelerate/usage_guides/fsdp) and [DeepSpeed](https://huggingface.co/docs/accelerate/usage_guides/deepspeed) (optimizer-state, gradient and parameter partitioning as ZeRO stages 1 to 3) (§46.4, §46.5). Accessed 2026-12-08.
7. *PEFT documentation*, Hugging Face: [LoRA](https://huggingface.co/docs/peft/package_reference/lora) (`fan_in_fan_out`: “Set this to True if the layer to replace stores weight like (fan_in, fan_out)”; `merge_and_unload`) and [Quantization](https://huggingface.co/docs/peft/developer_guides/quantization) (“QLoRA is a method that quantizes a model to 4-bits and then trains it with LoRA”) (§46.6). Accessed 2026-12-08.
8. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen, “LoRA: Low-Rank Adaptation of Large Language Models”, arXiv:2106.09685, 2021, <https://arxiv.org/abs/2106.09685>: LoRA “freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer” (§46.6; abstract only, the α/r formula is derived in Chapter 17.9). Accessed 2026-12-08.
9. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman and Luke Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs”, arXiv:2305.14314, 2023, <https://arxiv.org/abs/2305.14314> (§46.6; abstract page only). Accessed 2026-12-08.
10. *TRL documentation and source*, Hugging Face: [index](https://huggingface.co/docs/trl/index) (“TRL - Transformers Reinforcement Learning”), [SFT Trainer](https://huggingface.co/docs/trl/sft_trainer) (completion-only loss; packing), [`sft_config.py`](https://github.com/huggingface/trl/blob/main/trl/trainer/sft_config.py) (`packing_strategy` can be `"bfd"`, `"bfd_split"` or `"wrapped"`), [DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer) (policy, reference model, sigmoid and β), [GRPO Trainer](https://huggingface.co/docs/trl/grpo_trainer) and [`grpo_config.py`](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py) (`scale_rewards`, default `"group"`; `loss_type` with `"grpo"` among its values; `use_vllm`) (§46.7). Accessed 2026-12-08.
11. *Safetensors*, README section “Format”, <https://github.com/safetensors/safetensors#format>: “8 bytes: `N`, an unsigned little-endian 64-bit integer, containing the size of the header”, then a JSON header whose `data_offsets` “point to the tensor data relative to the beginning of the byte buffer” (§46.8). Accessed 2026-12-08.
12. *PyTorch 2.15 documentation*, [`torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html): `ignore_index` “Specifies a target value that is ignored and does not contribute to the input gradient” (default −100; §46.3). Accessed 2026-12-08.
13. The papers behind the objectives in §46.7 and the 🧠 block are listed with their sections in [Chapter 43's Sources](43_rl_for_post_training.md#sources): Ouyang and co-authors (InstructGPT, arXiv:2203.02155), Rafailov and co-authors (DPO, arXiv:2305.18290) and Shao and co-authors (GRPO, arXiv:2402.03300).

**Secondary sources to expand with**

- The program's explainer for [InstructGPT](../paper/explainers/ouyang_instructgpt_2203.02155.md): a guided reading of the paper the 🧠 block starts from.
- The [Hugging Face LLM Course](https://huggingface.co/learn/llm-course): the vendor's own tutorial path through the same libraries (“This course will teach you about large language models (LLMs) and natural language processing (NLP) using libraries from the Hugging Face ecosystem”). Only its introduction page was opened.
- The two installed launchers' own help, `.venv/bin/accelerate launch --help` and `.venv/bin/torchrun --help`: the authoritative option list for the versions you actually run.

**Unverified claims**

- “The documentation separately describes multi-CPU MPI launching” (§46.5): the launcher source has an MPI argument group for multi-CPU jobs, and the Accelerate Intel CPU guide shows the `mpirun` prompt, but the “Launching scripts” page linked in that paragraph does not mention MPI.
- The behaviour of TRL's trainers inside the chapter's installed release (§46.7: the prepared `labels` column, what `"wrapped"` does to boundaries): TRL is not installed on the laptop, so only today's documentation and `main` source were read, not the release the Spark ran.
- Whether TRL's group standard deviation uses the sample or the population convention (§46.7 states only the convention of the chapter's own probe): not looked up.
- The statements the chapter itself labels **[expected; unverified]** or **[from docs; unverified here]** remain so.

Previous: [Chapter 45: Reading real code: nanoGPT, Hugging Face's Llama, and llama.cpp, mapped to what you built ←](45_reading_real_code.md)

Next: [Chapter 38: Study guide: how to learn all of this →](38_study_guide.md)
