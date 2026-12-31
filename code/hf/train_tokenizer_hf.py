"""Rust ByteLevel BPE versus the teaching Python BPE; local tokenizer artifact."""
import importlib.util
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[2]  # code/hf/x.py -> repo root
SPECIAL = ["<|pad|>", "<|user|>", "<|assistant|>", "<|end|>", "<|unk|>"]
TEMPLATE = "{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] }}{% if m['role'] == 'assistant' %}{{ eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"


def train(texts, vocab_size=320):
    backend = Tokenizer(models.BPE(unk_token="<|unk|>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL,
                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token=SPECIAL[0], eos_token=SPECIAL[3],
                                  unk_token=SPECIAL[4], chat_template=TEMPLATE)


def main(argv=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_sft_dataset import output_dir
    out = output_dir(argv)
    text = (ROOT / "paper/attention_is_all_you_need.txt").read_text()
    spec = importlib.util.spec_from_file_location("bpe", ROOT / "code/08_bpe_from_scratch.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    start = time.perf_counter()
    tok = train([text], 512)
    rust = time.perf_counter() - start
    start = time.perf_counter()
    handmade = old.BPETokenizer().train(text, vocab_size=512)
    python = time.perf_counter() - start
    sentence = "Attention is all you need."
    print(f"Rust train {rust:.6f}s vocab {len(tok)}; Python train {python:.6f}s vocab {len(handmade.vocab)}")
    print("Rust tokens", tok.tokenize(sentence))
    print("Python tokens", handmade.tokenize(sentence))
    probe = "héllo 🦊\n  indentation"
    print("Unicode roundtrip", tok.decode(tok.encode(probe)) == probe)
    messages = [{"role": "user", "content": "sort 4 1 3"}, {"role": "assistant", "content": "1 3 4"}]
    print("chat", tok.apply_chat_template(messages, tokenize=False))
    print("pad/end ids", tok.pad_token_id, tok.eos_token_id)
    tok.save_pretrained(str(out / "tokenizer"))


if __name__ == "__main__":
    main()
