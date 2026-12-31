"""CPU-only regression checks for data provenance, masking, adapters, and serialization."""
import json
import struct

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

# Optional packages (Chapter 46): skip this module cleanly when they are absent.
pytest.importorskip("peft")
pytest.importorskip("trl")
from peft import LoraConfig, get_peft_model
from build_sft_dataset import ROOT, build_preferences, build_sft, chapter24
from safetensors_reader import read_header
from trainer_sft import CompletionCollator, encode_row, load_model, rendered
from trl_sft_dpo_grpo import exact_reward


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    model, tok = load_model(tiny=True)
    assert model.device.type == "cpu"
    return model, tok


def test_sft_exact_ch24_sequence():
    old = chapter24()
    rng = np.random.default_rng(1)
    ds = build_sft()
    assert len(ds) == 256
    for row in ds:
        xs = old.random_list(rng)
        assert row == dict(prompt=old.sort_prompt(xs), completion=old.sort_answer(xs), digits=xs)


def test_dataset_seed_reproducible():
    assert build_sft(8).to_dict() == build_sft(8).to_dict()
    assert build_sft(8).to_dict() != build_sft(8, seed=99).to_dict()


def test_preferences_preserve_lazy_rater():
    ds = build_preferences(ROOT / "runs/46/ch24")
    old = chapter24()
    assert len(ds) > 0
    for row in ds:
        assert old.is_sorted_text(row["chosen"])
        assert not old.is_sorted_text(row["rejected"])
    train = {r["prompt_index"] for r in ds if r["split"] == "train"}
    test = {r["prompt_index"] for r in ds if r["split"] == "test"}
    # Preserve the original sampled-prompt split; report textual duplicates separately.
    assert not train & test


def test_roundtrip_arbitrary_bytes(tiny):
    _, tok = tiny
    text = "héllo 🦊\n  indentation"
    assert tok.decode(tok.encode(text)) == text


def test_chat_generation_is_training_prefix(tiny):
    _, tok = tiny
    prompt, completion = rendered(build_sft(1)[0], tok)
    assert prompt.endswith("<|assistant|>")
    assert completion.endswith(tok.eos_token)


def test_mask_targets_not_input_positions(tiny):
    _, tok = tiny
    row = encode_row(build_sft(1)[0], tok)
    first = next(i for i, target in enumerate(row["labels"]) if target != -100)
    assert all(label == -100 for label in row["labels"][:first])
    assert row["labels"][first:] == row["input_ids"][first:]
    assert row["labels"][-1] == tok.eos_token_id
    assert first > 0  # the preceding input position predicts the first answer target


def test_pad_equals_eos_does_not_erase_eos(tiny):
    _, tok = tiny
    tok.pad_token = tok.eos_token
    rows = [encode_row(r, tok) for r in build_sft(8)]
    batch = CompletionCollator(tok)(rows)
    for index, row in enumerate(rows):
        last = len(row["input_ids"]) - 1
        assert batch["labels"][index, last] == tok.eos_token_id
        assert torch.all(batch["labels"][index, last + 1:] == -100)
        assert torch.all(batch["attention_mask"][index, last + 1:] == 0)


def test_reject_nonextending_template(tiny):
    _, tok = tiny
    tok.chat_template = "{% if add_generation_prompt %}unexpected{% else %}different{% endif %}"
    with pytest.raises(ValueError, match="does not extend"):
        encode_row(build_sft(1)[0], tok)


def test_context_overflow_fails_closed(tiny):
    _, tok = tiny
    with pytest.raises(ValueError, match="context budget"):
        encode_row(dict(prompt="x " * 300, completion="1"), tok)


def test_lora_merge_matches_modified_adapter(tiny):
    model, tok = tiny
    peft = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"],
                          fan_in_fan_out=True, task_type="CAUSAL_LM"))
    assert sum(p.numel() for p in peft.parameters() if p.requires_grad) == 1024
    with torch.no_grad():
        for name, param in peft.named_parameters():
            if "lora_B" in name:
                param.fill_(.03)
    peft.eval()
    batch = CompletionCollator(tok)([encode_row(build_sft(1)[0], tok)])
    with torch.no_grad():
        before = peft(**batch).logits  # (1,T,V)
        merged = peft.merge_and_unload()
        after = merged(**batch).logits  # (1,T,V)
    torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)


def test_exact_reward_rejects_sorted_wrong_and_extra_text():
    assert exact_reward(["1 3 4", "1 3", "1 3 4\n", "4 1 3"], ["1 3 4"] * 4) == [1., 0., 0., 0.]


def test_header_roundtrip_and_offsets(tmp_path):
    path = tmp_path / "weight.safetensors"
    save_file({"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}, str(path))  # (2,3)
    size, header = read_header(path)
    assert header["weight"] == dict(dtype="F32", shape=[2, 3], data_offsets=[0, 24])
    assert path.stat().st_size == 8 + size + 24


@pytest.mark.parametrize("content", [b"", struct.pack("<Q", 10_000_000_000), struct.pack("<Q", 16) + b"{}"])
def test_header_rejects_truncation_and_excessive_length(tmp_path, content):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        read_header(path)


def test_ch24_cache_prefers_reader_bootstrap(tmp_path, monkeypatch):
    import build_sft_dataset
    monkeypatch.setattr(build_sft_dataset, "ROOT", tmp_path)
    for rel in ("work/chapters/ch46/ch24", "runs/46/ch24"):
        (tmp_path / rel).mkdir(parents=True)
    (tmp_path / "runs/46/ch24/pref_samples.pt").write_bytes(b"x")
    assert build_sft_dataset.ch24_cache() == tmp_path / "runs/46/ch24"
    (tmp_path / "work/chapters/ch46/ch24/pref_samples.pt").write_bytes(b"x")
    assert build_sft_dataset.ch24_cache() == tmp_path / "work/chapters/ch46/ch24"
