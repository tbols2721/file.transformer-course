"""Checked examples and changed-input solutions for the tokenizer supplement."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("bpe", Path(__file__).with_name("08_bpe_from_scratch.py"))
bpe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bpe)


def main():
    raw = "a</w>b"
    t = bpe.BPETokenizer().train_from_counts({raw: 1}, 0)
    ids = t.encode(raw)
    print("literal marker IDs:", ids)
    print("display labels:", [t.id_to_token[i] for i in ids])
    print("data payloads:", [t._id_to_symbol[i].text for i in ids])
    print("boundary flags:", [t._id_to_symbol[i].end for i in ids])
    print("decoded:", repr(t.decode(ids)))
    historical = "".join(t.id_to_token[i] for i in ids).replace(bpe.EOW, "")
    assert historical == "ab"
    print("historical global deletion:", repr(historical))
    assert t.decode(ids) == raw and t.unk_id not in ids
    t = bpe.BPETokenizer().train_from_counts({"<pad>": 1}, 4)
    for line, labels in t.encode_word_trace("<pad>"):
        print(line + ":", labels)
    assert t.pad_id == 0 and t.encode("<pad>") == [13, 9]
    assert t.decode([0, 13, 9]) == "<pad>"
    print("control ID / data ID:", t.pad_id, t.encode("<pad>")[0])
    print("same labels:", repr(t.id_to_token[0]), repr(t.id_to_token[13]))
    print("literal pad decoded:", repr(t.decode(t.encode("<pad>"))))
    print("controls visible:", repr(t.decode(t.encode("<pad>", add_special=True), skip_special=False)))
    # Changed-input answers are asserted from literal expectations, not generated
    # by the same display-label deletion shortcut being tested.
    counts = {"c</w>d": 2, "<eos>": 1, "cd": 1}
    alphabet = sorted(set("c</w>d<eos> \t\n"))
    for budget in [0, 2, 20]:
        t = bpe.BPETokenizer().train_from_counts(counts, budget, alphabet=alphabet)
        assert t.decode(t.encode("c</w>d\t<eos>\n")) == "c</w>d\t<eos>\n"
        assert t.decode(t.encode("<eos>", add_special=True)) == "<eos>"
        assert t.decode(t.encode("<eos>", add_special=True), skip_special=False) == "<bos><eos><eos>"
        assert t.encode("") == [] and t.encode("", add_special=True) == [1, 2]
        assert t.decode(t.encode("z")) == "<unk>"
    sparse = bpe.BPETokenizer().train_from_counts({"cd": 1}, 0)
    assert sparse.decode(sparse.encode("c d")) == "c<unk>d"
    normalized = bpe.normalize_ws("c\t d\n")
    assert normalized == "c d"
    assert t.decode(t.encode(normalized)) == "c d"
    print("changed literal decoded:", repr(t.decode(t.encode("c</w>d\t<eos>\n"))))
    print("missing space decoded:", repr(sparse.decode(sparse.encode("c d"))))
    print("intentional normalization:", repr(normalized))
    print("empty with controls:", t.encode("", add_special=True))
    print("changed-input solutions: checked")


if __name__ == "__main__":
    main()
