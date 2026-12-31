"""Make an isolated d_k edit of the existing attention demonstration."""
from pathlib import Path


def make_copy(source, destination):
    original = source.read_text(encoding="utf-8")
    target = "for d_k in [4, 64, 512]:"
    if original.count(target) != 2:
        raise ValueError("source changed; inspect demo_why_scale before editing")
    destination.parent.mkdir(parents=True, exist_ok=True)
    edited = original.replace(target, "for d_k in [8, 32, 128]:")
    destination.write_text(edited, encoding="utf-8")
    return edited


DEFAULT_DESTINATION = "work/day0/attention_dk.py"  # the reader's folder, where the primer's next command reads


def main(destination=DEFAULT_DESTINATION):
    source = Path("code/01_attention_numpy.py")
    destination = Path(destination)
    make_copy(source, destination)
    print(f"saved {destination.as_posix()}")
    print("changed both d_k lists: [4, 64, 512] -> [8, 32, 128]")
    print("original source preserved")

if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
