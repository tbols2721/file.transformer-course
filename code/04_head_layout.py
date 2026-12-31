"""Chapter 4.4–4.5: trace values, then inspect dense CPU tensor storage.

Run from the repository root: OMP_NUM_THREADS=4 .venv/bin/python code/04_head_layout.py
No learner files are read or written.
"""
import numpy as np
import torch


def check_membership(original, heads):
    """Check every value against its original batch/token/feature address."""
    batch, tokens, features = original.shape
    head_count = heads.shape[1]
    width = features // head_count
    assert heads.shape == (batch, head_count, tokens, width)
    for b in range(batch):
        for t in range(tokens):
            for h in range(head_count):
                for d in range(width):
                    assert heads[b, h, t, d] == original[b, t, h * width + d]


def main():
    x = np.arange(24).reshape(2, 3, 4)               # (B, T, D)
    split = x.reshape(2, 3, 2, 2)                   # (B, T, H, Dk)
    heads = split.transpose(0, 2, 1, 3)             # (B, H, T, Dk)
    wrong = x.reshape(2, 2, 3, 2)                   # (B, H, T, Dk), wrong membership
    check_membership(x, heads)
    try:
        check_membership(x, wrong)
    except AssertionError:
        pass
    else:
        raise AssertionError('the wrong layout passed the membership check')
    merged = heads.transpose(0, 2, 1, 3).reshape(2, 3, 4)  # (B, T, D)
    assert np.array_equal(merged, x)
    print('batch 0 tokens:', x[0].tolist())
    print('batch 0 head 0:', heads[0, 0].tolist())
    print('batch 0 head 1:', heads[0, 1].tolist())
    print('batch 0 wrong head 0:', wrong[0, 0].tolist())
    print('prediction values:', heads[1, 1, 0, 0], wrong[1, 1, 0, 0])
    print('all element mappings, round-trip, wrong-layout rejection: passed')

    tx = torch.arange(24).view(2, 3, 4)             # (B, T, D)
    th = tx.view(2, 3, 2, 2).transpose(1, 2)        # (B, H, T, Dk)
    check_membership(tx, th)
    assert th.untyped_storage().data_ptr() == tx.untyped_storage().data_ptr()
    assert not th.is_contiguous()
    assert th.view(2, 2, 3, 1, 2).untyped_storage().data_ptr() == tx.untyped_storage().data_ptr()
    try:
        th.view(2, 3, 4)
    except RuntimeError:
        print('direct head-first view to (B, T, D): rejected')
    else:
        raise AssertionError('expected incompatible strides')
    copied = th.contiguous()                       # (B, H, T, Dk)
    reshaped = th.reshape(2, 3, 4)                  # (B, T, D), wrong membership
    assert copied.untyped_storage().data_ptr() != th.untyped_storage().data_ptr()
    assert reshaped.untyped_storage().data_ptr() != th.untyped_storage().data_ptr()
    assert torch.equal(copied, th)
    assert not torch.equal(reshaped, tx)
    restored = th.transpose(1, 2).contiguous().view(2, 3, 4)  # (B, T, D)
    assert torch.equal(restored, tx)
    assert tx.contiguous() is tx
    print('torch:', torch.__version__)
    print('input strides:', tx.stride(), 'head-first strides:', th.stride())
    print('shared storage, compatible noncontiguous view, copies, merge: passed')


if __name__ == '__main__':
    main()
