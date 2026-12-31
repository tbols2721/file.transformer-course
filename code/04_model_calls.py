"""CPU TinyNet construction/call trace; no training or import-time execution."""
import argparse

import torch
from torch import nn


class TinyNet(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.layer1 = nn.Linear(2, hidden)  # weight (hidden, 2), bias (hidden,)
        self.layer2 = nn.Linear(hidden, 2)  # weight (2, hidden), bias (2,)

    def forward(self, x):  # x: (B, 2)
        h = torch.relu(self.layer1(x))  # (B, hidden)
        return self.layer2(h)  # (B, 2)


def set_example_weights(model):
    """Hand-set a hidden=2 model for transparent arithmetic, not learned XOR."""
    with torch.no_grad():
        model.layer1.weight.copy_(torch.tensor([[1., 2.], [-1., 1.]]))  # (2, 2)
        model.layer1.bias.copy_(torch.tensor([0., -1.]))  # (2,)
        model.layer2.weight.copy_(torch.tensor([[1., -1.], [2., 1.]]))  # (2, 2)
        model.layer2.bias.copy_(torch.tensor([1., 0.]))  # (2,)


def snapshot(model):
    return {name: value.clone() for name, value in model.state_dict().items()}


def trace():
    torch.manual_seed(0)
    model = TinyNet(hidden=2)
    set_example_weights(model)
    print("state keys:", list(model.state_dict()))
    print("parameter shapes:", [tuple(p.shape) for p in model.parameters()])
    before = snapshot(model)
    layer1, layer2 = model.layer1, model.layer2
    events = []

    def before_call(module, args):
        events.append("enter " + type(module).__name__)

    def after_call(module, args, output):
        events.append("leave " + type(module).__name__)
        if module is layer1:
            print("layer1:", output.tolist())  # (B, 2)
            print("relu:", torch.relu(output).tolist())  # (B, 2)

    handles = []
    for module in (model, layer1, layer2):
        handles.append(module.register_forward_pre_hook(before_call))
        handles.append(module.register_forward_hook(after_call))
    X = torch.tensor([[0., 1.], [1., 0.]])  # (B=2, 2)
    try:
        with torch.no_grad():
            logits = model(X)  # (B=2, 2)
    finally:
        for handle in handles:
            handle.remove()
    print("logits:", logits.tolist())
    print("call order:", " -> ".join(events))
    changed_X = torch.tensor([[2., 2.]])  # (B=1, 2)
    with torch.no_grad():
        changed = model(changed_X)  # (B=1, 2)
        repeat = model(X)  # (B=2, 2)
    print("changed input:", changed.tolist())
    print("repeat equal:", torch.equal(logits, repeat))
    print("same layers:", model.layer1 is layer1 and model.layer2 is layer2)
    print("state unchanged:", all(torch.equal(before[k], v)
                                 for k, v in model.state_dict().items()))
    print("local h stored:", hasattr(model, "h"))


def solutions():
    torch.manual_seed(0)
    model = TinyNet(hidden=2)
    set_example_weights(model)
    X = torch.tensor([[-1., 2.], [0., 0.], [3., -2.]])  # (B=3, 2)
    with torch.no_grad():
        print("input transfer:", model(X).tolist())  # (B=3, 2)
        model.layer2.bias.add_(torch.tensor([2., -1.]))  # (2,)
        print("bias transfer:", model(X).tolist())  # (B=3, 2)
    wide = TinyNet(hidden=3)
    print("width transfer:", [tuple(p.shape) for p in wide.parameters()])
    with torch.no_grad():
        print("width output shape:", tuple(wide(X).shape))  # (B=3, 2)
    try:
        model(torch.zeros(1, 3))  # invalid (B=1, 3)
    except RuntimeError:
        print("wrong feature width: rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("trace", "solutions"))
    args = parser.parse_args()
    {"trace": trace, "solutions": solutions}[args.mode]()


if __name__ == "__main__":
    main()
