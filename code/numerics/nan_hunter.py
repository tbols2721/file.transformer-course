"""Fail at module boundaries; intentional attention masks need separate handling."""
import argparse
import warnings
import torch


def check_finite(name, value):
    if isinstance(value,torch.Tensor) and not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f'{name}: nonfinite tensor shape={tuple(value.shape)} dtype={value.dtype}')
    if isinstance(value,(tuple,list)):
        for i,item in enumerate(value):
            check_finite(f'{name}[{i}]',item)
    if isinstance(value,dict):
        for key,item in value.items():
            check_finite(f'{name}[{key}]',item)


def install_hooks(model):
    handles = []
    for name,module in model.named_modules():
        if not list(module.children()):
            def hook(mod, inputs, output, label=name or 'root'):
                check_finite(label+' input',inputs)
                check_finite(label+' output',output)
            handles.append(module.register_forward_hook(hook))
    return handles


class BadLog(torch.nn.Module):
    def forward(self,x):
        return x.log()  # same shape as x


def demo():
    model = torch.nn.Sequential(torch.nn.Identity(),BadLog())
    handles = install_hooks(model)
    try:
        model(torch.tensor([0.,1.]))  # (2,)
    except FloatingPointError as exc:
        print('hook caught:',exc)
    finally:
        for handle in handles:
            handle.remove()
    x = torch.tensor(0.,requires_grad=True)  # scalar
    # Hide the verbose traceback here only; detect_anomaly still raises and names the backward op.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            with torch.autograd.detect_anomaly(check_nan=True):
                (x/x).backward()
        except RuntimeError as exc:
            print('anomaly caught:',str(exc).splitlines()[0])
    print('hook handles removed:',len(handles))


if __name__=='__main__':
    demo()
