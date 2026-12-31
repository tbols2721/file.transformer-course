# DGX Spark workstation setup: portable checklist

The original private machine-specific setup transcript is omitted. This is a generic, read-only planning exercise.

- Review [official DGX Spark documentation](https://docs.nvidia.com/dgx/dgx-spark/) before changing OS packages or firmware.
- Record OS, kernel, Python and GPU driver versions locally without sharing identifying machine or account values.
- Use a virtual environment for this project's dependencies. Review the root requirements before installing them. Do not execute administrative commands from unreviewed examples.
- Confirm NVIDIA device visibility with `nvidia-smi` where installed and PyTorch with a small synthetic tensor. For CPU exercises, use the project's NumPy examples.
- Keep your own Git credentials, SSH keys, local networking, and experiment outputs private. Use documentation and an authorized test environment.
