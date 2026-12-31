"""The same SFT loop, with PEFT owning the low-rank parameterization."""
from trainer_sft import parser, run

if __name__ == "__main__":
    run(parser().parse_args(), lora=True)
