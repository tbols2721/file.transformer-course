"""Audit end-token gradients through the real tokenizer, collator and HF causal loss."""
from rt6_common import chapter, cli
import torch


def experiment(out, smoke, device):
    """Compare position masking with ID masking when padding and EOS share an ID."""
    sft = chapter('hf', 'trainer_sft')
    tokenizer = chapter('hf', 'train_tokenizer_hf')
    from transformers import GPT2Config, AutoModelForCausalLM
    rows = [dict(prompt='sort 3 1', completion='1 3'),
            dict(prompt='sort 4 1 3 2', completion='1 2 3 4')]
    tok = tokenizer.train([r['prompt']+r['completion'] for r in rows])
    tok.pad_token = tok.eos_token
    batch = sft.CompletionCollator(tok)([sft.encode_row(r, tok) for r in rows])
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=len(tok), n_layer=1 if smoke else 2, n_head=2, n_embd=32,
                     n_positions=128, bos_token_id=tok.eos_token_id,
                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    correct = batch['labels'].clone()  # (B,T), HF shifts internally
    wrong = correct.masked_fill(batch['input_ids'] == tok.pad_token_id, -100)
    end_positions = (correct[:, 1:] == tok.eos_token_id)  # (B,T-1), predicted end targets
    results = []
    for name, labels in [('position_mask', correct), ('ID_mask', wrong)]:
        model.zero_grad(set_to_none=True)
        output = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], labels=labels)
        output.logits.retain_grad()
        output.loss.backward()
        gradients = output.logits.grad[:, :-1]  # (B,T-1,V)
        results.append(dict(arm=name, supervised=int((labels[:, 1:] != -100).sum()),
                            eos_targets=int((labels[:, 1:] == tok.eos_token_id).sum()),
                            loss=float(output.loss.detach()),
                            eos_position_grad_l1=float(gradients[end_positions].abs().sum())))
    return dict(rows=results, input_ids=batch['input_ids'].tolist(), labels=correct.tolist(),
                pad_equals_eos=tok.pad_token_id==tok.eos_token_id,
                scope='fixed sorting examples, random GPT-2, no training or quality claim')


def summarize(r):
    return 'arm supervised_targets EOS_targets loss_nats EOS_position_gradient_L1\n' + '\n'.join(
        f"{v['arm']} {v['supervised']} {v['eos_targets']} {v['loss']:.6f} {v['eos_position_grad_l1']:.6f}" for v in r['rows'])


def main(argv=None):
    return cli(46, experiment, summarize, argv)


if __name__ == '__main__':
    main()
