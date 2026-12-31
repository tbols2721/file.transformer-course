# Post-training and reasoning: reading path

Start with human preference learning, PPO, and InstructGPT, then compare Constitutional AI and DPO before moving from chain-of-thought prompting to GRPO and R1. Read RAG before ReAct and Toolformer to separate retrieval from action loops; take the independent LoRA → QLoRA branch when Chapter 17 makes adapter training concrete.

| file | explainer | one-line hook | difficulty | read at chapter |
|---|---|---|---|---|
| [christiano_rl_from_human_preferences_1706.03741.pdf](https://arxiv.org/pdf/1706.03741) | [christiano_rl_from_human_preferences_1706.03741.md](christiano_rl_from_human_preferences_1706.03741.md) | Learn what people want from pairs of behavior clips. | 3/5 | 12 |
| [schulman_ppo_1707.06347.pdf](https://arxiv.org/pdf/1707.06347) | [schulman_ppo_1707.06347.md](schulman_ppo_1707.06347.md) | Reuse RL samples while discouraging excessive policy updates. | 4/5 | 12 |
| [ouyang_instructgpt_2203.02155.pdf](https://arxiv.org/pdf/2203.02155) | [ouyang_instructgpt_2203.02155.md](ouyang_instructgpt_2203.02155.md) | Turn next-token prediction into instruction following. | 3/5 | 12 |
| [bai_constitutional_ai_2212.08073.pdf](https://arxiv.org/pdf/2212.08073) | [bai_constitutional_ai_2212.08073.md](bai_constitutional_ai_2212.08073.md) | Use written principles to generate critiques and preference labels. | 3/5 | 12 |
| [rafailov_dpo_2305.18290.pdf](https://arxiv.org/pdf/2305.18290) | [rafailov_dpo_2305.18290.md](rafailov_dpo_2305.18290.md) | Train on preferences with a direct classification loss. | 4/5 | 12 |
| [wei_chain_of_thought_2201.11903.pdf](https://arxiv.org/pdf/2201.11903) | [wei_chain_of_thought_2201.11903.md](wei_chain_of_thought_2201.11903.md) | Show worked solutions so answer tokens can use intermediate steps. | 2/5 | 24 |
| [shao_deepseekmath_grpo_2402.03300.pdf](https://arxiv.org/pdf/2402.03300) | [shao_deepseekmath_grpo_2402.03300.md](shao_deepseekmath_grpo_2402.03300.md) | Compare sibling answers instead of training a value model. | 4/5 | 24 |
| [guo_deepseek_r1_2501.12948.pdf](https://arxiv.org/pdf/2501.12948) | [guo_deepseek_r1_2501.12948.md](guo_deepseek_r1_2501.12948.md) | Reward verifiable answers, then build a usable reasoning assistant. | 4/5 | 24 |
| [lewis_rag_2005.11401.pdf](https://arxiv.org/pdf/2005.11401) | [lewis_rag_2005.11401.md](lewis_rag_2005.11401.md) | Generate answers while summing over retrieved passages. | 3/5 | 24 |
| [yao_react_2210.03629.pdf](https://arxiv.org/pdf/2210.03629) | [yao_react_2210.03629.md](yao_react_2210.03629.md) | Alternate reasoning, external actions, and returned observations. | 3/5 | 24 |
| [schick_toolformer_2302.04761.pdf](https://arxiv.org/pdf/2302.04761) | [schick_toolformer_2302.04761.md](schick_toolformer_2302.04761.md) | Keep tool calls when their results reduce prediction loss. | 3/5 | 24 |
| [hu_lora_2106.09685.pdf](https://arxiv.org/pdf/2106.09685) | [hu_lora_2106.09685.md](hu_lora_2106.09685.md) | Freeze a large matrix and train a small factored update. | 3/5 | 17 |
| [dettmers_qlora_2305.14314.pdf](https://arxiv.org/pdf/2305.14314) | [dettmers_qlora_2305.14314.md](dettmers_qlora_2305.14314.md) | Store the frozen base in four bits while training adapters. | 4/5 | 17 |
