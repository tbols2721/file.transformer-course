# Mixture-of-experts reading path

Start with Jacobs's learned division of labor and Jordan–Jacobs's hierarchy, then read Shazeer's sparse layer and Switch's simpler router. Continue with GShard's distributed execution, GLaM's cost comparisons, sparse upcycling's checkpoint reuse, Mixtral's released model, and finally DeepSeek-V3's combined architecture and training system.

| file | explainer | one-line hook | difficulty | read at chapter |
|---|---|---|---|---|
| [jacobs_adaptive_mixtures_local_experts_web.pdf](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf) | [Adaptive mixtures](jacobs_adaptive_mixtures_local_experts_web.md) | Learn which expert should handle each case instead of blending away its mistakes. | 2/5 | 12.10, historical prerequisite |
| [jordan_jacobs_hierarchical_mixtures_experts_web.pdf](https://www.cs.toronto.edu/~hinton/absps/hme.pdf) | [Hierarchical mixtures](jordan_jacobs_hierarchical_mixtures_experts_web.md) | Multiply gate probabilities down a tree and fit it with EM. | 3/5 | 12.10, historical prerequisite |
| [shazeer_sparsely_gated_moe_1701.06538.pdf](https://arxiv.org/pdf/1701.06538) | [Sparsely-gated MoE](shazeer_sparsely_gated_moe_1701.06538.md) | Skip most expert computations while keeping a large bank of weights. | 3/5 | 12.10; 21.4, 21.12 |
| [fedus_switch_transformers_2101.03961.pdf](https://arxiv.org/pdf/2101.03961) | [Switch Transformers](fedus_switch_transformers_2101.03961.md) | Route to one expert while preserving a gradient through its probability. | 3/5 | 12.10 |
| [lepikhin_gshard_2006.16668.pdf](https://arxiv.org/pdf/2006.16668) | [GShard](lepikhin_gshard_2006.16668.md) | Bound expert capacity and let a compiler distribute the tensor operations. | 4/5 | 22.10, suggested placement |
| [du_glam_2112.06905.pdf](https://arxiv.org/pdf/2112.06905) | [GLaM](du_glam_2112.06905.md) | Separate stored capacity from active arithmetic and measured training energy. | 3/5 | 22.5, 22.10, suggested placement |
| [komatsuzaki_sparse_upcycling_2212.05055.pdf](https://arxiv.org/pdf/2212.05055) | [Sparse upcycling](komatsuzaki_sparse_upcycling_2212.05055.md) | Turn a trained dense FFN into independent expert copies and keep training. | 3/5 | 22, suggested placement; planned 35.6 code |
| [jiang_mixtral_of_experts_2401.04088.pdf](https://arxiv.org/pdf/2401.04088) | [Mixtral](jiang_mixtral_of_experts_2401.04088.md) | See how top-two expert FFNs work in an open decoder language model. | 3/5 | 12.10; revisit after 22 |
| [deepseek_v3_2412.19437.pdf](https://arxiv.org/pdf/2412.19437) | [DeepSeek-V3](deepseek_v3_2412.19437.md) | Combine shared experts, workload-controlled routing, and a large training system. | 5/5 | 22.10, suggested placement |
