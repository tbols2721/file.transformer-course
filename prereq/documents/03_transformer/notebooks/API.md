# Reconstruction API and feature contract

This record fixes the shared NumPy interface between the visible foundations/forward notebooks00–05 and manual-backward/training/decoding notebooks06–11. It does not change the accepted paper model, frozen protocol, or results. `reference.py` is assembled from code cells with `metadata.exports`; `reference_provenance.json` records exact notebook, cell ID, export names, and source SHA256. `notebook_support.reuse_stage` prints the exact earlier cell source before executing it. Every notebook initializes imports/state itself and runs without a previous kernel.

## Conventions and configuration

Token IDs: PAD0, BOS1, EOS2, data3..V−1. These differ from the accepted paper experiment's BOS0/data1..4. Activations/parameters use float64; token arrays use integer(B,L). B=batch,S=source length,T=decoder length,D=model width,H=head count,K=D/H,F=FF width,V=vocabulary. Row vectors multiply weights on the right.

`make_config(vocab_size=7,d_model=16,heads=2,d_ff=32,layers=2,dropout=.1,epsilon=1e-5,tie_embeddings=False,shared_vocab=False)` returns a plain dictionary. `layers` is the depth of each stack. `initialize(config,seed=0)` returns a flat-name dictionary of canonical parameter arrays; `parameter_shapes(config)` audits dimensions without allocating them. Notebook00 first uses the default toy vocabulary7 to check the original6/512/8/2048 head-width/depth axes, then separately declares V37000 for its symbolic original-width tied/untied parameter inventory (63,082,632/100,970,632 coordinates). Neither is the paper's exact published count or original-scale training evidence; no original-width arrays are allocated. Actual depth6 numerical tests retain tiny widths.

Untied names: `source_embedding`, `target_embedding`, `output.W`, `output.b`. Tied names: `shared_embedding`, `output.b`, with no duplicate source/target/output matrix parameters. Tying requires `shared_vocab=True` to assert the same token-ID-to-symbol meanings; equal table sizes alone do not qualify. Layer prefixes are `encoder.i`/`decoder.i`; attention suffixes `.self.Wq/Wk/Wv/Wo` and `.cross.Wq/Wk/Wv/Wo`; FF `.ff.W1/b1/W2/b2`; normalization `.normj.gain/.bias`. Backward accumulates source lookup, decoder lookup, and transpose output-projection derivatives into the one shared table.

## Primitive signatures and caches

| Forward | Return/cache | Backward |
|---|---|---|
| `linear_forward(x,w,b=None)` |y,(x,w,b)|`linear_backward(dy,cache)`→dx,dw,db; dbNone without bias |
| `attention_forward(q,k,v,keep=None)` |y,dict(q,k,v,weights,scale)|`attention_backward(dy,cache)`→dq,dk,dv |
| `layernorm_forward(x,gain,bias,epsilon=1e-5)` |y,(normalized,inv_std,gain)|`layernorm_backward(dy,cache)`→dx,dgain,dbias |
| `dropout_forward(x,rate,training=False,rng=None)` |y,multiplier; evaluation multiplier1|`dropout_backward(dy,multiplier)`→dy*multiplier |
| `embedding_forward(ids,table,d_model)` |scaled lookup+positions,(ids,table.shape,sqrtD)|`embedding_backward(dy,cache)`→scatter-added dtable |
| `multihead_forward(query,memory,params,prefix,config,keep=None)` |y,dict(prefix,qlinear,klinear,vlinear,attention,joined,outputlinear)|`multihead_backward(dy,cache,config)`→dquery,dmemory,local-gradient-dict |
| `ff_forward(x,params,prefix)` |y,dict(first,preactivation,second,prefix)|`ff_backward(dy,cache)`→dx,local-gradient-dict |

Local gradient dictionary names already include the full parameter prefix. Multihead memory derivative sums key and value routes; the self-attention caller additionally adds the query route because query/memory share the same input. No cache/parameter mutation may occur between matching forward/backward operations.

## Complete forward contract

`forward(source_ids,decoder_ids,params,config,source_keep=None,decoder_keep=None,training=False,rng=None)` returns(logits,cache), logits(B,T,V). Decoder column0 must contain BOS1. Defaults are IDs!=PAD. Supplied masks are boolean(B,L), may hide extra nonPAD keys, and cannot permitPAD. Every source row needs a permitted key; decoder BOS must remain permitted. Decoder self mask combines its key mask with j<=i. Padded query outputs remain mathematically defined and are discarded by downstream loss/metrics; masks remove keys rather than forcibly zeroing all query rows.

**The loss mask is separate:** `loss_keep=targets!=PAD`, not decoder_keep. Shifted EOS can be a decoder input when the corresponding target isPAD. Source/decoder padding masks and target-loss masks have different jobs. The reference forward does not suppress special-token output logits; loss and decoding declare their own target/smoothing/generation policies.

Root cache keys: source_embedding,decoder_embedding,source_dropout,decoder_dropout,encoder(list),decoder(list),output(linear cache),memory,decoder_final,tied.

Encoder layer keys: self,self_dropout,norm1,ff,ff_dropout,norm2. Decoder layer keys: self,self_dropout,norm1,cross,cross_dropout,norm2,ff,ff_dropout,norm3. Every decoder layer reads the final encoder memory; whole backward must accumulate all memory derivatives before reversing the encoder stack.

## Original-feature map and limits

Notebooks01–05 teach raw-symbol IDs and a scoped deterministic BPE example, embeddings/positions, scaled attention, heads, source/decoder padding, causal masks, right shift, residuals, FFN, population-coordinate layer normalization and original post-normalization, configurable stack depth, and guarded tied weights. Dropout is applied to embedding+position sums and each sublayer output before residual addition/LN, matching the explicit training description in section5.4. No probability dropout is silently added. The paper's parsing discussion also mentions attention dropout; this reference's omission of a probability-dropout option is a stated convention, not a claim that every paper experiment omitted it.

The second half adds whole-model manual backprop; valid-token CE and label smoothing; Adam and warm-up/inverse-square-root schedule; actual small training/evaluation; greedy/beam/EOS decoding; and end-to-end audits. The complete series and its fresh-kernel execution receipts are linked in the notebook README; unfilled capstone learner attempts remain explicitly unattempted. There is no WMT preprocessing/download, BLEU recreation, GPU throughput study, or original-scale learning claim.

Known local conventions: ReLU derivative0 at its kink; key-only padding with ignored padded targets; no attention projection biases; independent source/target vocabularies unless explicitly shared. Inverted dropout uses one explicit generator; backward reuses the exact stored multiplier. Evaluation is identity and uses no random mask. Fixed-mask finite differences, valid-logit/gradient append-padding checks at depths2/6, and tied coordinate checks belong in the numerical audit.
