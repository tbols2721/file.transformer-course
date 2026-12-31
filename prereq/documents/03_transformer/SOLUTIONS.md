# Worked Transformer solutions

## 1. Objects and representation

A sequence is an ordered list; a token is one discrete symbol. An embedding is the learned feature row selected by its ID. A contextual representation is a row depending on other permitted positions as well as its own token. The encoder constructs source memory; the decoder uses memory and output prefixes to predict next tokens. A logit is an unconstrained score before probability normalization. Autoregressive means a next-token distribution conditions on preceding outputs. Integer IDs name categories:4 is an index, not a measured amount twice2, and embedding rows need not have any numerical ratio.

## 2. Shapes and axes

Source IDs(3,5); source embeddings(3,5,12); head queries(3,3,2,4); cross keys(3,3,5,4); scores(3,3,2,5); joined output(3,2,12); decoder FF hidden(3,2,20); logits(3,2,7). Attention softmax normalizes the last key-position axis of length5 in cross-attention. Layer normalization reduces each row's last feature axis of length12. The batch and head axes do not exchange information in a single attention head calculation.

## 3. Translation

“Softmax of Q times the transpose of the key matrix divided by square root of head width, multiplied by the value matrix.” This names symbols; the semantic version is “compare each query with every allowed key by a scaled dot product, normalize those scores into a distribution over key positions, then mix the corresponding values.” NumPy: `scores=(q @ np.swapaxes(k,-1,-2))/np.sqrt(q.shape[-1])`; apply mask with `np.where(keep,scores,-np.inf)`; subtract row maximum, exponentiate, divide by row sum on axis-1; finally `weights @ v`. Attention normalizes over candidate key positions; feature coordinates were contracted in the dot products.

## 4. Stable normalization

Exponentials[1,3] sum4, so probabilities[.25,.75]. Adding1000 multiplies both formal exponentials by exp1000, which cancels algebraically but overflows float64 if evaluated. Subtracting the new maximum yields[-ln3,0], exponentials[1/3,1], sum4/3, again[.25,.75]. Stable algebra prevents an intermediate overflow; it is not a change of the intended probabilities.

## 5. Softmax derivative

With Z=sum exp(z_r), quotient rule gives `(delta_ij exp(z_i) Z-exp(z_i)exp(z_j))/Z²`, equal to `p_i(delta_ij-p_j)`. Incoming g gives weighted mean.25*2+.75*(-1)=-.25. Logit derivatives are.25*(2+.25)=.5625 and.75*(-1+.25)=-.5625. Their sum0 expresses invariance to a uniform logit shift; increasing both scores together cannot change this output loss through softmax.

## 6. Attention and reverse trace

Scores[0,ln3],weights[.25,.75],output5. Value gradients are weights[.25,.75]. Weight derivatives are values[2,6]; their weighted mean5. Score derivatives[.25*(2-5),.75*(6-5)]=[-.75,.75]. Query derivative is(-.75)*0+.75*ln3=.75ln3≈.823959. Key derivatives are score derivatives times query,[-.75,.75]. Width1 gives scale1. With equal values2, output2 and score/query/key derivatives0; value derivatives still[.25,.75]. Scores cannot affect a mixture of identical values.

## 7. Scaling assumptions

Independence of q_l and k_l gives E(q_l*k_l)=0 and E(q_l²*k_l²)=1, hence each product has variance1. Independence across coordinates makes variance of their sumK. Dividing by sqrtK divides variance byK, leaving1. Correlated products add covariance terms; nonunit coordinate variance also changes the result. Learned representations need not satisfy the assumed independent random model, so the calculation motivates scaling rather than guaranteeing exact activation variance.

## 8. Head preservation and mixing

Concatenation produces row[2,6]. Right multiply by Wo gives[2+6,2-6]=[8,-4]. Concatenation preserves each head's output coordinates; Wo combines them. Neither a head's scalar nor the final negative coordinate needs to be a probability. Convex-mixture constraints apply inside a head before this learned projection.

## 9. Mask rows

Keep is[[true,false,false],[true,true,false],[true,true,true]]. Zero allowed scores yield[[1,0,0],[.5,.5,0],[1/3,1/3,1/3]]. A forbidden score0 has exponential1 and receives nonzero weight, so multiplying a score by zero does not exclude it. Negative infinity has exponential0. All forbidden means denominator0, and subtracting a negative-infinite maximum is invalid; the implementation rejects it. The diagonal guarantees at least one candidate in our causal mask.

## 10. Shift and leakage

Decoder[0,2,4,1] with BOS0. Row0 predicts2 with no previous output; row1 predicts4 with history[2]; row2 predicts1 with[2,4]; row3 predicts3 with[2,4,1]. Unshifted rowi contains targeti, so its own residual and diagonal attention path can reveal the answer. With shifted full attention, row0 can read row1 containing2, its correct target; row1 can read row2 containing4, and row2 can read row3 containing1. The final target3 is absent from this decoder input because shifting drops it; row3 has no future row. The earlier rows nevertheless have direct own-label leaks through later rows. The correct safeguards concern both the meaning of rows and the permitted edges.

## 11. Position pairs

At p0:[0,1,0,1]. At p1:[sin1,cos1,sin.01,cos.01]≈[.841471,.540302,.00999983,.999950]. For frequency w, set a=pw,b=rw. Column pair `[sin(a+b),cos(a+b)]^T` equals matrix[[cosb,sinb],[-sinb,cosb]] times `[sina,cosa]^T`. Coefficients depend on offsetr andw, notp. A learned network could use this structure, but a representation admitting a rule does not show its optimizer learned that rule or can apply it at unseen lengths.

## 12. Repeated embedding rows

Embedding scaling is sqrtD=2. Sum incoming derivatives first:[1,2]+[-3,4]=[-2,6]; multiply2 gives[-4,12]. Other unused rows receive0 from these occurrences. Last-write-wins would keep only[-6,8] if the second occurrence overwrote the first. That is a reverse accumulation defect, regardless of correct forward lookup outputs.

## 13. Layer normalization forward

Mean2,centered[-1,1],population variance(1+1)/2=1. Inverse standard deviation1/sqrt1.25≈.894427. Normalized[-.894427,.894427], then output[2*(-.894427)+.5,.894427-.5]=[-1.288854,.394427]. A constant row has centered0, normalized0, output beta[.5,-.5]. Normalized variance=.8, since v/(v+epsilon)=1/1.25; learned gain/bias change output moments again.

## 14. Layer normalization backward

u=[1,0],mean(u)=.5,n=[-.894427,.894427],mean(u*n)=-.447214. The bracket is[1-.5-.4,0-.5-(-.4)]=[.1,-.1]. Multiplying a=.894427 gives[.0894427,-.0894427]. Epsilon affects a andn; it makes this derivative nonzero. In width2 with epsilon0, normalization is locally a fixed sign pattern away from equal inputs, so this derivative would be0. Dropping epsilon changes the function being differentiated.

## 15. Feed-forward derivatives

U=[1,-1],ReLU outputR=[1,0],Y=[2.5,2.5]. barY=[1,1]. barW2 is outer product[[1,1],[0,0]],barb2=[1,1]. barR=barY W2^T=[5,9]; ReLU gate[1,0] gives barU=[5,0]. barW1=x^T barU=[[5,0],[-10,0]],barb1=[5,0],barx=barU W1^T=[5,0]. At zero our chosen backward value is0; classical derivative does not exist there. Shared parameter derivatives add over rows when the batch has more than this one row.

## 16. Decoder order

Masked self-attention, residual addition, LN_d1; cross-attention, residual addition, LN_d2; feed-forward, residual addition, LN_d3. Cross-attention explicitly reads source memory. Earlier source influence can then flow through the feed-forward block, although the FF block itself never indexes source rows. Post-normalization is LN(x+f(x)); pre-normalization is x+f(LN(x)). Their order, intermediate quantities, and derivative routes differ.

## 17. Accumulating branches

At a cross-attention residual sum D1+cross(D1,M), D1 receives the direct residual derivative plus the query projection path. M receives both key and value projection paths. A self-attention residual X+self(X,X) sends direct residual, query, key, and value derivatives to the same X. These must add; assigning one branch derivative over another loses a dependency. Encoder backward starts from the cross-attention memory derivative even though there is no separate encoder classification loss.

## 18. Cross entropy scale

In this abstract binary example,0 names a target class, unlike BOS0 in the experiment. p=[.25,.75],correct0,L=-ln.25=ln4≈1.386294. Single-token logit gradient[-.75,.75]. In a mean over two tokens this row contributes[-.375,.375]. Bias is used for every row, so each row's already-scaled derivative adds into that shared parameter. Averaging again would incorrectly divide by the number of tokens twice. The vocabulary derivatives sum0 because uniform logit shifts leave probabilities unchanged.

## 19. Two kinds of prefix

Suppose references[A,B] but the first greedy output isC. Teacher-forced row1 estimates P(B|A,source); generation estimates P(next|C,source). Even a high probability ofB afterA need not implyB afterC. CE evaluates the reference-prefix conditional factors; greedy accuracy evaluates the trajectory the model generates. Training can process reference-prefix rows in parallel under a causal mask, but generation must first discover each earlier output token. Parallel layer computation does not remove that sequential decision boundary.

## 20. Accuracy denominators

Token denominator48*4=192, so token accuracy150/192=.78125. Exact denominator48, so sequence accuracy32/48=2/3≈.666667. An exact sequence supplies four correct tokens, but partially correct sequences add tokens without adding exact sequences. These are48 distinct held-out length-four sources; they supply no evidence at length8.

## 21. Identity baseline expectation

For uniform independent source[a,b,c,d], reversal is[d,c,b,a]. At any position, its input token equals the paired opposite token with probability1/4, so expected token accuracy1/4. Exact correctness requires a=d and b=c; independent constraints give probability1/16. There are16 palindromes among256 sources. A split is a particular subset of48 or160, so its observed frequencies need not exactly equal these full-population expectations. Do not substitute the expectation for the actual measured baseline.

## 22. Marginal baseline

Add one to each count:[2,4,1,1],total8,probabilities[.25,.5,.125,.125]. Argmax ID2. A tied maximum selects the smallest corresponding ID under the declared rule. Test-label fitting would adapt the procedure to the protected evaluation labels and make the reported performance no longer held-out for that fit. The baseline estimates only training position marginals; it ignores conditional source information.

## 23. Evidence roles

Source rotation tests sensitivity/usefulness of matched conditioning in one corrupted-input comparison; it does not isolate each architectural component or retrain without them. Finite differences compare implemented local derivatives to numerical slopes; they do not validate the dataset or establish universal correctness. A disjoint split excludes exact source overlap; it does not exclude all forms of distribution leakage or establish other lengths. Validation checkpoints are diagnostic under the frozen procedure. Choosing the best observed one afterward would change the declared procedure; examining test results and then choosing a checkpoint would additionally use protected labels for selection. A new separately declared study could change settings, but must preserve this run's original evidence and label the new study clearly.

## 24. Storage and claims

S²,T²,andS*T all quadruple when both lengths double, so attention score arrays quadruple at fixedB,H. Feature projections and FF row count double; the whole runtime cannot be inferred solely from one storage term. Our greedy routine recomputes encoder memory and every prefix's projections on each generation step; caching could reuse them but is outside the implementation. A correct statement is:17 declared tests provide finite mechanism/adapter/structural evidence, and the synthetic experiment supplies held-out task results. Neither uses WMT nor measures BLEU, so neither reproduces the paper's translation scores.
