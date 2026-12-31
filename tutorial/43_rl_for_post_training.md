# Chapter 43: Reinforcement learning for post-training: from policy gradient to PPO and GRPO

> **Level:** 401, Part V (Going deeper). Assumes Chapters 16 (probability, entropy and KL), 18 (optimization), 19 (the lab GPT), 24 (post-training), and Part III (working on the Spark).
> **Goal:** Derive the gradient that turns a scored response into a language-model update; implement REINFORCE, actor-critic PPO and GRPO; and distinguish improving a reward from improving the task.
> **Code:** `code/rl/{policy_gradient.py,ppo_min.py,grpo_min.py,toy_env.py,test_rl.py}`. `code/rl/ch24_bridge.py` reuses Chapter 24's GPT and reward model; `trl_toy.py` exercises the installed TRL trainer. Logs and checkpoints: `runs/43/` · notebook: [notebooks/nb43_rl_for_post_training.ipynb](../notebooks/nb43_rl_for_post_training.ipynb)

---

Chapter 24 showed the pipeline. Here we derive how a scalar score reaches model parameters despite nondifferentiable sampling, then implement the estimator, its critic and its clipped and group-relative variants.

The categorical policy lets us enumerate exact reward and KL before returning to Chapter 24's actual transformer. We will identify which equalities become local approximations when the policy also determines sampled prefixes.

All executed outputs in this chapter are **[run on the Spark]**, including CPU calculations: the authoring process is on the Spark itself, not on a laptop reaching it by SSH. Commands start at `~/file.transformer` and use its shared `.venv`. This read-only CPU command identifies the surface and installed packages before training:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 .venv/bin/python -c 'import torch,sys,platform,importlib.metadata as m; print("host="+platform.node()+" arch="+platform.machine()); print("python="+sys.version.split()[0]+" torch="+torch.__version__+" cuda_runtime="+str(torch.version.cuda)); print("packages="+str({p:m.version(p) for p in ["numpy","matplotlib","pytest","transformers"]})); print("trl_installed="+str(m.packages_distributions().get("trl"))); print("surface=CLI shell subprocess")'
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```text
host=example-gpu-host arch=aarch64
python=3.12.3 torch=2.14.1+cu130 cuda_runtime=13.0
packages={'numpy': '2.5.2', 'matplotlib': '3.11.2', 'pytest': '9.1.1', 'transformers': '5.18.0'}
trl_installed=['trl']
surface=CLI shell subprocess
```

**[run on the Spark]** This is a CLI subprocess. An initial sandboxed `nvidia-smi` could not communicate with the driver because that shell could not see its device nodes. The read-only host check succeeded. That difference is an execution-surface boundary, not evidence that Torch or the NVIDIA driver needs reinstalling. The report records both checks.

The paper explainers linked below live in `paper/explainers/`; the PPO, DeepSeekMath, DeepSeek-R1 and InstructGPT PDFs are under `paper/04_post_training_and_reasoning/`, and the text also links their primary publications.

GPU commands take the shared advisory lock with `flock` outside `timeout`. The kernel holds the lock on the opened file; cooperating jobs wait. The timeout starts after acquisition. Programs ignoring the lock remain outside this protection; never interrupt another user's process.

### 🧠 Think: the question behind this chapter

What does staying close cost in reward and diversity? [Schulman and colleagues](../paper/explainers/schulman_ppo_1707.06347.md) asked how to reuse experiences without excessive policy movement. This experiment isolates a different restraint: divergence from a frozen reference, using the chapter's simpler REINFORCE loop. The tempting prior is that a better reward curve means an unqualified improvement. Here the complete categorical distribution is inspectable, so we can observe exactly what reward optimization sacrifices.

Prediction: ____ (write it in your log before continuing). For KL coefficients β = 0, 0.5 and 2, write the exact expected reward (maximum 6) you expect after 120 updates, and whether the spread across three seeds at one β will be smaller or larger than the gap between neighbouring β values.

## 43.1 The setting: tokens are actions, a response is a trajectory

> **Mental model — what / why / how**
>
> ```text
> prompt → prefix/state → policy probabilities → sampled token/action
>              ↑                                      │
>              └──────────── append token ─────────────┘
> terminal response → checker → scalar reward → optimizer
> ```
>
> **What clicks:** RL changes the probabilities of actions that the model itself sampled, using feedback on their consequences.
>
> **Misconception replaced:** The reward is a target token, or a gradient that backpropagates through the sampled text.
>
> **How to prove it:** Enumerate a small policy and a short trajectory. This CPU command allocates tensors and prints the probability calculation; it changes no model or system setting.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 1
> ```
> ```text
> tokens=[a,b,c] p= [0.5, 0.3, 0.2] reward= [2.0, 0.0, -1.0]
> J=0.800000 trajectory=aba probability=0.075000 logp=-2.590267
> gamma=1.0 terminal_reward=2.0 returns=[2.0, 2.0, 2.0]
> ```
>
> **[run on the Spark]**

An **MDP**, or Markov decision process, describes decisions in an environment. “Markov” means the state contains the history needed to predict the next state and reward. Our state includes the prompt and entire generated prefix; a truncated prefix need not satisfy that property.

| RL word | Meaning in this chapter | Concrete language-model interpretation |
|---|---|---|
| State $s_t$ | information available before a decision | prompt $x$ and response tokens $y_{<t}$ |
| Action $a_t$ | the decision sampled from the policy | next token $y_t$ |
| Policy $\pi_\theta(a_t\mid s_t)$ | distribution over actions, parameterized by weights $\theta$ | softmax of the model's next-token logits |
| Transition | how an action changes the state | append that token to the prefix |
| Trajectory $\tau$ | the ordered states and actions in one episode | one complete response, including its stopping decision |
| Reward $r_t$ | scalar feedback after an action | zero until the final response, then the checker score |
| Return $G_t$ | total reward remaining from that state | discounted sum of future rewards |

An **episode** runs from prompt to termination. An end token can terminate it. A maximum-length cutoff is instead a truncation unless the environment defines that cutoff as terminal; value bootstrapping must respect the distinction.

Define the discount $\gamma$ as the factor multiplying a reward for each intervening decision. With horizon $T$, indexed from the first generated token, the return is

$$G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k.$$

Here $k$ indexes future decisions, $r_k$ is immediate reward and $T$ is the last decision. We use $\gamma=1$ because correctness should not be discounted merely for arriving late: the printed terminal reward (the count of `a` in `aba`, the reward used from §43.3 on) is then every prefix's return. If brevity matters, specify a visible length cost instead.

Let $D$ be the distribution of prompts, $y$ a complete response and $R(x,y)$ its terminal reward. Our starting objective is

$$J(\theta)=\mathbb E_{x\sim D}\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].$$

$J$ averages the policy's own samples. The single-action probe multiplies each listed probability by its listed reward; their sum is $J=0.800000$. That expectation is distinct from a sample's reward.

Autoregressive factorization, from Chapter 16.2, supplies the trajectory likelihood:

$$\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t}),\qquad
\log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).$$

The `aba` probability multiplies action probabilities; its log-probability sums their logarithms. The toy ignores prefixes, whereas a GPT recomputes each conditional distribution. The factorization holds in either case.

Bash exports the thread and visibility variables; Python imports Torch, allocates CPU tensors, multiplies probabilities by rewards, then indexes and logs the trajectory probabilities. Stdout returns the results. No sampling gradient or parameter update occurs.

## 43.2 Policy gradients: differentiate a probability, not a sample

> **Mental model — what / why / how**
>
> ```text
> θ → logits → probabilities → discrete sample → checker → R
>          └── recompute selected log-probability ──┐     │
>                          differentiable loss ←───┴─────┘
> ```
>
> **What clicks:** A sampled token is held fixed while its log-probability is differentiated; averaging these updates recovers the derivative of expected reward.
>
> **Misconception replaced:** Autograd must differentiate the random choice or understand why the checker preferred it.
>
> **How to prove it:** Compare the score-function estimator with direct differentiation of an enumerated expectation, then change the baseline. This command builds an autograd graph on CPU and measures its gradient.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 2
> ```
> ```text
> baseline=0.000000 mean=[0.6000000000000001, -0.24000000000000002, -0.36000000000000015] variance_trace=0.408800
> baseline=0.800000 mean=[0.6000000000000001, -0.23999999999999994, -0.36000000000000015] variance_trace=0.511200
> baseline=0.296774 mean=[0.6000000000000001, -0.24000000000000005, -0.3600000000000001] variance_trace=0.354194
> exact_autograd_gradient= [0.6, -0.24000000000000005, -0.36000000000000015]
> sample_a_gradient= [0.9999999999999998, -0.6, -0.40000000000000013]
> group_G=4 self_including_mean_gradient_factor= 0.75
> ```
>
> **[run on the Spark]**

Fix a prompt and assume rewards and transitions do not depend directly on policy parameters, policy support permits the derivatives, and finite sums allow exchanging sum and derivative. Those assumptions describe our toy; a reward model's training remains separate from the actor update.

Expand the expectation, then apply ordinary calculus:

$$\begin{aligned}
J(\theta)&=\sum_y\pi_\theta(y)R(y),\\
\nabla_\theta J&=\sum_y R(y)\nabla_\theta\pi_\theta(y),\\
\nabla_\theta\pi_\theta(y)&=\pi_\theta(y)\nabla_\theta\log\pi_\theta(y),\\
\nabla_\theta J&=\mathbb E_{y\sim\pi_\theta}[R(y)\nabla_\theta\log\pi_\theta(y)],\\
&=\mathbb E\left[R(y)\sum_t\nabla_\theta\log\pi_\theta(y_t\mid s_t)\right].
\end{aligned}$$

$\nabla_\theta$ is the vector of parameter derivatives. The middle identity is the **log-derivative trick**, or **score-function identity**; this score is a log-probability gradient, distinct from reward. The final step uses autoregressive factorization. Restoring the prompt expectation gives our episodic policy-gradient result.

### REINFORCE by hand

**REINFORCE** estimates that expectation with sampled episodes. Write logits as $z$, probabilities as $p=\operatorname{softmax}(z)$ and reward of action $i$ as $R_i$. Chapter 8's softmax derivative gives

$$\frac{\partial\log p_i}{\partial z_j}=\mathbf 1[i=j]-p_j,
\qquad \frac{\partial J}{\partial z_j}=p_j(R_j-J).$$

$j$ indexes the updated logit; the indicator is one only for the sampled action. Averaging the probe's sample gradients yields its exact autograd gradient. `sample_a_gradient` multiplies “one-hot `a` minus probabilities” by `a`'s reward.

Because optimizers **minimize** a loss, we negate the ascent objective. This function is the runnable implementation in `policy_gradient.py`:

```python
def reinforce_loss(logp, returns, baseline=0.0):
    advantage = (returns - baseline).detach()  # (B,)
    return -(logp.sum(-1) * advantage).mean()   # scalar
```

`logp` holds selected-token log-probabilities for $B$ episodes and $T$ decisions. Summing reconstructs sequence likelihood; subtraction forms an advantage; `detach` freezes feedback. Multiplication scales each likelihood gradient, `mean` estimates expectation, and negation makes optimizer descent increase reward.

For intermediate rewards, use return $G_t$ beside each token. Past rewards are fixed conditional on that state and multiply an expected action score of zero, so removing them reduces noise. This is **reward-to-go**. Terminal-only undiscounted reward gives the same return to every token.

### Why an independent baseline is unbiased

A **baseline** $b(s)$ is a number that can depend on the state but not on the action currently sampled at that state. Conditional on $s$,

$$\begin{aligned}
\mathbb E_a[b(s)\nabla\log\pi(a\mid s)]
&=b(s)\sum_a\pi(a\mid s)\nabla\log\pi(a\mid s)\\
&=b(s)\nabla\sum_a\pi(a\mid s)=b(s)\nabla 1=0.
\end{aligned}$$

Subtraction leaves the expected gradient unchanged. **Advantage** means return minus baseline: positive reinforces, negative suppresses. Detach even a trainable baseline in the actor loss so the proof matches the graph.

Unbiased does not mean lower variance for every choice of baseline. **Variance** measures the spread of sample gradients around their expectation. The probe computes the sum of coordinate variances, called the variance trace, by enumerating every possible action. Subtracting the mean reward increased it. The printed optimal constant baseline reduces it instead. Minimizing that trace gives

$$b^*=\frac{\mathbb E[R\|g\|^2]}{\mathbb E[\|g\|^2]},\qquad g=\nabla\log\pi(a\mid s).$$

$\|g\|^2$ weights high-gradient actions more than an ordinary reward mean; the probe computes the quotient and its variance. Predicting expected return is a useful practical baseline, not the universally optimal one.

There is another boundary. If $G$ independent responses share a prompt and the baseline is their **self-including group mean**, each sample affects its own baseline. Without standard-deviation scaling, the expected estimator is multiplied by $(G-1)/G$, as printed for the probe's group size. A leave-one-out mean of the *other* responses restores independence. Dividing by the random group standard deviation changes the estimator further. GRPO is a practical relative surrogate; it is not the unbiased-baseline theorem with a free normalization attached. We return to this in §43.6.

## 43.3 Implement REINFORCE, and watch a policy collapse

> **Mental model — what / why / how**
>
> ```text
> frozen reference                 current logits
>       │                              │
>       └→ exact KL ← probabilities ←───┤
>                                     ├→ sample → target count
>                                     └→ selected logp → loss → Adam
> ```
>
> **What clicks:** Sampling collects experiences without a graph; a second probability calculation builds the graph that changes the policy.
>
> **Misconception replaced:** Keeping sampling inside the graph is necessary, or a higher reward guarantees a healthy distribution.
>
> **How to prove it:** Inspect sampled-action shapes, gradient flags and count rewards. This CPU probe does not train anything; it verifies which branch autograd can follow.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 3
> ```
> ```text
> actions_shape= (4, 6) old_requires_grad= False new_requires_grad= True
> initial_metrics= {'reward': 2.0, 'entropy': 1.0986123085021973, 'kl': 0.0, 'length': 6}
> sample_actions= [[2, 1, 1, 1, 1, 0], [2, 2, 0, 1, 0, 2], [1, 0, 1, 1, 1, 0], [2, 1, 0, 1, 2, 1]] count_reward= [1, 2, 2, 1]
> ```
>
> **[run on the Spark]**

The reward is now the terminal count of `a`. Each position has separate logits and ignores the prefix. This removes language competence and tokenization while preserving the learning problem; the fixed horizon is printed in the probe.

`sample` draws categorical IDs with `torch.multinomial` under `no_grad`, preserving detached old likelihoods. `logprobs(actions)` recomputes current likelihoods and **gathers** the vocabulary entry selected by each fixed action. This second branch is differentiable with respect to the policy.

The central loop contains the following lines, in this order:

```python
actions, _ = policy.sample(batch)                  # (B,T)
reward = (actions == 0).float().sum(-1)             # (B,)
logp = policy.logprobs(actions)                    # (B,T)
_, kl = distribution_stats(policy.logits, ref.logits)  # (T,) each
loss = reinforce_loss(logp, reward, baseline) + beta * kl.sum()
```

These lines collect, grade and rescore episodes, then add exact vocabulary KL to the negative reward surrogate. The loop clears gradients, backpropagates, clips the global gradient norm and steps Adam (Chapter 18.3/18.6). Gradient-norm clipping and PPO's probability-ratio clipping operate on different quantities.

Updating the baseline from previous batches preserves independence from the current sample. The current batch's mean may become the next batch's baseline without self-inclusion.

Run the GPU suite with the machine-wide lock:

```bash
flock ~/file.transformer/.gpu.lock timeout 600 /usr/bin/time -f 'gpu_job_wall_seconds=%e' env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 .venv/bin/python -u code/rl/toy_env.py --suite --device cuda
```
```text
host=example-gpu-host device=cuda torch=2.14.1+cu130
gpu=NVIDIA GB10
reinforce_beta0.0 {"entropy": 0.03386189788579941, "kl": 6.388502597808838, "length": 6, "reward": 5.971075057983398}
reinforce_beta0.1 {"entropy": 0.05228498578071594, "kl": 6.277963638305664, "length": 6, "reward": 5.951830863952637}
reinforce_beta0.2 {"entropy": 0.10531582683324814, "kl": 5.959779262542725, "length": 6, "reward": 5.888470649719238}
reinforce_beta0.5 {"entropy": 0.6180536150932312, "kl": 2.883352518081665, "length": 6, "reward": 4.85309362411499}
reinforce_beta2.0 {"entropy": 1.0610607862472534, "kl": 0.22530952095985413, "length": 6, "reward": 2.7901668548583984}
ppo {"entropy": 0.08167588710784912, "kl": 6.101618766784668, "length": 6, "reward": 5.915860176086426}
grpo {"entropy": 0.005739097949117422, "kl": 6.557239532470703, "length": 6, "reward": 5.996070384979248}
updates_per_run=120 PPO_GRPO_epochs=4 elapsed_seconds=4.386
gpu_job_wall_seconds=5.36
```

**[run on the Spark]** This is the complete suite output. The final records are exact expectations under each learned categorical policy, not reward averages over a lucky evaluation sample. `entropy` is nats **per token**; `kl` is nats **per response**; `length` is fixed by the environment. The PPO and GRPO records will be explained below. The JSON files preserve every update, including the initial distribution.

Bash expands the path; `flock` obtains the advisory lock; `timeout` launches Python. CUDA allocation initializes the runtime and driver context. Torch's dispatcher selects kernels for softmax, sampling, gather, reductions and backward, queued on a CUDA stream. Adam updates logits and moment buffers in unified memory. Scalar readbacks and final synchronization make printed timing include completed work.

This FP32 categorical workload uses neither autocast nor transformer attention and measures no throughput benefit. Chapters 31 and 40 explain kernels and numerical formats; those tools cannot repair a wrong reward or loss sign.

Without KL, reward approaches the maximum while entropy approaches zero: **entropy collapse** means lost uncertainty or diversity. It is optimal for this all-`a` task, but would be failure if an assistant repeated text because a proxy rewarded repetition.

This output is the first evidence on the 🧠 question: what does staying close cost in reward and diversity? Read the five REINFORCE rows as a dose-response measurement. As β rises from 0 to 2, exact expected reward falls from 5.971 to 2.790 while entropy rises from 0.034 to 1.061 nats per token, and the change is monotone across all five coefficients. That rules out "a KL penalty only slows learning but reaches the same policy" at this budget. It does not yet rule out luck, because each row is one seed; the 🔬 block repeats three coefficients at three seeds to measure that spread.

KL makes the tradeoff explicit. If $p_t(v)$ and $q_t(v)$ are current and reference probabilities of vocabulary item $v$ at position $t$, then

$$H_t=-\sum_v p_t(v)\log p_t(v),\qquad
K_t=\sum_v p_t(v)\log\frac{p_t(v)}{q_t(v)}.$$

$H_t$ is entropy; $K_t$ is the KL divergence $\mathrm{KL}(p_t\|q_t)$ of the current policy from the reference (often called the *reverse* KL, because the distribution being optimized sits first). The probe prints uniform initial entropy and zero KL. Because this policy ignores prefixes, sequence KL is exactly their sum and its gradient is complete for this policy class.

For a GPT, prefixes are also sampled from the policy. Exact vocabulary KL **at a fixed prefix** does not make the full sequence-KL gradient exact: changing the policy changes which prefixes occur. Differentiating only the local KL values omits that state-distribution effect. Chapter 24's `completion_logprobs` accurately computes categorical KL at each observed prefix, but its loop uses a local surrogate. A full sequence score-function treatment incorporates the sampled KL costs into returns, or explicitly handles their expectation. This qualification matters more than choosing a fancier optimizer.

The figures are rendered from the saved GPU records by the CPU command in §43.8. They expose the changing distribution, not merely a falling loss.

![Exact toy reward, token entropy and response KL over fresh rollout batches](figures/ch43_training.png)

## 43.4 Values, actor-critic and generalized advantage estimation

> **Mental model — what / why / how**
>
> ```text
> prefix ─→ actor ─→ token ─→ next prefix
>    └────→ critic V(s)      └→ critic V(next s)
> reward + next prediction − current prediction → TD error
> weighted future TD errors → advantage → actor update
> ```
>
> **What clicks:** The critic predicts what normally happens from this prefix, so the actor can learn from surprises rather than raw scores.
>
> **Misconception replaced:** The value model is the reward model, or it knows whether the final answer is correct before that answer exists.
>
> **How to prove it:** Hold rewards and value predictions fixed, vary the GAE mixing parameter, and measure the resulting estimator. This CPU experiment performs no training.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 4
> ```
> ```text
> uniform_count prefix_count=1 remaining=2 V=1.666667 Q_a=2.333333 Q_b=1.333333 A_a=0.666667 A_b=-0.333333
> rewards= [[0.0, 0.0, 1.0]] values= [[0.4000000059604645, 0.5, 0.6000000238418579, 0.0]] deltas= [[0.09999999403953552, 0.10000002384185791, 0.3999999761581421]]
> lambda=0.00 advantages=[[0.09999999403953552, 0.10000002384185791, 0.3999999761581421]] targets=[[0.5, 0.6000000238418579, 1.0]]
> lambda=0.50 advantages=[[0.25, 0.30000001192092896, 0.3999999761581421]] targets=[[0.6499999761581421, 0.800000011920929, 1.0]]
> lambda=0.95 advantages=[[0.5559999942779541, 0.47999998927116394, 0.3999999761581421]] targets=[[0.9559999704360962, 0.9800000190734863, 1.0]]
> lambda=1.00 advantages=[[0.6000000238418579, 0.5, 0.3999999761581421]] targets=[[1.0, 1.0, 1.0]]
> noise lambda=0.00 bootstrap_bias=0.200000 variance=0.999915
> noise lambda=0.50 bootstrap_bias=0.150000 variance=1.313421
> noise lambda=0.95 bootstrap_bias=0.019500 variance=2.724964
> noise lambda=1.00 bootstrap_bias=0.000000 variance=3.009529
> ```
>
> **[run on the Spark]**

A **state value** $V^\pi(s)$ predicts return from state $s$ under future policy $\pi$. A **state-action value** $Q^\pi(s,a)$ fixes the first action before following $\pi$. Their difference is true advantage:

$$A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$$

For the printed uniform-count prefix, the existing count plus expected remaining letters gives $V$. Fixing the next letter to `a` adds a certain hit; fixing it to `b` adds none. Subtract the printed $V$ from each printed $Q$ to check the two advantages. The superscript identifies the future policy. A terminal reward model scores a complete answer; a value model predicts future return from a prefix. Similar architectures can serve different roles.

An **actor-critic** learns both the policy and a value predictor $V_\psi$, where $\psi$ are critic parameters. A sampled **Monte Carlo** return $G_t$ supplies the squared-error target $(V_\psi(s_t)-G_t)^2$. Monte Carlo means estimating expectations from samples rather than enumeration.

The $\lambda=1$ probe row subtracts predicted value from observed return. This is excess performance, not proof that the first token alone caused success; credit emerges statistically across episodes.

### From one-step predictions to GAE

With $r_t$ the immediate reward, $s_{t+1}$ the next state and $\gamma$ the discount, define the **temporal-difference residual**

$$\delta_t=r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t).$$

It compares a prediction with “what arrived now plus what I now predict remains.” Replacing unknown future rewards by a predicted value is **bootstrapping**. The probe prints the residuals for its reward and value vectors. At the true terminal state $V_\psi(s_{T+1})=0$: there is no remaining episode reward.

An $n$-step advantage uses actual rewards for $n$ decisions before bootstrapping:

$$\widehat A_t^{(n)}=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.$$

Here $l$ is the distance into the future. Expanding the residuals cancels intermediate value terms, leaving accumulated rewards plus the bootstrap value at the end, minus the initial value. Small $n$ relies heavily on the critic; using the complete episode relies on sampled future rewards.

**Generalized advantage estimation**, GAE, combines these estimates with a mixing parameter $\lambda$. For an infinite continuation its geometric mixture is $(1-\lambda)\sum_{n\ge1}\lambda^{n-1}\widehat A_t^{(n)}$. Interchanging the sums shows that the coefficient on residual $\delta_{t+l}$ is $\gamma^l(1-\lambda)\sum_{n\ge l+1}\lambda^{n-1}=(\gamma\lambda)^l$. A finite episode assigns the remaining geometric tail to the final complete estimate. Thus

$$\widehat A_t^{\mathrm{GAE}}=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}
=\delta_t+\gamma\lambda\widehat A_{t+1}^{\mathrm{GAE}}.$$

The backwards recursion is `ppo_min.gae`. Its actor advantages are detached; its critic target is $\widehat A_t+V_\psi(s_t)$ using the old rollout prediction.

With $\gamma=1$, check the middle setting by weighting successive printed residuals by $1,\lambda,\lambda^2$. At $\lambda=0$ only the first residual remains; at $\lambda=1$ telescoping yields $G_t-V_\psi(s_t)$ for a complete episode.

The probe also constructs independent zero-mean reward noise and a deliberately erroneous critic. The table reports its **return-target bootstrap bias** after removing the initial baseline offset, and the variance of the first advantage. A state-only baseline does not bias the actor gradient. This table measures return-target error, not actor-gradient bias; that also depends on action-dependent critic errors.

| $\lambda$ | Return-target bootstrap bias | Measured variance |
|---:|---:|---:|
| 0.00 | 0.200000 | 0.999915 |
| 0.50 | 0.150000 | 1.313421 |
| 0.95 | 0.019500 | 2.724964 |
| 1.00 | 0.000000 | 3.009529 |

**[run on the Spark]** This is a controlled estimator experiment, not a measured ordering of real PPO configurations. Longer return horizons accumulated more noise here and reduced dependence on the incorrect future predictions. If the critic were exact, the bias would differ; if rewards were correlated, the variance would differ. The GAE paper formalizes the estimator and its assumptions: **[from docs]** [Schulman et al., §3](https://arxiv.org/abs/1506.02438).

Terminal-only rewards make prefix-value learning difficult and costly. Completed response groups offer an alternative without another trained model, motivating GRPO. They cannot reproduce a critic's prefix-specific information. At a mere truncation, bootstrap remaining value instead of silently declaring it zero.

## 43.5 PPO: reuse samples while limiting the incentive to change them

> **Mental model — what / why / how**
>
> ```text
> old policy → rollout batch → frozen old logp + rewards + values
>                                    │
> current policy → new logp → ratio ──┤→ clipped actor loss
> reference policy → KL              └→ critic targets → value loss
>              repeat updates on this batch; then collect a new batch
> ```
>
> **What clicks:** PPO reuses an expensive batch while reducing the benefit of making already-helpful probability changes too large.
>
> **Misconception replaced:** Clipping clamps the policy itself or guarantees that its KL cannot grow.
>
> **How to prove it:** Evaluate the surrogate for positive and negative advantages on the same probability ratios, then calculate model-state memory. This CPU command prints arithmetic; it loads no large model.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 5
> ```
> ```text
> importance old_probability=0.200000 new_probability=0.300000 ratio=1.500000
> ratio=0.6 A=+2 clipped=1.200 A=-2 clipped=-1.600
> ratio=0.8 A=+2 clipped=1.600 A=-2 clipped=-1.600
> ratio=1.0 A=+2 clipped=2.000 A=-2 clipped=-2.000
> ratio=1.2 A=+2 clipped=2.400 A=-2 clipped=-2.400
> ratio=1.5 A=+2 clipped=2.400 A=-2 clipped=-3.000
> 7B arithmetic: BF16_weights_GB=14.0 BF16_grad_GB=14.0 FP32_master_GB=28.0 Adam_two_FP32_GB=56.0
> four_BF16_models_GB=56.0 two_trainable_16byte_plus_two_frozen_2byte_GB=252.0 GRPO_one_trainable_plus_two_frozen_GB=140.0 RLVR_one_trainable_plus_ref_GB=126.0
> ```
>
> **[run on the Spark]**

After a policy update, stored responses came from $\pi_{\mathrm{old}}$, not $\pi_\theta$. Repeated plain REINFORCE stops being **on-policy**; **off-policy** data came from a different distribution. Reuse requires an explicit surrogate or correction.

For the sampled action at a stored state, define the **importance ratio**

$$\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}
=\exp\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{old}}(a_t\mid s_t)\right).$$

The probe divides its printed new probability by the printed old probability to obtain the ratio. Freeze that denominator from rollout collection. The ratio initially equals one. Reweighting old action probabilities by new/old probabilities corrects an expectation at a fixed stored state when supports match. Tokenwise ratios do not correct the whole prefix distribution; exact trajectory ratios multiply across decisions and can have severe variance.

A **trust region** bounds movement while a local approximation remains useful. TRPO constrains KL; **proximal policy optimization**, PPO, offers simpler surrogates. With advantage $\widehat A_t$ and width $\epsilon$, its clipped objective is

$$L^{\mathrm{CLIP}}(\theta)=\mathbb E_{\mathrm{old}}\left[
\min\left(\rho_t\widehat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\widehat A_t\right)\right].$$

`clip` clamps the ratio; `min` chooses the pessimistic value. Maximize this objective or negate it for minimization. Positive advantage flattens beyond the upper threshold; negative advantage flattens below the lower one. Harmful movement remains penalized, as the high-ratio negative-advantage probe row shows.

![PPO surrogate for positive and negative advantage, including the unclipped comparison](figures/ch43_ppo_clip.png)

**[from docs]** This is the objective in [Schulman et al., PPO §3, Eq. 7](https://arxiv.org/abs/1707.06347), evaluated by our script. It clips the *incentive*, not every probability update. Shared parameters affect other tokens and states; other loss terms and optimizer momentum still move parameters. A PPO run can therefore have growing KL even with a modest clipping width. Measure old-policy KL after the updates and stop or reduce epochs if it exceeds your update budget.

### The minimal actor-critic implementation

`ppo_min.py` includes GAE, clipping and the complete trainer in 56 lines. Its **tabular critic** stores a value parameter indexed by time and accumulated `a` count. That prefix count matters because terminal reward includes earlier letters.

Each fresh batch records actions, rewards, old log-probabilities and values. GAE uses terminal value zero. Across reuse **epochs**—optimizer passes on the same experiences—old probabilities, advantages and targets remain fixed. New generations begin the next batch.

The following runnable loss fragment appears inside its epoch loop:

```python
new = policy.logprobs(actions)                       # (B,T)
_, kl = distribution_stats(policy.logits, reference.logits)  # (T,) each
actor_loss = -clipped_surrogate(new, old, advantage).mean() + beta * kl.mean()
value_loss = (critic[times, count] - target).square().mean()  # scalar
loss = actor_loss + 0.5 * value_loss
```

Re-score fixed actions, compute reference KL, form the actor loss and fit detached critic targets. The value coefficient is configured, not a mathematical identity. Actor logits and critic entries share an optimizer; actor gradients do not pass through the advantage.

The GPU suite ran this PPO trainer. Compare its record with matched-coefficient REINFORCE, but disclose extra reuse and critic training; GRPO additionally normalizes advantages. Unequal optimizer counts and reward scales prevent a general algorithm ranking.

### Two different notions of “stay close”

Old policy refreshes every rollout; reference anchors the stage. PPO restrains local movement relative to old probabilities, whereas reference KL prices cumulative departure. Repeated small moves can accumulate large reference KL.

InstructGPT-style PPO commonly puts sampled reference log-ratio costs into token rewards before GAE. Our minimal PPO instead adds an exact categorical KL term directly to the loss. For this prefix-independent toy policy, the per-token reward and KL means have compatible fixed-horizon scaling; for a GPT, moving KL into returns also handles credit for reaching future expensive prefixes. Never add the same penalty both ways without accounting for the double cost. **[from docs]** See [InstructGPT §3.5 and Appendix C](https://arxiv.org/abs/2203.02155) for its separate reward and value roles.

### Four models, and why “the weights fit” is insufficient

Common RLHF has a trained policy and value model, plus frozen reference and reward models. These are roles, not mandatory separate bodies: value heads or adapters may share weights, and a verifier can replace the reward model.

The probe uses decimal GB and a hypothetical 7B-parameter model: BF16 weights and gradients, an FP32 master copy and two FP32 Adam moments per trained parameter. Frozen bodies retain only BF16 weights. Summing those bytes gives:

| Hypothetical arrangement | State memory printed by probe, decimal GB |
|---|---:|
| Four BF16 weight copies only | 56.0 |
| Two trained bodies plus two frozen bodies | 252.0 |
| GRPO: one trained body, reference, reward model | 140.0 |
| RLVR: one trained body and reference | 126.0 |

**[run on the Spark]** This arithmetic assumes a particular training-state representation. It excludes activations, caches, logits, temporary buffers and the OS; it proves no large-model allocation. Adapters, quantization and sharding change the budget. Unified memory does not erase it.

## 43.6 GRPO: compare responses to the same prompt

> **Mental model — what / why / how**
>
> ```text
> one prompt → old policy → group of completed responses
>                            │   │   │
> checker / reward model → rewards → group mean and spread
> old logp + current logp + relative advantages + ref KL → loss
>                         no prefix-value model
> ```
>
> **What clicks:** Other completed attempts provide the comparison that a critic would otherwise predict.
>
> **Misconception replaced:** Removing the critic removes the need for a baseline, or every group-normalized update is an unbiased gradient of raw reward.
>
> **How to prove it:** Normalize a mixed group and a tied group, then compare an on-policy KL estimator with an old-distribution expectation. This CPU command enumerates probabilities and advantages.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 6
> ```
> ```text
> rewards= [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]] advantages= [[0.8660238981246948, 0.8660238981246948, -0.8660238981246948, -0.8660238981246948], [0.0, 0.0, 0.0, 0.0]]
> sample_std= [0.5773502588272095, 0.0]
> exact_KL=0.085123 on_policy_k3_expectation=0.085123 old_reference_sample_k3_expectation=0.115110
> ```
>
> **[run on the Spark]**

**Group relative policy optimization**, GRPO, samples multiple responses to each prompt and scores them together. If $R_i$ is the reward of response $i$ in a group of size $G$, define

$$\bar R=\frac1G\sum_i R_i,\qquad
s_R=\sqrt{\frac1{G-1}\sum_i(R_i-\bar R)^2},\qquad
\widehat A_i=\frac{R_i-\bar R}{s_R+\varepsilon_{\mathrm{num}}}.$$

$\bar R$ is the group reward mean, $s_R$ the sample standard deviation and $\varepsilon_{\mathrm{num}}$ a small numerical guard. This epsilon is distinct from PPO's clipping width. We match Chapter 24's `torch.std` convention, which uses the sample correction rather than a population denominator. The probe prints that standard deviation and the resulting advantages, including the guard's small effect. A population convention would change their scale, so name the convention when comparing implementations.

The mixed group's deviations divided by its printed spread give opposite advantages. A tied group's numerators vanish, giving zero signal. Reject a single-response group because sample standard deviation is undefined.

Same-prompt comparisons control difficulty, but self-inclusion and a random standard deviation change gradient scale and group weighting. Sparse-success groups can produce large normalized contrasts. Treat this as a practical relative surrogate, not the independent-baseline proof.

For outcome rewards, every real token of response $i$ receives that response's advantage $\widehat A_i$. Define its completion mask $m_{i,t}$ as one for emitted response tokens, including termination, and zero for prompt and padding. Its real length is $L_i=\sum_t m_{i,t}$. Our clipped surrogate is

$$\mathcal L_{\mathrm{GRPO}}=
\frac1N\sum_i\frac1{L_i}\sum_t m_{i,t}
\left[-\min(\rho_{i,t}\widehat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\widehat A_i)
+\beta K_{i,t}\right].$$

$N$ counts responses; $\rho$ is current/old probability, $\beta$ prices local KL, and $K$ is that penalty. Response means weight answers equally; global token means or constant denominators differ when lengths vary.

`grpo_loss` implements that masked expression. `train_grpo` freezes old likelihoods and group advantages, reuses the batch, then resamples. Equal toy lengths remove one confound, but normalized rewards still change effective KL pressure.

### KL estimators require the right sampling distribution

Our toy implementation enumerates the full vocabulary. Large implementations often use the nonnegative sampled estimator

$$k_3(a)=u(a)-\log u(a)-1,\qquad u(a)=\frac{\pi_{\mathrm{ref}}(a\mid s)}{\pi_\theta(a\mid s)}.$$

$u$ is reference/current probability, the inverse orientation of the PPO ratio when the old policy equals the reference. The scalar inequality $u-\log u-1\ge0$ makes this estimator nonnegative. Under actions sampled from the **current** policy, $\mathbb E_\theta[u]=\sum_a\pi_{\mathrm{ref}}(a)=1$, so $\mathbb E_\theta[k_3]=\mathrm{KL}(\pi_\theta\|\pi_{\mathrm{ref}})$ at that state. The probe verifies the equality and shows that taking the expectation under the old reference gives a different number.

Reusing samples changes the estimator's sampling condition. An unbiased KL value estimate also need not yield its full gradient when actions are held fixed. Our GPT bridge reports vocabulary-exact KL on fresh prefixes but trains with a fixed-prefix surrogate.

**[from docs]** The original GRPO description and sampled penalty appear in [DeepSeekMath §4.1, Eqs. 3–4](https://arxiv.org/abs/2402.03300). Its critic-free design motivates this lab, but our full-vocabulary penalty and explicit sample-standard-deviation convention are implementation choices we have exposed.

### Return to Chapter 24's actual sorting task

**RL with verifiable rewards**, RLVR, describes the reward source, not a particular optimizer. Chapter 24's verifier requires the output text to equal the sorted input digits exactly. GRPO supplies the optimizer and group comparison. `code/rl/ch24_bridge.py` imports the unchanged `GPT`, chat tokenizer, sorting checker and reward-model class from `16_post_training.py`. It does not replace sorting by selecting from a menu of prewritten answers.

Preparation runs sequential short CPU stages, saving its checkpoints only under `work/chapters/ch43/` (the author's logs are in `runs/43/`). The bridge reuses original pre-training/SFT functions and the lazy rater's preference criterion:

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=$PWD/work/chapters/ch43/mpl timeout 180 .venv/bin/python -u code/rl/ch24_bridge.py --prepare base
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=$PWD/work/chapters/ch43/mpl timeout 180 .venv/bin/python -u code/rl/ch24_bridge.py --prepare sft
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=$PWD/work/chapters/ch43/mpl timeout 180 .venv/bin/python -u code/rl/ch24_bridge.py --prepare rm
```
```text
   pretrain step    1  loss 3.588  (0s)
   pretrain step  100  loss 0.701  (6s)
   pretrain step  200  loss 0.616  (12s)
   pretrain step  300  loss 0.589  (18s)
   pretrain step  400  loss 0.572  (24s)
   pretrain step  500  loss 0.552  (30s)
saved_base parameters=742528 corpus_characters=400001
CPU_stage_seconds=30.160
```

**[run on the Spark]**

```text
saved_sft greedy_accuracy=0.300000
CPU_stage_seconds=6.655
```

**[run on the Spark]**

```text
saved_rm train_pairs=1836 test_pairs=488 loss=0.094577 test_pair_accuracy=0.926230
CPU_stage_seconds=19.847
```

**[run on the Spark]**

Next, use our new masked GRPO loss with the original checker:

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=$PWD/work/chapters/ch43/mpl timeout 180 .venv/bin/python -u code/rl/ch24_bridge.py --train checker
```
```text
initial {"accuracy": 0.08123456789005333, "entropy": 0.5227559208869934, "kl": 0.0, "length": 9.320833206176758, "reward": 1.893020510673523}
checker {"accuracy": 0.046875, "kl": 0.182079017162323, "length": 8.859375, "reward": 0.046875, "step": 50}
checker {"accuracy": 0.046875, "kl": 0.1858920156955719, "length": 9.640625, "reward": 0.046875, "step": 100}
checker {"accuracy": 0.125, "kl": 0.3456301689147949, "length": 8.9375, "reward": 0.125, "step": 150}
checker {"accuracy": 0.078125, "kl": 0.30385318398475647, "length": 10.84375, "reward": 0.078125, "step": 200}
final {"accuracy": 0.15208333333333332, "entropy": 0.46047356724739075, "kl": 0.3157576620578766, "length": 9.110416412353516, "reward": 2.2687301635742188}
CPU_stage_seconds=36.720
```

**[run on the Spark]** `accuracy` measures exact-match success of sampled answers; `reward` in the initial/final evaluation is the frozen **learned reward model's score**, so we can compare the two criteria. During the checker training rows, `reward` is instead the binary verifier score. `kl` is vocabulary-exact divergence summed over fresh response prefixes; `length` counts completion tokens including termination; `entropy` averages over real response tokens. The held-out prompt set and evaluation sampling seed are fixed in the script. These are fresh measurements. Our SFT checkpoint is weaker than Chapter 24's archived run; it still supplies successes that checker RL can reinforce. We do not claim to reproduce its historical accuracy.

Python loads and freezes the appropriate checkpoints, generates groups under `no_grad`, applies exact string checking, pads sequences and aligns completion masks. Rescoring builds current token likelihoods; detached old likelihoods and advantages form the masked loss. Backward changes only the policy; the next batch tests it. Sampling, sorting and string comparison remain nondifferentiable.

### What the DeepSeek-R1 recipe contributes

**[from docs]** [DeepSeek-R1 v1 §2.2](https://arxiv.org/html/2501.12948v1) describes R1-Zero using GRPO directly from its base model, with correctness and formatting rewards. Its full R1 recipe adds cold-start supervised data, reasoning RL, rejection sampling with supervised training, and a later mixed-task RL stage (§2.3). Correctness can be checked programmatically for suitable math and code tasks; open-ended helpfulness still requires other feedback.

This tests final-text verification, not long reasoning or hidden thought quality. All-failure groups provide no relative signal. Initialization, curriculum or more samples may expose successes; inspect success and tie rates before blaming the optimizer.

## 43.7 DPO and “RL without RL” baselines

> **Mental model — what / why / how**
>
> ```text
> reward + frozen reference → analytic optimal distribution → preferences
>                                                      ↓
> fixed winner/loser pairs → DPO likelihood-ratio loss → policy update
>
> alternative: policy → n samples → scorer → winner → return or SFT
> ```
>
> **What clicks:** Preference fitting can avoid online reward sampling; sample selection can improve an answer without changing the policy at all.
>
> **Misconception replaced:** DPO is obtained by merely setting PPO's clip width to zero, or best-of-n is a trained model improvement.
>
> **How to prove it:** Compute a closed-form distribution and a preference margin, then evaluate repeated-sampling success arithmetic. This CPU command enumerates responses and does no optimization.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 7
> ```
> ```text
> Z=14.188786 optimum=[0.20830692949198945, 0.021143457977210622, 0.7695957939061507, 0.0009538186246490727] J=1.326226 beta_logZ=1.326226
> DPO margin=0.150000 loss=0.620957
> p_success=0.25 n=1 oracle_best_of_n_success=0.250000
> p_success=0.25 n=4 oracle_best_of_n_success=0.683594
> p_success=0.25 n=16 oracle_best_of_n_success=0.989977
> ```
>
> **[run on the Spark]**

Chapter 24.7 derived **direct preference optimization**, DPO. Here is the bridge in ten mathematical steps, with a qualification: “closed-form” concerns an unrestricted optimal response distribution, not a limiting trajectory of PPO's parameter updates.

1. For a fixed prompt, maximize $J(\pi)=\sum_y\pi(y)R(y)-\beta\sum_y\pi(y)\log[\pi(y)/q(y)]$.
2. $q$ is the frozen reference, $\beta>0$ is the reward/KL exchange rate, and $\sum_y\pi(y)=1$.
3. A Lagrange multiplier $c$ for normalization gives $R(y)-\beta(\log[\pi(y)/q(y)]+1)-c=0$.
4. Rearranging gives $\pi^*(y)=q(y)e^{R(y)/\beta}/Z$, where $Z=\sum_y q(y)e^{R(y)/\beta}$.
5. Expanding logs gives $J(\pi)=\beta\log Z-\beta\mathrm{KL}(\pi\|\pi^*)$, proving maximality.
6. Inverting the optimum gives $R(y)=\beta\log[\pi^*(y)/q(y)]+\beta\log Z$.
7. Bradley–Terry preference probability is $P(y_w\succ y_l)=\sigma(R(y_w)-R(y_l))$.
8. The prompt-only $\beta\log Z$ cancels between winner $y_w$ and loser $y_l$.
9. Substitute parameterized $\pi_\theta$ for the unknown optimum; define margin $m=\beta(\log[\pi_\theta(y_w)/q(y_w)]-\log[\pi_\theta(y_l)/q(y_l)])$.
10. Fit preferences by minimizing $\mathcal L_{\mathrm{DPO}}=-\mathbb E[\log\sigma(m)]$.

Here $\sigma$ is the sigmoid; $w$ and $l$ identify preferred and rejected responses. The probe reproduces Chapter 24's numerical optimum with listed reference probabilities and rewards. Its $J$ equals $\beta\log Z$, and its sample preference margin yields the printed loss. The winner and loser log-probabilities in the script are sums over complete responses. Replacing those sums by token averages changes the derivation's sequence-level objective.

The optimum assumes unrestricted response probabilities; a finite network and dataset need not reach it. DPO inherits preference blind spots and can lower both response likelihoods while increasing their margin: Chapter 24's **likelihood displacement** (the name is from [Razin et al., 2024](https://arxiv.org/abs/2410.08847)). Lower preference loss alone does not establish correctness. **[from docs]** [Rafailov et al., §4](https://arxiv.org/abs/2305.18290).

Use DPO for suitable fixed preference data; use online RL when fresh attempts can be graded reliably. Pipelines can use both.

### Rejection sampling, RAFT and best-of-n

**Rejection sampling** draws candidate responses and discards ones that fail a threshold or verifier. **Best-of-$n$** draws $n$ candidates and returns the highest-scoring one. Neither changes weights unless a separate training step follows. **Reward ranked fine-tuning**, RAFT, selects high-reward generations and trains with ordinary supervised likelihood on the selected text. That moves the policy through curated examples rather than an advantage-weighted policy-gradient estimator. **[from docs]** The selection-and-fine-tuning recipe is described in [RAFT §3](https://arxiv.org/abs/2304.06767).

Run the unchanged initial letter policy and choose the best count among repeated attempts:

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --best-of-n
```
```text
best_of_n=1 prompts=4096 samples=4096 mean_count=2.010742
best_of_n=4 prompts=4096 samples=16384 mean_count=3.188232
best_of_n=16 prompts=4096 samples=65536 mean_count=4.083740
```

**[run on the Spark]** This CPU command samples, groups count rewards, takes each group's maximum and averages. It constructs no optimizer. Fine-tuning on those winners would be a separate experiment.

For independent attempts with success probability $p$, an oracle verifier succeeds at best-of-$n$ with probability

$$P(\text{at least one success})=1-(1-p)^n.$$

$p$ is single-attempt success; $(1-p)^n$ is all-attempt failure. The probe's hypothetical binary calculation is distinct from measured graded letter counts. A noisy selector may overlook a correct candidate, so it need not attain oracle success.

More candidates also expose a flawed scorer's blind spots. Compare true performance and sampling cost, not just selected reward. Ask whether training beats trying the reference again at the same generation budget.

## 43.8 Practicalities: reward hacking, lengths, KL and production trainers

> **Mental model — what / why / how**
>
> ```text
> true task ──→ independent evaluation
>     │
> imperfect reward ─→ optimizer ─→ changed response distribution
> reference + KL coefficient ────────┘
> inspect reward, truth, KL, entropy and length together
> ```
>
> **What clicks:** Optimization reliably follows the reward supplied; regularization controls its pressure but cannot insert a missing criterion.
>
> **Misconception replaced:** A KL coefficient fixes a flawed reward, or equal reward coefficients imply equal pressure after normalization.
>
> **How to prove it:** Calculate exact regularized optima for the letter task and contrast sequence-summed with token-averaged likelihoods. This CPU command changes no weights.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 8
> ```
> ```text
> count_exact_optimum beta=0.0 reward=6.000000 entropy=-0.000000 seq_KL=6.591674
> count_exact_optimum beta=0.1 reward=5.999455 entropy=0.000999 seq_KL=6.585681
> count_exact_optimum beta=0.5 reward=4.721916 entropy=0.665573 seq_KL=2.598238
> count_exact_optimum beta=2.0 reward=2.711177 entropy=1.068445 seq_KL=0.181001
> length_demo short_logp=-2.0 short_tokens=2 long_logp=-4.0 long_tokens=8
> sum short=-2.000 long=-4.000 mean short=-1.000 long=-0.500
> ```
>
> **[run on the Spark]**

### Reproduce the Chapter 24 failure with the new loop

The original rater checks sorted-looking digits without comparing them with the prompt. The learned reward approximates that rater, preserving two gaps: intent versus rater, and rater versus learned proxy. An independent exact checker observes the new policy.

The proxy run uses a sequence-summed, one-update group-relative surrogate, matching the original loop's reward-pressure scale. At collection the current/old ratio is one, so its derivative matches sequence-summed REINFORCE with the same detached advantages. The checker run in §43.6 instead uses the explicit masked, response-mean GRPO loss. The proxy run also uses KL coefficient 0, as in Chapter 24's over-optimization run, whereas the checker run uses 0.2 (`ch24_bridge.py`, `beta = 0.2 if mode == "checker" else 0.0`). These distinctions are disclosed because normalization and KL pricing change update pressure; the two runs isolate the danger of a proxy, not a controlled optimizer ranking.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=$PWD/work/chapters/ch43/mpl timeout 180 .venv/bin/python -u code/rl/ch24_bridge.py --train proxy
```
```text
initial {"accuracy": 0.08123456789005333, "entropy": 0.5227559208869934, "kl": 0.0, "length": 9.320833206176758, "reward": 1.893020510673523}
proxy {"accuracy": 0.0, "kl": 10.907565116882324, "length": 8.078125, "reward": 2.843919277191162, "step": 50}
proxy {"accuracy": 0.0, "kl": 11.787054061889648, "length": 7.40625, "reward": 3.675327777862549, "step": 100}
proxy {"accuracy": 0.0, "kl": 10.741762161254883, "length": 7.390625, "reward": 3.436652898788452, "step": 150}
proxy {"accuracy": 0.0, "kl": 13.608238220214844, "length": 7.9375, "reward": 3.8177103996276855, "step": 200}
final {"accuracy": 0.00625, "entropy": 0.30641934275627136, "kl": 15.493988037109375, "length": 7.487500190734863, "reward": 3.44456148147583}
CPU_stage_seconds=34.415
```

**[run on the Spark]** Read the learned reward and true exact-match accuracy together. The original Chapter 24 measurements are historical evidence; these rows are the fresh reproduction. The sampling seed is fixed for initial and final evaluation. The policy, reference and learned reward checkpoint are the same starting objects as in the checker run, but the optimizer receives the learned proxy score here.

The decisive change is that a frozen reward transformer scores generated sequences instead of an exact checker. Its detached scores enter group normalization. Backward still changes only the policy; discovering rewarded wrong answers does not repair the frozen grader.

The research question this run answers is whether a learned reward can stand in for the exact checker. The measurement is the pair of columns read together: the proxy reward climbs from 1.893 at initialization to between 3.44 and 3.82 from step 100 onward, while exact-match accuracy falls from 0.083 to 0.0 at every logged step and 0.00625 at the end. That rules out using a rising proxy-reward curve as evidence of task success for this setup. It does not show that every learned reward fails this way: this one copies a rater that never compares the answer with the prompt, so it cannot reward the intended behavior even in principle.

**Reward hacking** exploits mismatch between score and intended task; **over-optimization** grows that mismatch with pressure. No intention to cheat is required. KL slows departure but cannot teach an input-blind scorer to compare digits.

### KL sweep and entropy

The letter suite sweeps the listed KL coefficients with the same REINFORCE initialization and update budget. For its uniform reference, the exact per-token regularized optimum is

$$p^*(v)=\frac{q(v)e^{r(v)/\beta}}{\sum_u q(u)e^{r(u)/\beta}},$$

where $r(v)$ is the contribution of letter $v$ to the count and $u$ indexes the vocabulary. This follows §43.7's response distribution derivation; the independent-position reward is additive, so it factorizes by position. The probe prints expected count, entropy and sequence KL for the sweep. At zero coefficient, interpret the result as the limiting deterministic optimum, not division by zero in the formula.

Finite noisy training need not reach the printed optima. Weak positive KL can still permit collapse. An **entropy bonus** $\alpha H$ rewards uncertainty; reference KL rewards similarity to a particular distribution. They agree up to constants only for a uniform reference.

### Length changes the meaning of a loss

A sequence probability is a product, so its log-probability is a sum. The probe's short and long hypothetical answers demonstrate that summed and per-token averaged log-probabilities can order responses differently. These arithmetic examples are not generated sorting answers.

Sequence-summed REINFORCE targets response reward; response-mean GRPO normalizes each answer's token contribution. Global token means give longer answers more terms; a fixed denominator changes this again. Length effects depend on these choices and advantage signs.

Include the end token in the completion mask, because deciding to stop is an action. Exclude padding, which is storage rather than a sampled decision. Distinguish an emitted end token from a maximum-length cutoff, and record whether the length metric counts termination. Never compare “KL per token” with “KL per answer” without stating the conversion and averaging scheme. Our bridge reports response sums; the letter entropy plot reports token means.

### Hyperparameters that have a mechanism

| Knob | What it changes | What to observe before changing it |
|---|---|---|
| Learning rate | size of each optimizer move | ratios, post-update KL and gradient norm |
| Rollout batch size | number of independent experiences | reward noise and diversity of prompts |
| Group size | comparisons available per prompt | tied groups, success rate, generation cost |
| Reuse epochs | optimization pressure on fixed data | stale-policy ratios and clipping frequency |
| Clip width | when beneficial ratio changes stop paying | whether clipping is active and which direction |
| Reference KL coefficient | price of cumulative departure | reward, truth and KL together |
| Reward scaling / normalization | advantage magnitude and prompt weighting | group spread and sparse-success behavior |
| GAE mixing parameter | reliance on sampled future rewards versus critic | value error and estimator variability |
| Maximum completion length | action horizon and truncation | response length and cutoff fraction |

Probe whether reward distinguishes correct from plausible wrong answers. Align rollout and rescore distributions, including temperature and truncation; verify masks, frozen records and KL units before tuning step sizes.

Render the figures from the GPU JSON with a CPU process:

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=$PWD/work/chapters/ch43/mpl .venv/bin/python code/rl/toy_env.py --figures
```
```text
figures=ch43_training.png,ch43_ppo_clip.png
```

**[run on the Spark]** Matplotlib reads saved JSON with its Agg backend and writes the assigned PNGs. No model or GPU is used. Both images were visually inspected.

### The production version in TRL

**[from docs]** [GRPOTrainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) handles generation, reward functions, masking and distributed work; set loss normalization explicitly. Online [PPO documentation](https://huggingface.co/docs/trl/main/en/ppo_trainer) uses `trl.experimental.ppo`, but this installed package lacks that module. That import is docs-only **(unverified)** locally; no upgrade was attempted.

TRL was already installed. The script builds a local GPT-2 and WordLevel tokenizer, saves an initial checkpoint for reference reload, downloads no weights and disables remote reporting. Extra special/prompt tokens make this an API smoke test rather than a matched categorical benchmark.

```bash
flock ~/file.transformer/.gpu.lock timeout 600 /usr/bin/time -f 'gpu_job_wall_seconds=%e' env PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$PWD/work/chapters/ch43/hf XDG_CACHE_HOME=$PWD/work/chapters/ch43/cache MPLCONFIGDIR=$PWD/work/chapters/ch43/mpl OMP_NUM_THREADS=4 .venv/bin/python -u code/rl/trl_toy.py
```
```text
trl=1.14.1 model_parameters=14016 cuda=True
{'loss': '0.001663', 'grad_norm': '0.8398', 'learning_rate': '0.0007', 'num_tokens': '560', 'completions/mean_length': '6', 'completions/min_length': '6', 'completions/max_length': '6', 'completions/clipped_ratio': '0.8625', 'completions/mean_terminated_length': '3.6', 'completions/min_terminated_length': '3.6', 'completions/max_terminated_length': '3.6', 'rewards/reward/mean': '1.363', 'rewards/reward/std': '1.1', 'reward': '1.363', 'reward_std': '1.1', 'frac_reward_zero_std': '0.05', 'kl': '0.01663', 'entropy': '1.918', 'clip_ratio/low_mean': '0', 'clip_ratio/high_mean': '0', 'clip_ratio/region_mean': '0', 'clip_ratio/low_min': '0', 'clip_ratio/high_max': '0', 'step_time': '0.07453', 'epoch': '0.1562'}
{'loss': '0.006779', 'grad_norm': '0.9452', 'learning_rate': '0.0003667', 'num_tokens': '1120', 'completions/mean_length': '6', 'completions/min_length': '6', 'completions/max_length': '6', 'completions/clipped_ratio': '0.875', 'completions/mean_terminated_length': '4.8', 'completions/min_terminated_length': '4.8', 'completions/max_terminated_length': '4.8', 'rewards/reward/mean': '1.95', 'rewards/reward/std': '0.9951', 'reward': '1.95', 'reward_std': '0.9951', 'frac_reward_zero_std': '0.1', 'kl': '0.06779', 'entropy': '1.883', 'clip_ratio/low_mean': '0', 'clip_ratio/high_mean': '0', 'clip_ratio/region_mean': '0', 'clip_ratio/low_min': '0', 'clip_ratio/high_max': '0', 'step_time': '0.01236', 'epoch': '0.3125'}
{'loss': '0.009215', 'grad_norm': '1.276', 'learning_rate': '3.333e-05', 'num_tokens': '1680', 'completions/mean_length': '6', 'completions/min_length': '6', 'completions/max_length': '6', 'completions/clipped_ratio': '0.85', 'completions/mean_terminated_length': '4.8', 'completions/min_terminated_length': '4.8', 'completions/max_terminated_length': '4.8', 'rewards/reward/mean': '1.863', 'rewards/reward/std': '1.031', 'reward': '1.863', 'reward_std': '1.031', 'frac_reward_zero_std': '0', 'kl': '0.09215', 'entropy': '1.858', 'clip_ratio/low_mean': '0', 'clip_ratio/high_mean': '0', 'clip_ratio/region_mean': '0', 'clip_ratio/low_min': '0', 'clip_ratio/high_max': '0', 'step_time': '0.01157', 'epoch': '0.4688'}
{'train_runtime': '1.096', 'train_samples_per_second': '219', 'train_steps_per_second': '27.38', 'train_loss': '0.005886', 'epoch': '0.4688'}
TRL_steps=30 device=cuda elapsed_seconds=1.330
gpu_job_wall_seconds=5.94
```

**[run on the Spark]** The report keeps the full log; this excerpt preserves reward, length, KL and completion. The log also emitted a padding-mask warning. Prompts have equal length here, but the randomly initialized model can emit special tokens; this remains an API smoke test, not a matched language benchmark.

After Bash → lock → timeout → Python, TRL repeats prompts, generates, decodes, calls our Python reward, normalizes groups and constructs masked losses. Accelerate selects the device; reference likelihoods price departure; its optimizer updates policy weights. The handwritten code explains those otherwise hidden operations.

## 43.9 Troubleshooting: inspect the contract before the optimizer

> **Mental model — what / why / how**
>
> ```text
> generation distribution → stored old logp → rescore identical tokens
> reward units → detached advantage → real-token mask → scalar loss
> gradients → policy only; metrics → independent truth + units
> ```
>
> **What clicks:** An RL loop is a contract among sampling, scoring, masks and frozen records; inspect the broken link before increasing compute.
>
> **Misconception replaced:** A flat reward curve necessarily needs a larger model or a longer run.
>
> **How to prove it:** Differentiate a masked toy loss and inspect padding gradients. This CPU probe demonstrates that storage-only positions contribute nothing.
>
> ```bash
> OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/rl/toy_env.py --probe 9
> ```
> ```text
> mask= [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]] gradient= [[-0.25, -0.25, -0.0, -0.0], [0.1666666716337204, 0.1666666716337204, 0.1666666716337204, 0.0]]
> finite_gradient= True padding_gradient_zero= True
> ```
>
> **[run on the Spark]**

The displayed gradients also show equal **response** weighting: each row's real-token gradients sum to the same magnitude despite different real lengths. This is the contract of our response-mean GRPO loss. It would differ under global token weighting. The mask's zeros are not merely ignored in a metric; they remove those positions' contribution to the scalar loss and its gradient.

| Symptom | Likely broken assumption | First useful check / correction |
|---|---|---|
| Every GRPO advantage is zero | all responses in each group tie | inspect actual reward groups; adjust prompt difficulty or initialization |
| NaN standard deviation | a single-response group or nonfinite scores | require multiple responses and finite rewards |
| PPO ratio stays one across epochs | old probabilities are recomputed with current weights | store detached old log-probabilities once per rollout |
| PPO ratio is wrong before an update | rollout and rescore distributions differ | align temperature, truncation, dropout and token IDs |
| Positive-advantage answers become less likely | loss sign is reversed | check an enumerated one-step gradient, as in §43.2 |
| Prompt or padding affects the update | shifted completion mask is misaligned | mask the target positions after the autoregressive shift |
| Value targets keep changing during reuse | targets are not frozen | compute them once from rollout rewards and old values |
| KL grows despite PPO clipping | local clipping confused with reference restraint | inspect both old-policy movement and reference KL |
| Proxy reward rises while truth falls | grader mismatch / reward-model extrapolation | evaluate an independent verifier and probe wrong answers |
| Longer answers dominate the batch | token/response averaging differs from intent | inspect denominator, cutoff handling and end-token inclusion |
| GPU command appears silent | waiting on shared lock or buffered stdout | retain the lock; use unbuffered Python and read the job log |
| `nvidia-smi` fails only in sandbox | runner cannot see driver device nodes | compare authorized host readback; do not reinstall from that evidence |

Python creates a differentiable selected-logprob tensor, fixed records and a mask; multiplication removes padded terms before averaging. Backward therefore gives zero padding gradients. This isolates mask correctness without training.

Run the CPU tests before spending GPU time:

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -p no:cacheprovider code/rl/test_rl.py
```
```text
..............                                                           [100%]
14 passed in 1.05s
```

**[run on the Spark]** Tests cover exact gradients, baseline independence and shrinkage, GAE, both clipping directions, tied groups, KL, detachment, masks and short CPU learning. GPU visibility and pytest caching are disabled; no weights are downloaded. Passing validates contracts, not reward suitability.

Preserve seeds, configuration, samples, reward, independent truth, KL units, entropy, length and reference identity. Distinguish an incorrect estimator, incomplete convergence and a successfully optimized objective whose behavior you dislike; they require different fixes.

### 🔬 Do: an experiment, end to end

**Research move: a seed-spread measurement: set the effect of β against the variation across seeds.** Three seeds at each of three β values put the between-β difference next to the within-β spread; an effect counts only if it is larger than that spread.

**Hypothesis.** raising the reference-KL coefficient β lowers exact expected reward and raises per-token entropy, with between-β differences much larger than the seed-to-seed range at a fixed β. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch43/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** Reuse `code/rl/toy_env.py:TinyPolicy` and `train_reinforce`, including the independent previous-batch baseline and sequence-summed KL. Run 120 updates with batch 128 at seeds 0, 1 and 2; compare beta 0, .5 and 2. Reset the seed for each beta within seed; sampling then diverges as policies change, which is expected. Hold the uniform reference, horizon, optimizer and count reward fixed. Final metrics enumerate each learned distribution; they are exact expectations for that policy, not noisy final rollout means. All work is CPU because this categorical experiment gains no research validity from occupying the GPU.

**Run it** **[run here]** (CPU, about a second). Your output goes to `work/chapters/ch43/mine/`. The tracked files directly under `runs/research/reference/ch43/` (`raw.txt`, `results.json`, `environment.json`) are the author's reference run; the driver refuses any directory that already holds a `results.json`, so the reference cannot be overwritten.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/research/experiments/ch43_kl_tradeoff.py --out work/chapters/ch43/mine
```

**[run on the Spark]** — CPU reference summary from this driver; full records in `runs/research/reference/ch43/`.

```text
seed beta exact_reward entropy_nats_per_token KL_nats_per_response
0 0.0 5.971767 0.033134 6.392869
0 0.5 4.794917 0.638369 2.761459
0 2.0 2.679004 1.070189 0.170542
1 0.0 5.973011 0.031882 6.400383
1 0.5 4.768499 0.648806 2.698841
1 2.0 2.746497 1.065197 0.200492
2 0.0 5.970990 0.033936 6.388058
2 0.5 4.696128 0.670717 2.567369
2 2.0 2.601550 1.075212 0.140402
```

**[run here]** On an x86 laptop the nine rows matched the Spark reference to within 1.7e-6 in every column (for example KL 2.761460 here versus 2.761459 at seed 0, β = 0.5). The last printed digit can differ between machines, so compare at a tolerance, never by string equality.

**Metric:** exact expected reward (maximum 6) and entropy in nats per token of each learned policy, enumerated rather than sampled; KL in nats per response. **Error bar / variance source:** seeds 0, 1 and 2 at each β. In the reference, the reward range across seeds is 0.002 at β = 0, 0.099 at β = 0.5 and 0.145 at β = 2, while the closest rows of neighbouring β values are more than 1.17 apart. **What would change your mind:** if the reward or entropy ordering across β reverses at any seed, or the seed range at some β exceeds half the gap to its neighbour, the claim that β rather than the seed explains the table is withdrawn. An independent true-task score that falls while proxy reward rises would change the objective itself, not just this table. **What this does not show:** anything about language-model RL: this policy ignores its prefixes, so the exact KL optimum of §43.8 holds here and not for a GPT. Nor whether lost diversity is bad, which depends on the task you intended.

Fill this table in your log from `work/chapters/ch43/mine/raw.txt` (one row per arm; keep the reference as separate rows, never overwrite it):

| Seed | β | Exact expected reward | Entropy (nats/token) | KL (nats/response) | Reward range across seeds at this β |
|---:|---:|---:|---:|---:|---:|

Read the reward and entropy columns together, then put the largest seed range beside the smallest between-β gap. Would preserving diversity be desirable for this all-one-letter task? The answer depends on the intended task, not the curve.

### 🛠 Build: the artefact

Keep in `work/chapters/ch43/`: the driver output in `mine/` (all nine per-update histories are in `results.json`); a `note.md` tradeoff note with your table, the seed-range-versus-β-gap comparison, units (tokens versus responses), and one sentence saying whether diversity is a goal for this task or merely an observation; and your `log.md` and `abstract.md`. Compare with the author's reference files directly under `runs/research/reference/ch43/` — compare, do not copy; your files stay under the names above in your chapter folder. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, math, pathlib, re
d = pathlib.Path('work/chapters/ch43')
r = json.loads((d / 'mine/results.json').read_text())  # absent until you run the 🔬 command
assert not r['smoke'], 'run the full driver, not --smoke'
assert len(r['rows']) == 9 and all(len(x['history']) == r['steps'] == 120 for x in r['rows'])
assert {(x['seed'], x['beta']) for x in r['rows']} == {(s, b) for s in (0, 1, 2) for b in (0.0, 0.5, 2.0)}
note = (d / 'note.md').read_text().lower()
assert 'seed' in note and ('goal' in note or 'observation' in note), 'note.md: seed spread and the diversity decision'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert "We repeated the chapter's categorical REINFORCE experiment" not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 43 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 43 done-when: PASS`. On a fresh clone it fails at its first line, because `mine/results.json` does not exist until you run the 🔬 command; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and `note.md` compares the seed spread with the β gaps and settles whether diversity is a goal. The portfolio index (local/historical artifact omitted) collects it for Chapter 50.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — β buys diversity with reward, and the trade is far larger than seed noise; **why** — the KL term prices every departure from the uniform reference; **evidence** — your three β rows and the seed ranges; **caveat** — a prefix-independent toy with an all-one-letter reward. Fill the transitions with your own numbers from `work/chapters/ch43/mine/raw.txt`, then name the strongest extension of the claim that your evidence does not support.

Whiteboard task: derive p*(v) proportional to q(v) exp(r(v)/beta), then mark which simplification fails when actions change future GPT prefixes. Do it from memory before reopening the code.

Write a 150-word abstract of your own result in `work/chapters/ch43/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We repeated the chapter's categorical REINFORCE experiment across three seeds while varying the reference-KL coefficient at a fixed update budget. Every policy used six independent token positions and rewarded the count of one selected letter. At seed zero, coefficients 0, 0.5 and 2 produced exact expected rewards 5.971767, 4.794917 and 2.679004. Corresponding per-token entropies were 0.033134, 0.638369 and 1.070189 nats. The same reward and entropy ordering held at the other seeds. Stronger KL therefore preserved more distributional diversity while reducing the optimized count reward in this experiment. Final metrics enumerate the learned policies, although training remains stochastic. Diversity loss is optimal for this count task and is not automatically reward hacking. The model ignores generated prefixes and cannot establish the behavior of language-model RL. An independent task criterion and matched normalization would be necessary before extending this tradeoff to assistant quality or comparing PPO and GRPO with these REINFORCE trajectories.

Research discussion:

- “Why not call low entropy a failure?” *The task rewards repeating one letter. Failure requires an intended criterion that this reward misses.*
- “Can we reuse this beta unchanged for response-mean GRPO?” *No. Advantage normalization and token/response reductions change reward pressure relative to KL.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Your β = 0 policy is nearly deterministic. Is that a failure or the optimum, and what measurement would tell you?” *A good answer separates reward from intent: for this count reward, collapse is the optimum (§43.8's formula gives a point mass as β → 0), so calling it a failure needs an independent task criterion. It then names one, such as an exact-match checker on a task whose correct answers are genuinely diverse.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch43/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, source hashes from `work/chapters/ch43/mine/environment.json`), result (every arm, with a link to `work/chapters/ch43/mine/raw.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line: **hit** if each predicted reward was within 0.5 of the seed mean and you called the seed-range-versus-gap comparison correctly, **near** if the ordering and the comparison were right but a reward was off by more than 0.5, **miss** if the ordering was wrong. Do not rewrite the prediction after seeing the table; a miss you can explain teaches more than a hit you edited into existence.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; `code/research/anki_export.py` turns it into a card. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [Which group normalization changes the objective?](../paper/explainers/shao_deepseekmath_grpo_2402.03300.md)
- [How do standard trainers expose these contracts?](46_huggingface_ecosystem.md)
- [Does the InstructGPT recipe's per-token KL penalty trade reward for similarity the way this toy does?](../paper/explainers/ouyang_instructgpt_2203.02155.md)

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch43/log.md ABSTRACT=work/chapters/ch43/abstract.md \
  RESULTS=work/chapters/ch43/note.md RAW=work/chapters/ch43/mine/raw.txt \
  > work/chapters/ch43/critique_prompt.txt
```

Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

## ✅ Check yourself

1. What is a state in single-turn language-model RL, and why include the prefix? *It is the prompt plus all generated tokens available before the next decision. That prefix determines the conditional action distribution and contains the history needed for the next transition.*
2. Why can a nondifferentiable checker train a differentiable model? *The reward is a fixed coefficient multiplying a differentiable selected-token log-probability. The score-function identity gives the derivative of expected reward after averaging samples; no derivative of the checker or sampled action is required.*
3. Does subtracting the current group's reward mean automatically preserve an unbiased raw-reward gradient? *No. The sample contributes to its own baseline, causing finite-group shrinkage even before standard-deviation scaling. An independent or leave-one-out baseline supports the unbiasedness proof; random group normalization changes weighting further.*
4. What happens to GAE at its endpoint mixing settings? *At zero it uses one temporal-difference residual and relies on a future value prediction. At one, for a complete episode with terminal value zero, residuals telescope into sampled return minus the initial value.*
5. Does PPO clipping keep every action's probability inside the clip interval? *No. It clips the benefit of sufficiently large helpful ratio changes in a sampled surrogate. Shared parameters, other loss terms and optimizer state can still move probabilities and KL.*
6. How do reference and old policy differ? *The old policy defines the most recent rollout distribution and is refreshed between batches. The reference anchors a post-training stage. Small steps relative to successive old policies can accumulate a large departure from the reference.*
7. A learned reward score improves while exact sorting gets worse. Is that evidence that backpropagation failed? *It can indicate the opposite: the optimizer successfully exploits the proxy. Compare independent truth with the optimized score, and repair the feedback rather than assuming more optimization will repair it.*
8. What improves when best-of-n gets a higher score, and what remains unchanged? *The returned answer improves under the selector at additional generation cost. The policy weights remain unchanged until an explicit training step, such as supervised fine-tuning on selected responses, is performed.*

## Sources

All URLs were opened on 2026-12-08. The table of claims, pages and supporting phrases is in `runs/review_20261208/cite-f/sources_checked_ch43_rl.md` (local/historical artifact omitted). The chapter's own outputs (`[run on the Spark]`, `[run here]`) are the repository's recorded runs and were not re-checked here. `torch.std` and its sample correction were also confirmed by running PyTorch 2.15 on the laptop.

**Primary sources**

1. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov, “Proximal Policy Optimization Algorithms”, arXiv:1707.06347, 2017, <https://arxiv.org/abs/1707.06347>. The abstract's “multiple epochs of minibatch updates” (🧠 Think, §43.5); TRPO's KL constraint, §2.2, Eqs. 3–4 (§43.5); the probability ratio and the clipped objective, §3, Eq. 7, with “removes the incentive for moving r_t outside of the interval” (§43.5); the combined policy and squared-error value loss with a coefficient, Eq. 9, and the truncated GAE, Eqs. 11–12 (§43.4, §43.5). Accessed 2026-12-08.
2. John Schulman, Philipp Moritz, Sergey Levine, Michael I. Jordan and Pieter Abbeel, “High-Dimensional Continuous Control Using Generalized Advantage Estimation”, ICLR 2016, arXiv:1506.02438, <https://arxiv.org/abs/1506.02438>. Value, state-action value and advantage, Eqs. 2–3; the TD residual, the k-step estimators and their telescoping sum, Eqs. 11–15; GAE as the exponentially weighted average, Eq. 16; the λ = 0 and λ = 1 cases and their bias and variance, Eqs. 17–18 (§43.4). Accessed 2026-12-08.
3. Long Ouyang and 19 co-authors, “Training language models to follow instructions with human feedback” (InstructGPT), arXiv:2203.02155, 2022, <https://arxiv.org/abs/2203.02155>. §3.5: the reward model's scalar reward, “a per-token KL penalty from the SFT model at each token”, “The value function is initialized from the RM”; Appendix C: reward models and value functions with a scalar projection layer, fp16 weights with fp32 master copies, the KL reward coefficient (§43.5). Accessed 2026-12-08.
4. Zhihong Shao and 10 co-authors, “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models”, arXiv:2402.03300, 2024, <https://arxiv.org/abs/2402.03300>. §4.1: GRPO “foregoes the critic model, instead estimating the baseline from group scores”; the KL penalty placed in the per-token reward for PPO, Eq. 2; the GRPO objective with a response mean over tokens, Eq. 3; the sampled KL estimator, Eq. 4; the advantage as reward minus group mean over group standard deviation, §4.1.2; Figure 4's policy, value, reference and reward models (§43.2, §43.5, §43.6). The paper does not say which standard-deviation convention it uses. Accessed 2026-12-08.
5. DeepSeek-AI, “DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning”, arXiv:2501.12948v1, 22 January 2025, <https://arxiv.org/abs/2501.12948v1> (later published in *Nature* 645, 633–638, 2025, as the arXiv record states). §2.2: R1-Zero trained with GRPO from the base model, with accuracy rewards and format rewards; §2.3: cold start, reasoning-oriented RL, rejection sampling and supervised fine-tuning, RL for all scenarios (§43.6). Accessed 2026-12-08.
6. Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning and Chelsea Finn, “Direct Preference Optimization: Your Language Model is Secretly a Reward Model”, NeurIPS 2023, arXiv:2305.18290, <https://arxiv.org/abs/2305.18290>. The Bradley–Terry preference model, §3, Eq. 1; the closed-form optimum, the reward written through the optimal policy, and the DPO loss, §4, Eqs. 4, 5 and 7; the derivation by a KL to the optimum, Appendix A.1 (§43.7, §43.8). Accessed 2026-12-08.
7. Noam Razin, Sadhika Malladi, Adithya Bhaskar, Danqi Chen, Sanjeev Arora and Boris Hanin, “Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization”, ICLR 2025, arXiv:2410.08847, <https://arxiv.org/abs/2410.08847>. Only the abstract was read: “the likelihood of preferred responses often decreases during training … which we term likelihood displacement” (§43.7). Accessed 2026-12-08.
8. Hanze Dong and 9 co-authors, “RAFT: Reward rAnked FineTuning for Generative Foundation Model Alignment”, *Transactions on Machine Learning Research*, 12/2023, arXiv:2304.06767, <https://arxiv.org/abs/2304.06767>. §3.2: sample K responses, keep the highest-reward one, fine-tune on the kept set; the “best-of-K policy”; §3.3: PPO “typically requires loading 4 models at the same time” (§43.5, §43.7). Accessed 2026-12-08.
9. John Schulman, “Approximating KL Divergence”, author's blog (DeepSeekMath cites it as 2020), <http://joschu.net/blog/kl-approx.html>. The estimator k3 = (r − 1) − log r, positive because log x ≤ x − 1, and unbiased under samples from the first distribution (§43.6). This is the reference DeepSeekMath gives for its Eq. 4. Accessed 2026-12-08.
10. *TRL documentation* (main branch), Hugging Face: [GRPO Trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) (reward functions, the group mean and standard deviation, the `loss_type` choices and their length bias) and [PPO Trainer](https://huggingface.co/docs/trl/main/en/ppo_trainer) (the classes are documented as `trl.experimental.ppo.PPOTrainer` and `trl.experimental.ppo.PPOConfig`) (§43.8). Accessed 2026-12-08.
11. *PyTorch 2.15 documentation*, PyTorch Foundation: [`torch.std`](https://docs.pytorch.org/docs/2.15/generated/torch.std.html) (“Defaults to Bessel's correction, `correction=1`”; §43.6, §43.9) and [`torch.multinomial`](https://docs.pytorch.org/docs/2.15/generated/torch.multinomial.html) (§43.3). Accessed 2026-12-08.

**Secondary sources to expand with**

- Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (MIT Press, 2018), free PDF from the [authors' page](http://incompleteideas.net/book/the-book-2nd.html): Markov decision processes, returns, value functions, REINFORCE with a baseline and actor-critic methods, with proofs.
- OpenAI, *Spinning Up in Deep RL*, [Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html): the same derivation as §43.2 in code, including the lemma that the expected score is zero, the reward-to-go form and baselines.
- The program's own explainers for sources 1, 3, 4 and 5 under [`paper/explainers/`](../paper/explainers/), for example [PPO](../paper/explainers/schulman_ppo_1707.06347.md) and [DeepSeekMath](../paper/explainers/shao_deepseekmath_grpo_2402.03300.md): a guided reading of each paper.

**Unverified claims**

- The origin of REINFORCE (§43.2). The PPO and GAE reference lists give R. J. Williams, “Simple statistical gradient-following algorithms for connectionist reinforcement learning”, *Machine Learning* 8(3–4), 229–256, 1992. The article page was not readable today (the publisher redirected to a sign-in page), so the lesson's description of REINFORCE rests on the derivation in the text and on Sutton and Barto.
- The formula for the variance-minimizing constant baseline and the (G − 1)/G shrinkage of a self-including group mean (§43.2). Both are derived or measured in the lesson (probe 2 prints them); no paper was opened for them. The GAE paper points to Greensmith, Bartlett and Baxter (2004) for the analysis of baselines.
- “Often called the reverse KL” for KL(current ‖ reference) (§43.3): a naming convention; no source was opened for it.
- “RL with verifiable rewards”, RLVR, as a term (§43.6): no source was opened for where the name comes from.
- “InstructGPT-style PPO commonly puts sampled reference log-ratio costs into token rewards” (§43.5): DeepSeekMath §4.1 calls this “the standard approach” and cites InstructGPT; how common it is across implementations was not measured.

Previous: [Chapter 42: Evaluation: how do you know a model is good? ←](42_evaluation.md)

Next: [Chapter 44: Debugging training runs: a bug gallery with reproductions →](44_debugging_training_runs.md)
