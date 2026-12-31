# Chapter 3: Neural networks from zero

> **Level:** 101. Uses Chapter 2's math.
> **Goal:** Understand exactly what a neural network is, how it learns (backpropagation), and the standard "tricks" (embeddings, residual connections, normalization, dropout) that the Transformer is built from.
> **Prerequisites / deeper math:** prereq [NN chapters 01–03](../prereq/research/neural_networks/README.md) develop neurons, explicit gradients and tested training.
> **Code:** `code/00_neural_net_numpy.py` is a complete network with hand-written backprop.


### 🧠 Think: the question behind this chapter

How do you know your slope calculation is right? Backprop (§3.8) computes the slope of the loss with respect to each weight exactly, using the chain rule. Wiggling measures it: nudge one weight a little, see how much the loss changes, divide (Chapter 0 §0.2 did this). If the two disagree, something is wrong. A falling loss is not enough proof: a network can still learn with a slightly wrong slope. Researchers who study why training goes well or badly, such as [Glorot and Bengio](../paper/explainers/glorot_bengio_init_web.md), look inside at these slopes rather than only at the final score.

Predict: if you shrink the size of the wiggle from `0.01` to `0.000001`, will the biggest disagreement between wiggling and backprop get smaller, bigger, or stay the same?

Prediction: ____ (write it in your log before continuing)


---

## 3.1 The neuron: a weighted vote

For smaller steps before this tour of activations, study [NN1A: One prediction and one update](00_nn_foundations_1a_prediction_and_update.md). It builds the weighted vote, bias and binary decision, then calculates one discrete update without derivatives.

An artificial **neuron** combines input numbers into one output number. Think of the inputs as measurements from one example. A **weight** tells us how a change in one measurement changes the combined score. A **bias** adds an offset to that score. An **activation function** then transforms the score before we pass it onward. This is a mathematical unit, not a detailed model of a biological neuron.

Start with input $\mathbf{x}=[2,-1]$. Give its first coordinate weight $0.5$ and its second coordinate weight $1$. Multiply matching coordinates, add the products, then add bias $0.25$:

$$z=0.5\times2+1\times(-1)+0.25=0.25.$$

The first weighted input contributes $1$; the second contributes $-1$. They cancel. The bias remains. We call $z$ the **preactivation**, the score before the activation function acts. A negative weight reverses a coordinate's contribution; a zero weight ignores it. The bias lets the neuron shift its score even when every input is zero. These roles explain why both weights and biases are useful.

For this neuron, choose **ReLU**, short for *rectified linear unit*. It keeps a positive score and replaces a negative score with zero. At zero it also returns zero:

$$a=\operatorname{ReLU}(z)=\max(0,z).$$

We say “a equals the larger of zero and z.” Here the output $a$ is $0.25$. ReLU does **not** squash every input into a bounded interval: a positive input passes through unchanged, however large it is. Its bend at zero is the key property. On each side of zero it is straight; across zero the rule changes.

Now write the same calculation for any number of coordinates:

$$z=\sum_{i=1}^{n}w_ix_i+b=\mathbf{w}\cdot\mathbf{x}+b,\qquad a=f(z).$$

Here $n$ counts input coordinates; $i$ selects one coordinate; $x_i$ is that input and $w_i$ is its matching weight. The vectors $\mathbf{x}$ and $\mathbf{w}$ each have length $n$. The dot denotes their dot product (Chapter 2.3). The bias $b$, preactivation $z$ and output $a$ are scalars, each a single number. The function $f$ is the chosen activation, here ReLU. We say “z equals the sum, over input coordinates, of weight times input, plus bias; a equals f applied to z.”

The weights and bias are **parameters**, values that training can change. The input is data supplied to the neuron. For this example, the ReLU rule has no learned parameters. Computing an output with fixed parameters is a **forward calculation**; it does not itself learn them.

The map $\mathbf{x}\mapsto\mathbf{w}\cdot\mathbf{x}$ is **linear**: it preserves addition and scaling. Adding $b$ makes the score map **affine**, meaning linear plus an offset. If $b$ is nonzero, zero input gives a nonzero score, so the score map is not linear. In software, the name “linear layer” commonly includes this bias. Keep the mathematical distinction even when the software name does not.

> **Mental model:** The affine map combines and offsets measurements. The activation decides how the resulting score passes onward. Keep these two operations separate.

### Common activation functions

| Name | Formula | Shape | Where used |
|---|---|---|---|
| **ReLU** | $\max(0,z)$ | zero for negative inputs; keeps positive inputs | **Transformer's feed-forward layers (paper eq. 2)** |
| GELU | $z\cdot\Phi(z)$ | curved near zero; not bounded | BERT, GPT-2/3 |
| Sigmoid | $1/(1+e^{-z})$ | S-curve with values strictly between 0 and 1 for finite $z$ | LSTM gates, binary probability outputs |
| tanh | $(e^z-e^{-z})/(e^z+e^{-z})$ | S-curve with values strictly between −1 and 1 for finite $z$ | RNNs |

Here $e$ is the exponential base from Chapter 2.6. The symbol $\Phi(z)$ denotes the standard-normal cumulative distribution function: the probability that a standard bell-curve random number is at most $z$. You do not need its formula for this chapter; the paper uses ReLU.

**Try before checking.** Keep the weights and bias above, but change the input to $[2,-2]$. Calculate each contribution, $z$, and $a$. Then return to input $[2,-1]$ and change only the second weight to $0.25$. Explain why the two changes affect the score differently.

<details><summary>Explained answers: changed input and changed weight</summary>

For $[2,-2]$, the products are $1$ and $-2$. Adding the bias gives $z=-0.75$, so ReLU gives $a=0$. For the original input with the second weight changed, the products are $1$ and $-0.25$. Thus $z=1$ and $a=1$. Changing the input changes the example being evaluated. Changing the weight changes the neuron's rule for all examples. A change in weight contributes the weight change times that example's input coordinate; it need not move every example's score in the same direction.

</details>

## 3.2 Why we need the non-linear activation

Suppose we pass a score through another affine map, with no activation between them. For one scalar input $x$, let the first map produce $s=2x+1$ and the second produce $y=3s-4$. Substitution gives

$$y=3(2x+1)-4=6x-1.$$

We say “y equals six times x minus one.” The two maps together still multiply the input by a constant and add an offset. For $x=2$, the intermediate score is $5$ and the final score is $11$. The single affine map gives the same $11$. The bias has not disappeared; it has changed along with the weight.

The same reasoning works for vectors. We use **row vectors** in this chapter: the input sits to the left of its weight matrix. Let $\mathbf{x}$ have shape $1\times n$. The first weight matrix $W_1$ has shape $n\times m$ and bias $\mathbf{b}_1$ has shape $1\times m$. The next weight matrix $W_2$ has shape $m\times p$ and bias $\mathbf{b}_2$ has shape $1\times p$. Here $n,m,p$ count input, intermediate and output coordinates. Substituting the first map into the second gives

$$(\mathbf{x}W_1+\mathbf{b}_1)W_2+\mathbf{b}_2
=\mathbf{x}(W_1W_2)+(\mathbf{b}_1W_2+\mathbf{b}_2).$$

We say “multiply x by the product of the two weight matrices, then add the first bias multiplied by the second weight matrix, plus the second bias.” The combined weight has shape $n\times p$; the combined bias has shape $1\times p$. Distributing the multiplication explains the bias term. Repeating this substitution collapses any finite stack of affine maps without intervening nonlinearities to one affine map.

This does not mean every such stack can represent every affine map. A narrow intermediate layer can restrict the **rank**, the number of independent directions the linear part can carry. If the intermediate width is $m$, then $W_1W_2$ has rank at most $m$, and at most the rank of either factor. Biases shift outputs; they do not recover lost directions. Chapter 17 develops rank in detail. Factoring an affine map into layers can also change how training behaves. The statement here concerns the kind of input-output function, not identical training behavior.

[Chapter 0 §0.4](00_foundations_ai_ml_deep_learning.md#04-what-a-neural-network-is) introduces this collapse. ReLU breaks it because the intermediate score determines which coordinates pass through. For the scalar example, inserting ReLU gives $y=3\max(0,2x+1)-4$. For inputs with $2x+1\le0$, the output stays at $-4$. For inputs with $2x+1>0$, it follows $6x-1$. One affine map cannot have both a flat region and a region with nonzero slope. That change of rule lets a network represent relationships that a single affine map cannot. Section 3.4 makes this concrete with XOR.

## 3.3 A layer = many neurons = one matrix multiply

A **dense**, or **fully connected**, layer computes several scores from the same input. Each output coordinate has its own weights and bias. Start with the input $[2,-1]$ from §3.1 and put three neurons beside one another. Before applying ReLU, their calculations are:

| Output coordinate | Weights for the two inputs | Bias | Preactivation |
|---|---|---|---|
| First | $[0.5,1]$ | $0.25$ | $0.5(2)+1(-1)+0.25=0.25$ |
| Second | $[1,-0.5]$ | $1$ | $1(2)+(-0.5)(-1)+1=3.5$ |
| Third | $[-1,2]$ | $-1$ | $(-1)(2)+2(-1)-1=-5$ |

The score row is $\mathbf{z}=[0.25,3.5,-5]$. Apply ReLU to each coordinate to obtain $\mathbf{h}=[0.25,3.5,0]$. The input is shared, but the neurons measure different combinations of it. This lets the next layer use several derived features instead of a single score.

Place each neuron's weight vector in one **column** of $W$:

$$\mathbf{x}=\begin{bmatrix}2&-1\end{bmatrix},\quad
W=\begin{bmatrix}0.5&1&-1\\1&-0.5&2\end{bmatrix},\quad
\mathbf{b}=\begin{bmatrix}0.25&1&-1\end{bmatrix}.$$

The first column reproduces the first neuron's calculation. The other columns reproduce the remaining calculations. Matrix multiplication collects these dot products into one operation:

$$\mathbf{z}=\mathbf{x}W+\mathbf{b},\qquad \mathbf{h}=\operatorname{ReLU}(\mathbf{z}).$$

We say “z equals x times W plus b; h equals ReLU applied to each coordinate of z.” In this example, $\mathbf{x}$ is $1\times2$, $W$ is $2\times3$, and $\mathbf{b}$, $\mathbf{z}$ and $\mathbf{h}$ are $1\times3$. In general, $n$ inputs and $m$ outputs require $W$ of shape $n\times m$ and a bias row of shape $1\times m$. The output row has shape $1\times m$. There are $nm$ weights and $m$ biases, independent of how many examples we process.

**Batches.** Put several example rows in a matrix $X$. For a batch of $B$ examples, $X$ has shape $B\times n$. Capital letters $Z$ and $H$ now denote the score and activation matrices:

$$Z=XW+\mathbf{b},\qquad H=\operatorname{ReLU}(Z),\qquad Z,H:\ B\times m.$$

We say “multiply every input row by the same W, add the same bias row to every result, then apply ReLU coordinate by coordinate.” Reusing the bias across rows is called **broadcasting** (Chapter 4). It adds no new parameters. Append example $[-1,2]$ to the worked input. Its scores are $[-0.5+2+0.25,-1-1+1,1+4-1]=[1.75,-1,4]$. Its activations are $[1.75,0,4]$. Both rows use exactly the same weights and biases.

**PyTorch's naming and orientation.** `nn.Linear(n, m)` computes the affine operation alone. It does not apply ReLU. It stores weights in an output-by-input array, with shape $m\times n$, which is the **transpose** of our displayed $W$. If its stored array is $A$, its calculation is $X A^\top+\mathbf{b}$; $A^\top$ means exchanging rows and columns. It stores the bias as a length-$m$ vector and broadcasts it across example rows. Thus `nn.Linear(2, 3)` followed by `nn.ReLU()` represents our full worked block. Calling $f(\mathbf{x}W+\mathbf{b})$ `nn.Linear` alone would omit an operation.

The Transformer's position-wise feed-forward network (paper §3.3, eq. 2) uses an affine map, ReLU, then another affine map:

$$\operatorname{FFN}(\mathbf{x})=\max(0,\mathbf{x}W_1+\mathbf{b}_1)W_2+\mathbf{b}_2.$$

We say “project x into the hidden coordinates, add the hidden bias, apply ReLU, then project back and add the output bias.” In the paper's base model, $W_1$ is $512\times2048$ and $W_2$ is $2048\times512$. The biases have lengths $2048$ and $512$. The output returns to the input width so the surrounding residual connection can add the original input. The same operation acts independently on each token's row, with shared parameters. This feed-forward block does not itself mix information between tokens; attention does that.

## 3.4 A network = layers stacked

A **hidden layer** produces intermediate features rather than the final answer. A **multi-layer perceptron (MLP)** passes those features through more affine maps, with nonlinear activations between maps. The widths must match: one map's output coordinates become the next map's input coordinates.

```
input x ──► [Affine → ReLU] ──► [Affine → ReLU] ──► [Affine] ──► output scores
                hidden features     hidden features     output layer
```

For a small numerical network, use the three hidden activations $\mathbf{h}=[0.25,3.5,0]$ from §3.3. Choose output weights $[2,-1,0.5]$ and output bias $0.5$. The scalar output is

$$y=2(0.25)-1(3.5)+0.5(0)+0.5=-2.5.$$

We say “y equals a weighted sum of the hidden activations plus the output bias.” The hidden features now act as inputs to the output neuron. In row-vector notation this is $y=\mathbf{h}W_2+b_2$, where $W_2$ has shape $3\times1$ and $b_2$ is a scalar. For the other example, $\mathbf{h}=[1.75,0,4]$, the output is $6$. ReLU at the output is **not** a universal requirement. It would erase our negative score. A regression model may need negative predictions; a classifier often needs unrestricted scores, called logits (§3.5), before converting them to probabilities.

**XOR: what one affine decision cannot do.** XOR takes two binary inputs, each either zero or one, and returns one exactly when they differ. Specify the model before discussing its limit: let a classifier compute an affine score $s=w_1x_1+w_2x_2+b$, then predict one when $s\ge0$ and zero when $s<0$. The decision boundary is a straight line in the input plane. A fixed threshold other than zero can be absorbed into the bias by subtracting that threshold.

Correct predictions at the four corners would require

$$\begin{array}{ll}
(0,0):&b<0,\\
(1,1):&w_1+w_2+b<0,\\
(1,0):&w_1+b\ge0,\\
(0,1):&w_2+b\ge0.
\end{array}$$

We say “both equal-input corners must have negative scores; both different-input corners must have nonnegative scores.” Add the first two inequalities: $w_1+w_2+2b<0$. Add the last two: the same expression must be at least zero. This contradiction rules out **every affine-score-plus-fixed-threshold classifier** on these original inputs. It is a proof about a stated model class, not a failed training run or a claim about every possible neuron activation.

**Construct the missing features.** Two hidden ReLU neurons suffice:

$$h_1=\max(0,x_1-x_2),\qquad h_2=\max(0,x_2-x_1),\qquad y=h_1+h_2.$$

We say “the first feature keeps the positive excess of the first input over the second; the second keeps the positive excess in the other direction; the output adds them.” Their weights are $[1,-1]$ and $[-1,1]$, and both hidden biases are zero. The output weights are $[1,1]$ and its bias is zero. These zeros are chosen parameter values, not an omission of bias from the model. Only one difference can be positive at a time. Thus their sum is $|x_1-x_2|$, the absolute difference. On binary inputs it gives this complete truth table:

| Input $(x_1,x_2)$ | $h_1$ | $h_2$ | Output $y$ | XOR target |
|---|---|---|---|---|
| $(0,0)$ | 0 | 0 | 0 | 0 |
| $(0,1)$ | 0 | 1 | 1 | 1 |
| $(1,0)$ | 1 | 0 | 1 | 1 |
| $(1,1)$ | 0 | 0 | 0 | 0 |

The output is an exact target value on this binary domain. We could turn it into a decision by thresholding at $0.5$. The hidden representation has changed what an affine output map can express, so it does not contradict the impossibility proof for an affine score on the original inputs.

This establishes **representability**: chosen weights implement the desired function. It does not show that a training algorithm will find those weights. Section 3.8 runs a separate, trained NumPy network. The four binary corners exhaust the XOR domain; checking all of them leaves no unseen binary input on which to test generalization. On real inputs, this construction still computes absolute difference, which can exceed one. It is not a probability model just because its binary outputs are zero and one. Section 3.5 explains a probability conversion for classification.

A qualified *universal approximation* result says that a ReLU MLP with a sufficiently wide hidden layer and an affine output can approximate any continuous real-valued function on a compact input domain to arbitrary uniform accuracy. A compact domain here is a closed, bounded region in a finite-dimensional input space; uniform accuracy means bounding the error everywhere in that region. The claim allows the width and weights to depend on the function and error tolerance. It does not promise exact representation, a fixed small width, behavior outside that region, successful training, or generalization from limited data. The explicit XOR construction is the smaller claim we have established here. [NN1 §§1.1–1.3](00_nn_foundations_1_from_neuron_to_deep_mlp.md#perceptron) develops these representation and layer arguments further using its own stated weight orientation.

**Independent practice.** Without copying the worked row, use input $[-2,3]$ with the layer parameters in §3.3 and output parameters above. Find the hidden scores, activations and final output. Then remove only the hidden ReLU and compute the output again. Finally, evaluate the XOR construction at $[0.25,0.75]$ and $[2,0]$. Which domain was the truth table testing?

<details><summary>Explained answers: another network input and the XOR domain</summary>

The hidden scores are $[-1+3+0.25,-2-1.5+1,2+6-1]=[2.25,-2.5,7]$. ReLU gives $[2.25,0,7]$. The final output is $2(2.25)+0+0.5(7)+0.5=8.5$. Without ReLU, the negative hidden score contributes $(-1)(-2.5)=2.5$ instead of zero, so the output becomes $11$. In fact, the collapsed affine map for these parameters is $y=\mathbf{x}[-0.5,3.5]^\top-0.5$; at $[-2,3]$ it also gives $11$.

The XOR features at $[0.25,0.75]$ are $[0,0.5]$, giving $0.5$. At $[2,0]$ they are $[2,0]$, giving $2$. Neither input belongs to the binary domain of the truth table. The latter output also shows directly why this unrestricted construction is not a probability output.

</details>

**Verify the arithmetic [run here].** After attempting the practice, run the deterministic example script from the repository root. It checks the neuron, batch, PyTorch orientation, biased composition, network and XOR calculations. It neither trains nor writes learner artefacts.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/03_affine_examples.py
```

<details><summary>Executed arithmetic output (includes practice answers)</summary>

Output **[run here]** (CPU):

```text
neuron_z_a: [0.25, 0.25]
changed_input_z_a: [-0.75, 0.0]
changed_weight_z_a: [1.0, 1.0]
scalar_composition_x_s_y: [[-1, -1, -7], [0, 1, -1], [2, 5, 11]]
scalar_with_relu_y: [-4.0, -1.0, 11.0]
batch_z: [[0.25, 3.5, -5.0], [1.75, -1.0, 4.0]]
batch_h: [[0.25, 3.5, 0.0], [1.75, 0.0, 4.0]]
shapes_X_W_Z_H_stored_weight: [[2, 2], [2, 3], [2, 3], [2, 3], [3, 2]]
parameters: 9
combined_W: [[-0.5], [3.5]]
combined_b: [-0.5]
without_relu_y: [-5.0, 7.0]
network_y: [-2.5, 6.0]
xor_hidden: [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
xor_y: [0.0, 1.0, 1.0, 0.0]
practice_z: [[2.25, -2.5, 7.0]]
practice_h: [[2.25, 0.0, 7.0]]
practice_y: [8.5]
practice_without_relu_y: [11.0]
real_input_xor_y: [0.5, 2.0]
check1_z_a: [-1.75, 0.0]
check1_changed_weight_z_a: [1.25, 1.25]
```

</details>

The saved output is in the arithmetic receipt (local/historical artifact omitted). These numerical checks verify the examples; the contradiction and substitution above explain why the general claims hold.

## 3.5 The output: logits → softmax → probabilities

For classification (which class is this? which word comes next?), the last layer outputs one score per class, called **logits**. Softmax (Chapter 2.9) turns them into probabilities.

The Transformer's very last step (paper §3.4) is exactly this: a linear layer from 512 numbers to 37,000 scores (one per vocabulary word), then softmax. "Predict the next word" is a 37,000-way classification problem.

## 3.6 Measuring wrongness: the loss

- **Classification:** cross-entropy, $L = -\ln p_\text{correct}$ (Chapter 2.12). Used by the Transformer.
- **Regression** (predicting a number): mean squared error, $L = (\hat y - y)^2$.

The loss is one number summarizing how bad the model is on a batch. Everything in training is about making it smaller.

## 3.7 The training loop (memorize this, it's universal)

```
repeat many times:
    1. FORWARD : take a batch of examples, run them through the network, get predictions
    2. LOSS    : compare predictions with the correct answers → one number
    3. BACKWARD: compute the gradient of the loss w.r.t. every parameter (backpropagation)
    4. UPDATE  : nudge every parameter a little bit downhill (gradient descent)
```

Every model from a 2-weight toy to GPT-4 trains with these four steps. Only the network, data, and update rule differ.

## 3.8 Backpropagation by hand (really, every number)

Backpropagation = **the chain rule (Chapter 2.10), applied from the loss backward through each layer**, reusing intermediate results so it's efficient.

### A tiny network
One input, one hidden ReLU neuron, one output neuron, squared-error loss:

```
x ──(w1, b1)──► z = w1·x + b1 ──ReLU──► h ──(w2, b2)──► ŷ = w2·h + b2 ──► L = (ŷ − t)²
```

Values: $x=2$, target $t=3$, $w_1=0.5$, $b_1=0$, $w_2=1.5$, $b_2=0$.

### Forward pass (left to right)
| quantity | computation | value |
|---|---|---|
| $z$ | $0.5\cdot2 + 0$ | 1.0 |
| $h$ | $\max(0, 1.0)$ | 1.0 |
| $\hat y$ | $1.5\cdot1.0 + 0$ | 1.5 |
| $L$ | $(1.5-3)^2$ | **2.25** |

### Backward pass (right to left), one chain-rule link at a time
We want $\frac{\partial L}{\partial w_1}, \frac{\partial L}{\partial b_1}, \frac{\partial L}{\partial w_2}, \frac{\partial L}{\partial b_2}$.

| step | derivative | why | value |
|---|---|---|---|
| 1 | $\frac{\partial L}{\partial \hat y}$ | $L=(\hat y-t)^2 \Rightarrow 2(\hat y - t)$ | $2(1.5-3) = -3$ |
| 2 | $\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial \hat y}\cdot\frac{\partial\hat y}{\partial w_2}$ | $\hat y = w_2h+b_2 \Rightarrow \frac{\partial \hat y}{\partial w_2}=h$ | $-3\cdot1.0 = \mathbf{-3}$ |
| 3 | $\frac{\partial L}{\partial b_2}$ | $\frac{\partial\hat y}{\partial b_2}=1$ | $-3\cdot1 = \mathbf{-3}$ |
| 4 | $\frac{\partial L}{\partial h}$ | $\frac{\partial\hat y}{\partial h}=w_2$ | $-3\cdot1.5 = -4.5$ |
| 5 | $\frac{\partial L}{\partial z}$ | ReLU slope is 1 since $z>0$ | $-4.5\cdot1 = -4.5$ |
| 6 | $\frac{\partial L}{\partial w_1}$ | $\frac{\partial z}{\partial w_1}=x$ | $-4.5\cdot2 = \mathbf{-9}$ |
| 7 | $\frac{\partial L}{\partial b_1}$ | $\frac{\partial z}{\partial b_1}=1$ | $-4.5\cdot1 = \mathbf{-4.5}$ |

Notice how step 4's result was **reused** in steps 5–7. That reuse is what makes backprop efficient: one backward pass costs about the same as ~2 forward passes, no matter how many parameters.

All gradients are negative, meaning "increasing these parameters would decrease the loss." That makes sense: the prediction 1.5 is too low.

### Update (learning rate $\eta=0.01$)
$w_1 = 0.5 - 0.01(-9) = 0.59$, $b_1 = 0.045$, $w_2 = 1.53$, $b_2 = 0.03$.

### Did it help?
New forward pass: $z=0.59\cdot2+0.045=1.225$, $h=1.225$, $\hat y = 1.53\cdot1.225+0.03 = 1.904$, $L=(1.904-3)^2 = \mathbf{1.20}$. The loss dropped from 2.25 to 1.20 in one step. That is learning.

(These exact numbers were checked against PyTorch's automatic differentiation.)

### Scaling up: the matrix version
For a real layer $Z = XW + \mathbf{b}$, the same chain rule gives these matrix formulas. They appear in `code/00_neural_net_numpy.py`, and you don't need to memorize them:
$$\frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Z}, \qquad \frac{\partial L}{\partial X} = \frac{\partial L}{\partial Z} W^\top, \qquad \frac{\partial L}{\partial \mathbf{b}} = \textstyle\sum_\text{rows}\frac{\partial L}{\partial Z}$$
**Shape trick:** a gradient always has the same shape as the thing it's the gradient of. $W$ is $n\times m$, so $\frac{\partial L}{\partial W}$ must be $n\times m$. $X^\top$ is $n\times B$ and $\frac{\partial L}{\partial Z}$ is $B\times m$, which is the only way to combine them into $n\times m$. Chapter 15 applies these two rules to every layer of a Transformer, with gradient checks.

And one famous shortcut: for softmax followed by cross-entropy,
$$\frac{\partial L}{\partial\,\text{logits}} = \mathbf{p} - \text{onehot}(\text{correct class})$$
For example, with predicted $\mathbf{p}=[0.7,0.2,0.1]$ and correct class 0, the gradient is $[-0.3, 0.2, 0.1]$: "push the correct class's score up, push the others down, in proportion to how wrong they were."

### Run it
```bash
OMP_NUM_THREADS=4 .venv/bin/python code/00_neural_net_numpy.py
```
(Run this from the repository root. `.venv/bin/python` is the repository's own Python environment, created during the README setup (Chapter 4.2 explains environments); plain `python` may not exist on your system. `OMP_NUM_THREADS=4` limits how many CPU cores NumPy uses.)
```
step    0  loss 0.5805  predictions [0 1 1 1]
step  400  loss 0.0028  predictions [0 1 1 0]
...
final probabilities of class 1: [0.001 1.    1.    0.   ]  targets: [0 1 1 0]
gradient check dL/dW1[0,0]: backprop -0.00005178  numerical -0.00005178
```
The last line is a **gradient check**: it nudges one weight by ±0.00001, measures the loss change directly, and compares with backprop. They agree, so the backprop code is right *for this weight at this wiggle size*. A researcher reads that sentence and asks the 🧠 question: one weight and one wiggle is a single observation, so would the agreement survive a different wiggle size, or the other 15 weights? The 🔬 experiment at the end of this chapter is the measurement that answers it, and it also shows how a correct backprop can *appear* to fail a check. In Chapter 4 PyTorch computes all of this automatically.

## 3.9 Training concepts you'll meet in the paper

**Batch / step / epoch.** A *batch* is the group of examples processed together; one *step* = one forward+backward+update on one batch. An *epoch* = one pass over the whole dataset. The paper's batches held ~25,000 source + 25,000 target tokens; the base model trained for 100,000 steps.

[Chapter 0 §0.6](00_foundations_ai_ml_deep_learning.md#06-generalization-knowing-versus-memorizing) first measured memorizing versus generalizing on a CPU.

**Generalization and overfitting.** We care about performance on **new** data, not the training data. A model that memorizes the training set but fails on new data is **overfitting**. We detect it by holding out a **validation set** that's never trained on. If training loss keeps falling while validation loss rises, the model is overfitting. You can watch the gap open in `code/03_train_tiny_gpt.py`: in a default run here (1,000 steps, about 4 minutes on a CPU) training loss fell to 1.73 while validation loss stalled near 2.4–2.5, best 2.419 at step 900, then 2.477 at step 1,000.

**Regularization** = anything that fights overfitting. The paper (§5.4) names two kinds (it says "three types"; Chapter 21 explains the quirk):
- **Dropout:** during training, randomly set a fraction (10% in the paper, $P_\text{drop}=0.1$) of the numbers in a layer's output to zero, and scale the rest up by $1/(1-0.1)$ to compensate. This forces the network not to rely on any single neuron. It's switched **off** at inference time.
- **Label smoothing:** don't demand 100% confidence in the right answer (Chapter 10).

**Initialization.** Weights start as small random numbers. Not zero: if all weights were equal, all neurons would compute the same thing and get the same gradient forever. The scale matters too. Too big and signals explode through the layers; too small and they vanish. Standard recipes (Xavier/Glorot, Kaiming/He) pick the scale so the variance of signals stays about constant from layer to layer. (Chapter 18.8 derives both and measures activation variance through 30 layers.)

**Optimizer.** Plain gradient descent uses the same learning rate everywhere. **Adam** (used by the paper) keeps a running average of each parameter's gradient (*momentum*) and of its squared gradient, and uses them to give each parameter its own adaptive step size. Chapter 10 has the formulas.

## 3.10 Three building blocks the Transformer borrows

These were invented before 2017 and they're essential to making a deep Transformer trainable.

### (a) Embeddings: a lookup table of learned vectors
How does a word become a vector? Give every word in the vocabulary an ID (*cat*=5, *dog*=9, ...) and keep a big matrix $E$ with **one row per word** (shape $V\times d$, e.g. $37000\times512$). The embedding of word 5 is **row 5 of $E$**.

Mathematically, that's the same as multiplying a one-hot vector by $E$: $[0,0,0,0,0,1,0,\dots]\,E = $ row 5. So an embedding layer is just a linear layer whose input happens to be one-hot. In practice it's implemented as a fast lookup. The rows are **parameters**, learned by backprop like any weight: words used in similar contexts drift toward similar vectors.

### (b) Residual (skip) connections: $x + f(x)$
Instead of a layer computing $y = f(x)$, compute $y = x + f(x)$. The layer only needs to learn the **change** to make, and the input passes straight through.

Why it matters: by the chain rule, $\frac{\partial y}{\partial x} = 1 + \frac{\partial f}{\partial x}$. That "1" is a **gradient highway**: the learning signal can flow straight back through dozens of layers without shrinking to nothing. Residual connections (from ResNet, 2015) are what make very deep networks trainable. The Transformer wraps **every** sub-layer in one.

### (c) Layer normalization
As data flows through many layers, the scale of the numbers can drift (some vectors get huge, some tiny), which makes training unstable. **LayerNorm** fixes each vector's scale: for each token's vector $\mathbf{x}$ (512 numbers), compute its mean $\mu$ and standard deviation $\sigma$, then

$$\text{LayerNorm}(\mathbf{x}) = \gamma \odot \frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta$$

So the entries get mean 0 and variance 1, then a learned per-dimension scale $\gamma$ and shift $\beta$ are applied. ($\odot$ means element-wise multiply; $\epsilon$ is a tiny number like $10^{-5}$ to avoid dividing by zero.)

**Worked example:** $\mathbf{x}=[2,4,4,4,5,5,7,9]$, $\mu=5$, $\sigma=2$, so with $\gamma=1,\beta=0$ the output is $[-1.5,-0.5,-0.5,-0.5,0,0,1,2]$.

The paper combines (b) and (c) as $\text{LayerNorm}(x + \text{Sublayer}(x))$ around every sub-layer.

---

### 🔬 Do: an experiment, end to end

**Research move: sweep the measuring instrument, and add a diagnostic that tells two explanations apart.** Here the instrument is the wiggle; its setting is the wiggle size. A disagreement could mean "backprop is wrong" or "the wiggle is too coarse"; the bend-crossing count is the extra measurement that decides between them.

Hypothesis: with a small enough wiggle, wiggling and backprop agree. A big wiggle can disagree for a harmless reason: ReLU has a sharp bend at 0 (§3.1), and a wiggle wide enough to step over a bend measures the average slope of two straight pieces, not the slope at the point. The script first runs the XOR training from §3.8 exactly as written (random seed 0, 2,001 updates) and keeps its printed output. Then, with the trained weights frozen, it wiggles each of the 16 entries of the first weight matrix `W1` by `+eps` and `-eps` (the same two-sided wiggle as §3.8's gradient check) for three wiggle sizes, `eps` = 0.01, 0.0001 and 0.000001, and divides the loss change by `2*eps`. The one thing we change (the *variable*) is the wiggle size; the data, the other weights and the loss stay fixed. Backprop's slope is the reference; the biggest wiggle is the *baseline* we compare against. The script also counts the *probes* (one wiggled weight = one probe) where `+eps` and `-eps` switch some hidden ReLU neuron between "on" (input above 0) and "off". That count separates a real bug in the backprop code from a wiggle that stepped across a bend.

Before running, keep the 🧠 prediction unchanged and write your decision criterion. From the repository root, run on the CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch03_gradient_probe.py --out work/chapters/ch03
```

Reference output **[run here]** (x86 CPU, four threads; full reference mode):

```text
[run here] CPU; chapter 03; mode=reference
epsilon | max_gradient_error | analytic_norm | probes_crossing_ReLU_boundary
0.01 | 0.000166806 | 0.00053983 | 8
0.0001 | 0.000113863 | 0.00053983 | 2
1e-06 | 1.63896e-11 | 0.00053983 | 0
```

Copy this results-table template into your log; add one row per printed arm or seed, including failures:

| arm / seed | metric and units | prediction | measured | interpretation / limitation |
|---|---|---|---|---|
| baseline | | | | |
| intervention / control | | | | |

Each row is one wiggle size. `max_gradient_error` is the biggest difference between wiggled and backprop slopes over all 16 weights; `analytic_norm` is the overall size of backprop's slopes (for scale); the last column counts probes that crossed a ReLU bend. Read the error and the crossing count together. At which wiggle size does no probe cross a bend? Why would it be too early to call backprop wrong after seeing only the first row? Checking one weight would be weaker evidence than checking all 16. The metric is `max_gradient_error` (a slope difference, in loss units per unit of weight), read against `analytic_norm` for scale. Nothing is resampled, so there is no seed spread: the variation you are reading is across the 16 probes and the three wiggle sizes, and the threshold you write down before running (for example, "below `1e-8` with zero crossings counts as agreement") is the decision rule. What would change your mind: a large error that stays even when no probe crosses a bend, across several sensible wiggle sizes. That would mean the backprop code is wrong.

**What this does not show.** It checks one weight matrix (`W1`), after training, on four XOR inputs. It says nothing about `W2`, about the slopes early in training, or about whether the network *generalizes*; a correct slope only guarantees that the updates go downhill on the training loss.

### 🛠 Build: the artefact

Keep a gradient-audit table, the original XOR transcript, and an explanation of the failed large-step checks under `work/chapters/ch03/`. The driver saves `results.json`, `results.md`, `raw.txt` and `metadata.json` (command, environment and source hashes). Add your `log.md`, `abstract.md` and recorded explanation. The author's reference run is in `runs/research/reference/ch03/`; compare with it, do not copy it. Index the item in `work/chapters/README.md` for Chapter 50.

**Done when** this prints `ok`: your own run passes the chapter's checks (all three wiggle sizes are there, and at the smallest one the biggest disagreement is below `1e-8` with no probe crossing a bend), you have written `abstract.md`, and your `log.md` holds your scored prediction (the last `grep` rejects the unedited template line). The command cannot read your explanation of the failed checks at the two larger wiggles; check that yourself.

```bash
.venv/bin/python -c "import json; r=json.load(open('work/chapters/ch03/results.json'))['rows']; s=min(r); assert len(r) == 3 and s[1] < 1e-8 and s[3] == 0" \
  && test -s work/chapters/ch03/abstract.md \
  && grep -E "^Prediction score: *(hit|near|miss)" work/chapters/ch03/log.md | grep -vq "hit / near" && echo ok
```

### 🗣 Speak: explain it out loud

**1. The 2-minute "how I know backprop is right" script.** Fill it in, record it (a phone memo is fine), listen once, and cross out any sentence your own numbers do not support.

- *Claim (20 s):* "Backprop and wiggling agree on every first-layer slope once the wiggle is small enough: the biggest disagreement fell to ____ at a wiggle of ____."
- *Why (40 s):* "Wiggling measures the slope of the straight line between the points at `-eps` and `+eps`. ReLU has a bend at 0. If the two points land on opposite sides of a bend, ____."
- *Evidence (40 s):* "At wiggle sizes 0.01, 0.0001 and 0.000001 the biggest disagreement was ____, ____ and ____, and the number of probes that crossed a bend was ____, ____ and ____."
- *Caveat (20 s):* "I checked one weight matrix at one moment of training, so this does not show ____." Close with one sentence on what you would test next.

**2. Whiteboard, from memory:** draw a ReLU bend and a wiggle that straddles it: the points at `-eps` and `+eps` and the straight line between them; explain why that line's slope need not equal the slope on either side of the bend. Repeat tomorrow and a week later; keep the prompt and your corrected answer, which `code/research/anki_export.py` turns into flashcards (Chapter 38).

**3. Abstract (150 words, paper voice).** Write your own about your 🔬 result first, using your numbers. Then compare with this reference version:

> We check the first-layer slopes of the chapter's NumPy XOR network after its seeded training run. For each first-layer weight, we compare hand-written backprop's slope with the slope measured by wiggling that weight by +eps and -eps, other weights fixed. The biggest disagreements were 0.000166806, 0.000113863 and 1.63896e-11 at wiggle sizes 0.01, 0.0001 and 0.000001. The numbers of probes whose wiggle crossed a ReLU bend were eight, two and zero. The overall size (length) of backprop's slopes was 0.00053983 throughout. Agreement at the smallest wiggle supports the backprop code at these trained weights; the larger disagreements come with wiggles that step across a bend. So a failed wiggle check can come from the wiggle's size, not only from wrong calculus. We did not check every weight or training moment; repeating the check at the start of training and on the second layer would, before trusting a falling loss.

**4. The senior researcher's follow-up question.** After your 2 minutes, expect: *"Your biggest wiggle disagreed with backprop. If you had only run that one size, how would you have known whether to fix the backprop code or the check?"* Answer aloud before reading on. *(A good answer says that one failed check cannot tell the two apart; that the deciding evidence is a second measurement that only one explanation predicts, here the bend-crossing count falling to zero exactly when the error collapses; and that a real bug would leave a large error at every wiggle size, with or without crossings.)*

**5. More research-discussion questions** (answer aloud, then read the model answer).

- *"Why not always use the smallest wiggle the computer can store?"* *(The loss change becomes so small that rounding eats it when you subtract one loss from the other; smaller is not always better.)*
- *"Does checking every entry of W1 prove the whole network right?"* *(No. It checks this one matrix at one moment in training. Check the other weights and other inputs too, and look at wiggles near a bend separately.)*

### 📓 Act: the researcher's log

Create `work/chapters/ch03/log.md` with this entry (the fields of [`research_log_template.md`](../code/research/research_log_template.md), the same in every chapter):

```text
# Research log entry: Chapter 3, neural networks from zero
Date (include timezone):
Question:    If the wiggle shrinks from 0.01 to 0.000001, does the biggest disagreement between wiggling and backprop get smaller, bigger or stay the same?
Prediction:  (🧠, written before reading on) smaller / bigger / same: __
Setup:       code/research/experiments/ch03_gradient_probe.py --out work/chapters/ch03; CPU, OMP_NUM_THREADS=4; XOR training with seed 0
Result:      biggest disagreement at 0.01 / 0.0001 / 0.000001: __, __, __ (reference run: 0.000166806, 0.000113863, 1.63896e-11; bend crossings 8, 2, 0); results.md, raw.txt
Interpretation (what you saw, kept separate from why you think it happened):
Surprise:    the number I got most wrong, and why I think I got it wrong
Prediction score: hit / near / miss
Decision:    continue / revise / stop, and why
Next:        one experiment that would tell two explanations apart, and how many minutes it would take
Critique received:
My response (agree / disagree, with evidence / next step):
```

**Score the prediction** before you plan the next experiment, and do not change what counts as success after seeing the output: "hit" if you said *smaller*, "near" if you said smaller but a number you added was well off, "miss" for bigger or the same. Over months, the pattern of your misses is the log's most useful content. Add the whiteboard task to your flashcards and look back at this prediction in your monthly review ([`MENTOR.md`](../MENTOR.md)).

**Open questions this chapter leaves** (pick one for "Next"):

- How do you check the slopes of a whole Transformer, attention and LayerNorm included? ([Chapter 15](15_backprop_by_hand.md))
- How do the starting weights change how big the slopes are? ([Chapter 18](18_optimization_deep_dive.md))

**Submit for critique.** Fill [`critique_prompt.md`](../code/research/critique_prompt.md) with your log entry, abstract, results table and raw output, and paste it into Claude Code or Codex together with [`rubric.md`](../code/research/rubric.md). The rubric scores five things: how exactly your claim is stated, whether the experiment could have shown you were wrong, whether the numbers support what you say, how clearly you wrote it, and how good your next step is. One command fills the prompt:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch03/log.md ABSTRACT=work/chapters/ch03/abstract.md \
  RESULTS=work/chapters/ch03/results.md RAW=work/chapters/ch03/raw.txt > work/chapters/ch03/critique_prompt.txt
```

`critique_prompt.txt` is exactly what you paste; any slot you left unfilled stays visible as `{{SLOT}}` and is named on the terminal. Read the critique, wait at least an hour, then fill in the log's last two lines: the critique (with the model and date) under "Critique received", and three lines under "My response": **agree** / **disagree, with evidence** / **next step**.

## ✅ Check yourself

Write your reasoning before opening the answers. The first two checks change the examples from the text.

1. A ReLU neuron receives $[-2,1]$, has weights $[0.5,-1]$ and bias $0.25$. Find its preactivation and output. Then change only the first weight to $-1$. Recalculate and explain which quantities are data, parameters and a fixed rule.
2. Using §3.3's $W$ and bias as $W_1,\mathbf{b}_1$, and §3.4's output parameters as $W_2,b_2$, derive the combined weight and bias when the hidden ReLU is removed. Check input $[2,-1]$ using both paths. Why does inserting ReLU change that output? What restriction would an intermediate width of one impose on a map from two inputs to two outputs?
3. What are the four steps of the training loop? *(forward, loss, backward, update)*
4. In the hand example, why was $\frac{\partial L}{\partial w_1}$ twice $\frac{\partial L}{\partial b_1}$? *(Because $\frac{\partial z}{\partial w_1}=x=2$ while $\frac{\partial z}{\partial b_1}=1$)*
5. An embedding table is $V\times d$. What is the embedding of word ID 7? *(row 7)*
6. Why does $y = x + f(x)$ help deep networks train? *(gradient gets a direct "+1" path backward)*
7. LayerNorm of $[1,1,1,1]$? *(all zeros (then $+\beta$). The std is 0, which is why $\epsilon$ is needed.)*
8. When is dropout active? *(training only)*

<details><summary>Explained answers to checks 1 and 2</summary>

**Check 1.** The preactivation is $0.5(-2)+(-1)(1)+0.25=-1.75$, so the output is zero. After the weight change it is $(-1)(-2)+(-1)(1)+0.25=1.25$, which ReLU passes through. The input coordinates are data; the weights and bias are parameters; ReLU is the fixed rule here. A zero activation does not imply zero preactivation.

**Check 2.** Multiplying the weight matrices gives $W_1W_2=[-0.5,3.5]^\top$, with shape $2\times1$. The combined bias is $0.25(2)+1(-1)+(-1)(0.5)+0.5=-0.5$. The combined map gives $2(-0.5)+(-1)(3.5)-0.5=-5$. The two-stage affine path first gives $[0.25,3.5,-5]$, then $2(0.25)-3.5+0.5(-5)+0.5=-5$. With ReLU, the third hidden coordinate becomes zero, removing its $-2.5$ contribution, so the output is $-2.5$. A width-one intermediate representation limits the product's rank to at most one. It cannot represent a two-dimensional identity map, which must preserve two independent directions. A bias cannot repair that lost direction.

</details>

**Sources.**

All URLs were opened on 2026-12-08. Statements about "the paper" were checked against `paper/attention_is_all_you_need.txt` (arXiv 1706.03762v7). The worked numbers and the `[run here]` outputs are this repository's own records. The claim-by-claim table is in `runs/review_20261208/cite-a/sources_checked_03_neural_networks.md` (local/historical artifact omitted).

**Primary sources**

- **[1]** Vaswani et al., "Attention Is All You Need", NIPS 2017, <https://arxiv.org/abs/1706.03762> (v7). §3.1: a residual connection around each sub-layer, followed by layer normalization (§3.10). §3.3, equation 2: affine map, ReLU, affine map (§3.1, §3.3). §5.1 and §5.2: batches of about 25,000 source and 25,000 target tokens, 100,000 steps for the base model (§3.9). §5.3: Adam. §5.4: dropout and label smoothing (§3.9). Accessed 2026-12-08.
- **[2]** *PyTorch 2.15 documentation*, PyTorch Foundation. [`torch.nn.Linear`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html): $y = xA^\top + b$, weight "of shape (out_features, in_features)" (§3.3). [`torch.nn.LayerNorm`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html): the default `eps` is 1e-5; the scale starts at 1 and the shift at 0 (§3.10). [`torch.nn.Module`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html): `eval()` changes the behaviour of "certain modules" such as dropout (§3.9). Accessed 2026-12-08.
- **[3]** Hendrycks and Gimpel, "Gaussian Error Linear Units (GELUs)", 2016, <https://arxiv.org/abs/1606.08415>: "The GELU activation function is $x\Phi(x)$" (§3.1). Its use: Devlin et al., "BERT", <https://arxiv.org/abs/1810.04805> ("We use a gelu activation"); OpenAI's GPT-2 code, <https://github.com/openai/gpt-2/blob/master/src/model.py> (`gelu` in `mlp`). Accessed 2026-12-08.
- **[4]** Kaplan et al., "Scaling Laws for Neural Language Models", 2020, <https://arxiv.org/abs/2001.08361>, §2.1: the backward pass is "approximately twice the compute as the forwards pass" (§3.8). Accessed 2026-12-08.
- **[5]** Glorot and Bengio, "Understanding the difficulty of training deep feedforward neural networks", AISTATS 2010, PMLR 9:249–256, <https://proceedings.mlr.press/v9/glorot10a.html>; He, Zhang, Ren and Sun, "Delving Deep into Rectifiers", 2015, <https://arxiv.org/abs/1502.01852>. The two initialization recipes (§3.9). Accessed 2026-12-08.
- **[6]** Kingma and Ba, "Adam: A Method for Stochastic Optimization", 2014, <https://arxiv.org/abs/1412.6980> (§3.9); He, Zhang, Ren and Sun, "Deep Residual Learning for Image Recognition", 2015, <https://arxiv.org/abs/1512.03385> (§3.10); Ba, Kiros and Hinton, "Layer Normalization", 2016, <https://arxiv.org/abs/1607.06450> (§3.10). For these three, the title and first-submission date were confirmed from the arXiv record; the paper text was not read today. Accessed 2026-12-08.

**Secondary sources to expand with**

- Goodfellow, Bengio and Courville, *Deep Learning*, MIT Press, 2016, <https://www.deeplearningbook.org/>: chapter 6 (deep feedforward networks, back-propagation) and chapter 8 (optimization, initialization).
- Jurafsky and Martin, *Speech and Language Processing*, 3rd edition draft, <https://web.stanford.edu/~jurafsky/slp3/>: the chapter "Neural Networks".
- Chapter 15 (backprop by hand) and Chapter 18.8 (initialization) of this book.

**Unverified claims**

- GELU in GPT-3 (§3.1 table): confirmed for BERT and for the GPT-2 code, not looked up for GPT-3 today.
- "Every model from a 2-weight toy to GPT-4 trains with these four steps" (§3.7): GPT-4's training procedure is not published in detail; read this as a statement about gradient-based training in general.
- The descriptions of Adam, ResNet and layer normalization (§3.9, §3.10) follow the standard accounts; the three papers were confirmed by title and date only.
- This section uses a bold label and not a `## Sources` heading because `code/test_ch03_affine_examples.py` pins this lesson's list of headings.

Next: [Chapter 4: Coding from zero: terminal, Python, NumPy, PyTorch →](04_coding_from_zero.md)
