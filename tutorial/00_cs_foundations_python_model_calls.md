# Python execution to PyTorch model calls

> **Level:** 101. Read alongside Chapter 4 §§4.3 and 4.7.
> **Goal:** Follow a value into a function and back. Explain why `TinyNet()` constructs persistent layers, while `model(X)` uses those layers on new data.
> **Code:** [standard-library examples](../code/04_python_execution.py), [CPU TinyNet trace](../code/04_model_calls.py), and [regression checks](../code/test_python_model_calls.py). · notebook: [notebooks/nb00k_python_model_calls.ipynb](../notebooks/nb00k_python_model_calls.ipynb)
> **Time:** Work at the pace needed to reconstruct each trace from memory (my estimate: several short sittings).

You can recognize every line of a model and still lose track of which line executes next. This bridge teaches one distinction: a definition describes work; a call performs work with particular objects. We will follow execution across ordinary functions, methods, and a PyTorch model. The model's mathematical ingredients come from [Chapter 3](03_neural_networks_from_zero.md). This bridge explains how Python connects them.

Before you start, you should be able to trace an assignment, read a function definition, and identify an instance attribute. If one of those is unfamiliar, use [031: values and names](../prereq/lessons/04_python/031_values_names_and_types.md), [034: functions, scope and contracts](../prereq/lessons/04_python/034_functions_scope_and_contracts.md), and [060: classes, methods and object contracts](../prereq/lessons/07_scientific_python/060_classes_methods_and_object_contracts.md). Those lessons teach the wider Python curriculum. Here we connect their ideas to the exact model pattern in Chapter 4. For the tensor example, first read Chapter 4 §§4.5–4.6: create a floating-point tensor, read its shape, and distinguish a forward calculation from a gradient calculation. Use the repository environment from Chapter 4 §4.2; no GPU is needed.

## B.1 A call makes a local execution context

Consider `result = scale(x + 1, factor=10)`. Read it aloud: “evaluate x plus one, call scale with that value and factor ten, then bind result to the returned value.” A **parameter** is a name in a function definition. An **argument** is an object supplied by a call. A **local name** belongs to a particular execution of that function. The caller is the code that made the call.

The `def` statement creates a function object and binds the name `scale` to it. It does not run the indented body. When the call runs, Python evaluates its argument expressions, binds the parameters in a fresh local context, and begins the body. A `return` ends that execution and supplies its value to the caller. The caller then continues where it paused.

Predict both printed lines before running. Save this complete standard-library example in a scratch file of your own, or use the companion command below.

```python
def scale(x, factor=2):
    product = x * factor
    return product

x = 3
result = scale(x + 1, factor=10)
print("caller:", x, result)
print("default:", scale(x))
```

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/04_python_execution.py function
```

Observed output:

```text
caller: 3 40
default: 6
```

Trace the first call without skipping the right-hand side:

| Execution point | Caller names | Names in this call | Reason |
|---|---|---|---|
| Before the call | `x` refers to 3 | No call yet | The caller completed its assignment. |
| Evaluate arguments | `x` still refers to 3 | No call yet | `x + 1` evaluates to 4; it does not assign to x. |
| Enter scale | `x` still refers to 3 | `x` refers to 4; `factor` refers to 10 | The call binds local parameters. |
| Multiply | Caller is paused | `product` refers to 40 | Multiplication uses the local parameters. |
| Return | `result` now refers to 40 | This call has ended | Assignment waits for the call's value. |

The two names spelled `x` belong to different contexts. A spelling does not identify one global box. The next call `scale(x)` uses the caller's unchanged 3 and the default factor 2. It makes another local context and returns 6. Nothing retains `product` as an attribute of scale. Names in a completed call are no longer accessible through that call; objects can survive if another reference retains them.

> **Mental model:** Draw a caller sheet and a new sheet for each function call. Draw arrows from the names on each sheet to objects. Transfer control into the body, then transfer the returned reference back. The sheets keep names separate; they do not automatically copy the objects.

For this example, the intended domain is ordinary numeric inputs. Python permits other operations for other types: `scale("a", 2)` repeats text. A successful call alone does not prove that it satisfies a numeric application. [034](../prereq/lessons/04_python/034_functions_scope_and_contracts.md) develops explicit input and output contracts.

## B.2 Separate rebinding from mutation

Passing an argument does not automatically copy it. If a caller and a parameter refer to the same mutable object, the function can change that object's contents. **Mutation** changes an object. **Rebinding** changes which object a name refers to. A list supports mutation; an integer does not. Do not conclude from the unchanged caller x above that functions cannot affect caller-visible data.

Predict the caller's list and the returned list separately:

```python
def append_then_rebind(items):
    items.append(9)
    items = [0]
    return items

values = [1, 2]
returned = append_then_rebind(values)
print("caller list:", values)
print("returned list:", returned)
print("same object:", values is returned)
```

[run here]:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/04_python_execution.py alias
```

Observed output:

```text
caller list: [1, 2, 9]
returned list: [0]
same object: False
```

On entry, `items` and `values` both refer to the original list. `append` modifies that list, so the caller sees the added element. Then `[0]` creates a different list, and `items = [0]` redirects only the local name. The caller's `values` still refers to the original list. Returning `items` lets `returned` refer to the new list. The `is` test asks whether the references identify the same object, rather than whether their contents compare equal.

This boundary case matters for tensors too. A call does not promise an input copy. The TinyNet below does not modify its input in place; its operations produce results. Other functions can mutate their inputs. Read the operations and their contracts before assuming ownership.

## B.3 Construction creates state; a method can use or change it

A **class** describes a kind of object. An **instance** is one particular object of that class. An **attribute** is a named value accessed through an object, as in `c.value`. A **method** is a function accessed through a class or instance. For our ordinary instance methods, looking up `c.add` produces a bound method: it remembers c as its receiver. Calling it supplies that instance as the first argument.

```python
class Counter:
    def __init__(self, start):
        self.value = start

    def add(self, n):
        updated = self.value + n
        self.value = updated
        return updated

c = Counter(5)
other = Counter(100)
first = c.add(3)
second = c.add(-2)
print("returns:", first, second)
print("stored:", c.value, other.value)
print("local stored:", hasattr(c, "updated"))
```

[run here]:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/04_python_execution.py counter
```

Observed output:

```text
returns: 8 6
stored: 6 100
local stored: False
```

`class Counter:` executes a class definition. It creates the class and its method definitions; it does not yet construct c. For this ordinary class, `Counter(5)` allocates an instance and calls `__init__` to initialize it. The initializer receives the new instance as `self` and 5 as `start`. It stores the reference in the instance's `value` attribute. The class call returns the initialized instance; the caller binds c to it. **`__init__` does not return the instance.** Here its body ends without a return statement, so it returns `None`. Returning an instance from `__init__` would violate Python's initializer contract.

`self` is the conventional first parameter name, not a Python keyword. Python supplies the receiver because of method binding, not because of that spelling. For this class, `c.add(3)` does the work of `Counter.add(c, 3)`. The receiver c becomes the local self, and 3 becomes the local n. Read `self.value` as “the value attribute of this receiver.”

The first method call reads 5, adds 3, and binds local `updated` to 8. Assignment to `self.value` stores 8 on c. Returning `updated` gives the caller 8, which it binds to first. The second call reads the stored 8, adds −2, stores 6, and returns 6. The earlier integer result named first remains 8. It is not a live view of c's changing attribute. The independent instance other still stores 100.

`updated` is a method-local name; `self.value` is an instance attribute. The function does not store `updated` on the instance merely because it computed it there. `hasattr(c, "updated")` tests whether that attribute exists and reports False. It says nothing about whether the returned object survives: first and second retain their results.

> **Mental model:** Keep the instance on a persistent sheet. Each method call gets a temporary local sheet whose self arrow points to that instance. Attribute assignment changes the persistent sheet. Local assignment changes the call's sheet. An independent instance gets its own persistent sheet.

This particular method deliberately changes state. Methods can also read state and return a result without changing it. That is the design of TinyNet's forward calculation below. Constructors and methods do not automatically enforce independent ownership for mutable attributes; [060](../prereq/lessons/07_scientific_python/060_classes_methods_and_object_contracts.md) explains shared class attributes and other ownership traps.

## B.4 Trace TinyNet construction before giving it data

We now keep the same definition/call distinction but change the type of the persistent state. A **layer** is a reusable computation with stored parameters. A **parameter** in PyTorch is a tensor registered for model operations such as optimization. It has a different meaning from a Python function parameter. `nn.Linear(2, hidden)` constructs a layer whose input has two features and whose output has hidden features. Its stored weight has shape `(hidden, 2)` and its bias has shape `(hidden,)`.

TinyNet inherits from `nn.Module`, PyTorch's base class for models and layers. **Inheritance** lets a class use behavior supplied by a base class. `super().__init__()` invokes the inherited initializer. It sets up Module's internal state so subsequent layer attributes can be registered. Registration lets `parameters()` and `state_dict()` find state inside those layers.

The complete CPU example below uses the same TinyNet definition as Chapter 4, but chooses `hidden=2` and sets explicit weights so you can check the calculation by hand. The default hidden width remains 8. These hand-set values illustrate execution; they are not the result of learning XOR. The companion file defines its own TinyNet and has a main guard. It does not import `00_neural_net_torch.py`, which runs training at import time.

Read the class definition and stop before the input assignment. Explain what `TinyNet(hidden=2)` has done, and why neither `forward` nor a data prediction has run yet. Then predict the printed outputs before executing the example.

```python
import torch
from torch import nn

class TinyNet(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.layer1 = nn.Linear(2, hidden)  # weight (hidden, 2), bias (hidden,)
        self.layer2 = nn.Linear(hidden, 2)  # weight (2, hidden), bias (2,)

    def forward(self, x):  # x: (B, 2)
        h = torch.relu(self.layer1(x))  # (B, hidden)
        return self.layer2(h)  # (B, 2)

torch.manual_seed(0)
model = TinyNet(hidden=2)
with torch.no_grad():
    model.layer1.weight.copy_(torch.tensor([[1., 2.], [-1., 1.]]))  # (2, 2)
    model.layer1.bias.copy_(torch.tensor([0., -1.]))  # (2,)
    model.layer2.weight.copy_(torch.tensor([[1., -1.], [2., 1.]]))  # (2, 2)
    model.layer2.bias.copy_(torch.tensor([1., 0.]))  # (2,)

X = torch.tensor([[0., 1.], [1., 0.]])  # (B=2, 2)
with torch.no_grad():
    logits = model(X)  # (B=2, 2)
print("logits:", logits.tolist())
```

Observed output **[run here]**:

```text
logits: [[3.0, 4.0], [2.0, 2.0]]
```

At construction, the hidden argument selects layer sizes. It is a local name in `__init__`, not automatically a `model.hidden` attribute. `nn.Linear` creates and initializes weight and bias tensors. Assignment to `self.layer1` registers the first layer on the new instance; assignment to `self.layer2` registers the second. These objects survive the initializer because the model retains them. No input tensor is needed to construct this fixed-size model. Once construction finishes, model refers to that instance. A second class call would construct another instance.

The `copy_` operations replace parameter values with the small example values. They are explicit state changes during setup. We use `torch.no_grad()` so these copies do not record gradient operations. Neither `no_grad()` nor `eval()` freezes objects against explicit mutation. Later prediction calls perform no such assignment to the parameters.

## B.5 Trace model(X) through the stored layers

Python first looks up the existing model instance and the existing tensor X. Then it calls that instance. TinyNet has no `__call__` definition of its own. `nn.Module` supplies the inherited call behavior, which invokes the subclass's `forward` and handles registered hooks. A **hook** is a function registered to run at a specified point around a module's computation. You do not need hooks to use a model; the companion uses them to make the execution order visible. Use `model(X)` normally. Calling `forward` directly bypasses Module's call handling, including its hooks. This distinction follows the [Module forward contract](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Module.html#torch.nn.Module.forward) **[from docs]**.

On entry to forward, local self refers to the existing model and local x refers to X. Read the first body line from the inside outward: call the already stored layer1 on x; apply ReLU to that result; bind h to the resulting tensor. The layer is itself a Module, so calling it also uses Module's call behavior. Linear computes `x @ weight.T + bias`; it does not construct a replacement weight. ReLU replaces negative entries by zero and leaves nonnegative entries unchanged. h is a new local name, not a saved `self.h` attribute. The next line calls the stored layer2 on h and returns its result. The caller binds that returned tensor to logits.

The **batch** is the collection of rows processed together. Each row here has two features. **Logits** are raw scores for the two output classes, not probabilities. The call preserves the number of rows while changing their feature values.

For the first row `(0, 1)`, the first layer's first output is `0*1 + 1*2 + 0 = 2`. Its second output is `0*(-1) + 1*1 - 1 = 0`. ReLU leaves `(2, 0)`. The second layer then gives `2*1 + 0*(-1) + 1 = 3` and `2*2 + 0*1 + 0 = 4`.

For the second row `(1, 0)`, layer1 gives `(1, -2)`. ReLU gives `(1, 0)`, which layer2 maps to `(2, 2)`. Both rows use the same weights and biases. We have checked a numerical case, not proved a model's classification quality.

Run the instrumented version **[run here]**. It records the intermediate tensors and entry/exit order, then uses a changed input and repeats the original call:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/04_model_calls.py trace
```

Observed output:

```text
state keys: ['layer1.weight', 'layer1.bias', 'layer2.weight', 'layer2.bias']
parameter shapes: [(2, 2), (2,), (2, 2), (2,)]
layer1: [[2.0, 0.0], [1.0, -2.0]]
relu: [[2.0, 0.0], [1.0, 0.0]]
logits: [[3.0, 4.0], [2.0, 2.0]]
call order: enter TinyNet -> enter Linear -> leave Linear -> enter Linear -> leave Linear -> leave TinyNet
changed input: [[7.0, 12.0]]
repeat equal: True
same layers: True
state unchanged: True
local h stored: False
```

The changed input is one row `(2, 2)`. Layer1 gives `(6, -1)`; ReLU gives `(6, 0)`; layer2 returns `(7, 12)`. The original input then produces its original output again. The script compares both layer identities and every stored parameter value across these calls. Local computation repeats; construction does not. Recreating a Linear layer inside forward would instead construct new parameters on each call and lose this lifecycle. Keep these layers in `__init__`.

`state_dict()` returns a mapping of names to parameter and persistent buffer tensors. A **buffer** is registered tensor state outside the parameter list, such as a running statistic. This TinyNet has no such buffers. `state_dict()` does not write a file. Its entries share storage with model state, so the script clones the entries to obtain an independent before-call snapshot. The [state_dict contract](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Module.html#torch.nn.Module.state_dict) specifies this sharing **[from docs]**. File saving is a separate operation, taught later with checkpoints.

The ordinary prediction calls here do not update weights. Chapter 4 §4.8 changes them explicitly with an optimizer step after gradient calculation. Our result does not mean every possible forward method is free of state changes. A method can explicitly assign attributes, a hook can alter behavior, and other layer types can update buffers in training mode. This TinyNet contains only Linear layers and ReLU; its forward has no parameter mutation and no stochastic operation. The unchanged-state check establishes that fact for the executed calls.

## B.6 Reconstruct the execution on changed inputs

Try these in your own notes and code before opening the solutions. Start from an empty file for the reconstruction tasks. Keep your work under `work/day0/cs_foundations_python_model_calls/`; agents supply examples but do not write your work.

1. **Guided function transfer:** Change the caller's x to −2 and the explicit factor to 3 in B.1. Trace argument evaluation, local x, product, return, and the default call. Explain why the caller's x keeps its value.
2. **Independent state reconstruction:** Write a Counter from memory that stores value and returns its updated value from add. Construct instances starting at 10 and −4. Add −3 and then 2 to the first; add 5 to the second. Predict every return and both final attributes. Mark which names belong to one call and which attributes survive it. Repeat the list experiment with an initially empty list; explain both results without using “the function gets a copy.”
3. **Tensor input transfer:** Keep the worked weights. Use rows `(-1, 2)`, `(0, 0)`, and `(3, -2)`. Calculate each first-layer pair, ReLU pair, and final pair on paper. Then reconstruct TinyNet and the setup in a blank file. Call the instance and compare each entry. Explain why a negative input feature does not always yield a zero hidden feature.
4. **Change the state deliberately:** Starting with the same setup and the three rows above, add `(2, -1)` to layer2's bias under `no_grad()`. Predict each output. Explain why this changes predictions while merely calling the original model does not. State which stored object changed.
5. **Width and failure transfer:** Construct `TinyNet(hidden=3)` with its ordinary initialization. Predict each parameter shape and the output shape on the same three rows. Do not predict its numeric logits from the hand-set weights: those belong to a different width. Try a `(1, 3)` input on the hidden=2 model. Explain which layer rejects it and why changing batch size alone did not cause that failure.

<details>
<summary>Explained solutions — open after an independent attempt</summary>

1. The caller still holds −2. Its `x + 1` argument evaluates to −1. The first call binds local x to −1 and factor to 3, producing −3. The default call uses the caller's −2 and default factor 2, producing −4. Returning a result does not reassign the caller's x.
2. Use the Counter definition in B.3 after trying your own. The first instance returns 7 and then 9, and retains 9. The second returns and retains 1. The two calls on the first receiver use fresh local n and updated names but read the same persistent value attribute. With an empty list, append modifies the original list to `[9]`; local rebinding returns the separate `[0]` list.
3. First-layer pairs are `(3, 2)`, `(0, -1)`, and `(-1, -6)`. ReLU gives `(3, 2)`, `(0, 0)`, and `(0, 0)`. Layer2 gives `(2, 8)`, `(1, 0)`, and `(1, 0)`. Negative input features enter weighted sums before ReLU; ReLU examines the sums, not the signs of the original features.
4. Layer2's bias changes from `(1, 0)` to `(3, -1)`. It adds the change to every row, so outputs become `(4, 7)`, `(3, -1)`, and `(3, -1)`. This is an explicit in-place parameter mutation; no optimizer or learning ran. `no_grad()` suppresses gradient recording, not writes.
5. Shapes become `(3, 2)`, `(3,)`, `(2, 3)`, and `(2,)`. Hidden width changes the intermediate representation; output width stays two. On the three valid rows the output has shape `(3, 2)`. A `(1, 3)` input supplies three features to layer1, whose weight expects two. The matrix multiplication is invalid. Batch size one is allowed; feature width three is the violated contract.

Run these solution checks **[run here]** only after recording your predictions:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/04_python_execution.py solutions
OMP_NUM_THREADS=4 .venv/bin/python code/04_model_calls.py solutions
```

Observed output:

```text
function transfer: -3 -4
counter transfer: 7 9 1
final state: 9 1
alias transfer: [9] [0]
input transfer: [[2.0, 8.0], [1.0, 0.0], [1.0, 0.0]]
bias transfer: [[4.0, 7.0], [3.0, -1.0], [3.0, -1.0]]
width transfer: [(3, 2), (3,), (2, 3), (2,)]
width output shape: (3, 2)
wrong feature width: rejected
```

Matching output tests arithmetic and execution on these inputs. An independent reconstruction also requires you to explain the receiver, local names, persistent layers, and the input contract. Do not count running the supplied solution file as reconstructing it.

</details>

### 🔬 Do: change the input while holding state fixed

**Research move: controlled input intervention.** Hypothesis: this TinyNet recomputes outputs from the supplied input using persistent layers, with no weight update. Before running, write a prediction in your log: if you change only X from the worked batch to `(2, 2)` and then restore the batch, what should happen to the outputs, the layer identities, and each stored parameter?

Use the trace command in B.5. It changes the input, compares against cloned state, and repeats the baseline. Record your own output under `work/day0/cs_foundations_python_model_calls/`. Your metric is the returned entries and exact equality of every state tensor, rather than a rounded parameter sum. Record the layer identity check separately. The controls are fixed weights, CPU execution, the same model instance, and no optimizer. Random initialization uses seed 0, then explicit values replace it. There is no stochastic operation in the measured forward calls; other weights or decimal inputs can introduce rounding differences. These small integer-valued operations yield exact comparisons in this run. State your expected equality criterion before executing.

[run here], to check the supplied implementation and the transfer calculations:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/test_python_model_calls.py -q -p no:cacheprovider
```

| Input condition | Predicted output | Observed output | Same layers? | Every parameter equal to baseline? |
|---|---|---|---|---|
| Original batch | | | | |
| Changed input | | | | |
| Original batch again | | | | |

What would change your mind: a changed parameter entry without an explicit update, a replacement layer object, or a different repeated baseline output under these controls. Inspect the code path and hooks if one occurs. **What this does not show:** classification quality, training behavior, every possible Module's state policy, or GPU numerical behavior. The examples isolate execution and state lifetime.

### 📓 Act: explain the lifetime in your log

In `work/day0/cs_foundations_python_model_calls/log.md`, record Date, Question, Prediction, Setup, Result, Interpretation, Surprise, Prediction score, Decision, and Next. Score the prediction as hit if your output and state predictions both agree, near if only one agrees, and miss if neither agrees. Retain the original prediction. Include your own call trace and the changed-input reconstruction, not just the supplied printout. Submit your reasoning and raw output with [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md). Ask the mentor to locate the first wrong execution step.

Open questions: How does the gradient graph retain intermediate objects after local names disappear? Continue with [Chapter 4 §4.6 and Chapter 15](15_backprop_by_hand.md). What explicit operation changes parameters after a prediction? Continue with [Chapter 4 §4.8](04_coding_from_zero.md). How do input ownership and shared attributes alter an object's contract? Return to [060](../prereq/lessons/07_scientific_python/060_classes_methods_and_object_contracts.md).

## ✅ Check yourself

Before continuing, explain without looking at the source:

1. Which body runs during `TinyNet()` and which during `model(X)`? Where do the two layer instances live between calls?
2. Why can local self refer to a persistent object? Why does a local h not imply a model.h attribute?
3. Why did appending affect the caller's list while rebinding items did not redirect the caller's name?
4. Why does Module's inherited call behavior matter even though you write the arithmetic in forward?
5. Which executed operation changed weights in the bias-transfer exercise? Does returning a state dictionary save a file?

Readiness means reconstructing the class and a changed-input calculation, and explaining each transition from caller to method to stored layer and back. Use your failed trace to select a prerequisite if you cannot yet do that.

## Sources

All URLs were opened on 2026-12-08. The table of claims, pages and supporting phrases is in `runs/review_20261208/cite-f/sources_checked_00_cs_model_calls.md` (local/historical artifact omitted). This bridge makes no historical claims; what can be checked outside the repository is how Python and PyTorch behave, and that is what the pages below state. The bridge's own outputs were not re-checked.

**Primary sources**

1. *The Python Tutorial* (Python 3.13), Python Software Foundation, [§4 “More Control Flow Tools”, Defining Functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions): “The execution of a function introduces a new symbol table used for the local variables of the function”; arguments are passed so that “call by object reference would be a better description, since if a mutable object is passed, the caller will see any changes the callee makes to it”; “The default values are evaluated at the point of function definition” (§B.1, §B.2). Accessed 2026-12-08.
2. *The Python Language Reference* (3.13), [§6.10.3 “Identity comparisons”](https://docs.python.org/3.13/reference/expressions.html#is): “`x is y` is true if and only if x and y are the same object” (§B.2). Accessed 2026-12-08.
3. *The Python Tutorial* (3.13), [§9 “Classes”, Method Objects](https://docs.python.org/3.13/tutorial/classes.html#method-objects): “the instance object is passed as the first argument of the function” (§B.3). Accessed 2026-12-08.
4. *The Python Standard Library* (3.13), [Common Sequence Operations](https://docs.python.org/3.13/library/stdtypes.html#common-sequence-operations): `s * n` is “equivalent to adding s to itself n times”, which is why `scale("a", 2)` repeats text (§B.1). Accessed 2026-12-08.
5. *PyTorch 2.14 documentation*, [`torch.nn.Module`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Module.html): `forward`, “one should call the Module instance afterwards instead of this since the former takes care of running the registered hooks while the latter silently ignores them”; `state_dict`, “Both parameters and persistent buffers (e.g. running averages) are included” and “The returned object is a shallow copy. It contains references to the module's parameters and buffers”; `register_buffer` (§B.5). Accessed 2026-12-08.
6. *PyTorch 2.14 documentation*, [`torch.nn.Linear`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Linear.html) (weight “of shape (out_features, in_features)”) and [`torch.nn.parameter.Parameter`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.parameter.Parameter.html) (“when they're assigned as Module attributes they are automatically added to the list of its parameters”) (§B.4). Accessed 2026-12-08.

**Secondary sources to expand with**

- *The Python Language Reference*, [§4 “Execution model”](https://docs.python.org/3.13/reference/executionmodel.html): the formal account of names, binding and scopes behind §B.1 (“A block is a piece of Python program text that is executed as a unit”). Only its opening was read.
- This program's prerequisite lessons [034: functions, scope and contracts](../prereq/lessons/04_python/034_functions_scope_and_contracts.md) and [060: classes, methods and object contracts](../prereq/lessons/07_scientific_python/060_classes_methods_and_object_contracts.md): the wider treatment the bridge already points to.

**Unverified claims**

- None. Every externally checkable statement found in the bridge is covered by sources 1 to 6. The language reference's entry for `object.__call__` was looked for and not located by my search, so the sentence that `nn.Module` supplies the call behaviour rests on source 5 alone.

Next: return to [Chapter 4 §4.7 and the training loop](04_coding_from_zero.md).
