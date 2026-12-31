# 034 Functions, scope, and contracts

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each line of code, how to think about it, a trace by hand with no step skipped (which lines run in which order, and which names exist in which call), the same thing run in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

**How to read the added parts.** Four conventions are used everywhere below.

- *A frame is a table of names.* While a function call is running, Python keeps a private table of that call's local names and the objects they refer to. This lesson calls that table the call's **frame**. The names bound at the top level of the file live in the **module frame**; they are the global names. A trace by hand writes one small table per frame. A frame is created when the call starts and removed when the call returns.
- *Objects get labels.* As in [lesson 033](033_collections_mutation_and_copying.md), a trace gives each list object a label such as `L1` or `L2`. Two names that refer to `L1` refer to one and the same object.
- *Identity is tested with `is`.* No memory address is printed anywhere. A function object printed directly would show an address, so the snippets print a function's name or type, never the function itself.
- *Rules are quoted from Python's own documentation* for version 3.13, the version installed here, with the link beside the quotation. The original text links the 3.14 pages; this layer quotes the 3.13 pages.

Two pieces of Python from the next lesson are needed here to show errors without stopping the program. Lesson 033's layer introduced them; here they are again in one place.

```text
try:
    risky line
except ValueError as error:
    print(type(error).__name__, "-", error)
```

Read it aloud as "try the risky line; except when a ValueError is raised, call the error object `error` and print its type's name and its message". The documentation gives the order of events: "First, the try clause (the statement(s) between the try and except keywords) is executed. If no exception occurs, the except clause is skipped and execution of the try statement is finished. If an exception occurs during execution of the try clause, the rest of the clause is skipped. Then, if its type matches the exception named after the except keyword, the except clause is executed, and then execution continues after the try/except block" ([Tutorial: Handling Exceptions](https://docs.python.org/3.13/tutorial/errors.html#handling-exceptions)). An **exception** is an error object that interrupts normal execution. [Lesson 035](035_errors_modules_and_testing.md) teaches the statement in full. An f-string, written with an `f` before the opening quote, inserts the value of the expression inside `{...}`. In `{name!r}`, the expression is `name`; `!r` asks for `repr(name)`, its Python-style representation. For the string `"x"`, this includes quotes, so the printed name is `'x'`. The [f-string reference](https://docs.python.org/3.13/reference/lexical_analysis.html#f-strings) says "'!r' calls repr()" (accessed 2026-12-08).

## Prerequisites

Complete lessons 031–033. You need assignments, branches, loops, indexing, and the distinction between rebinding and mutation. This lesson turns calculations into reusable operations with explicit domains. Every Python block defines everything it needs; predict the results before running it.

## Learning goals

Define and call functions, distinguish parameters from arguments and returned values from effects, and trace local names. Use defaults safely, identify pure calculations, and express input and output contracts. Translate a mathematical domain into executable validation without confusing type annotations, assertions, or a successful example with a full proof.

## A definition creates an operation; a call executes it

`def` begins a **function definition**. Its header names the function and its parameters, then ends with a colon. The indented body runs when the function is called, not simply because Python encountered the definition. A **parameter** is an input name in the definition; an **argument** is the actual value supplied at a call.

`return expression` evaluates the expression, gives its value back to the caller, and ends that invocation. A return is not a print. Printing writes text as an **effect**, an observable action; returning supplies a value that another computation can use. Reaching the end of a function without an explicit return gives None.

```python
def affine(x, slope, offset):
    return slope * x + offset

result = affine(3, 2, 1)
print(result)
print(affine(result, 2, 1))

def display_double(value):
    print(2 * value)

answer = display_double(4)
print(answer)
```

Expect `7`, `15`, `8`, and `None`. The first function returns seven, which becomes an input to another call. The second prints eight, then implicitly returns None, so answer does not contain eight. Predict what changes if its print is replaced by `return 2 * value`: the call stops producing its own output and answer becomes eight.

In `affine(3, 2, 1)`, the three **positional arguments** match parameters in header order. `affine(3, offset=1, slope=2)` uses keyword arguments to name the latter parameters explicitly. Ordinary positional arguments must precede keyword arguments in this syntax. Supplying the same parameter twice is an error rather than an instruction to use the last occurrence. Functions with an unknown or missing required argument should fail instead of silently guessing what you meant.

### Step by step: defining, calling, returning

This part takes the section above one idea at a time: what the `def` statement does when Python reaches it, what happens at a call, the difference between returning and printing, and how arguments are matched to parameters.

#### Idea 1: `def` builds a function object and binds a name; the body does not run

**Say it aloud.** Read `def affine(x, slope, offset):` symbol by symbol as "def affine of x, slope, offset, colon". Read it by meaning as "define a function named affine with three parameters: x, slope and offset". Read the whole statement, header and body, as "build a function object that holds this body, and make the name `affine` refer to it". Do not say "run affine" or "compute slope times x plus offset" for the definition: nothing is computed yet.

**How to think about it.** Ask these questions in order.

1. *What kind of statement is this?* An executable statement, like an assignment. The language reference says: "A function definition is an executable statement. Its execution binds the function name in the current local namespace to a function object (a wrapper around the executable code for the function)" ([Compound statements: Function definitions](https://docs.python.org/3.13/reference/compound_stmts.html#function-definitions)). A **namespace** is a table from names to objects. So after the `def` line runs, there is one more name, and the object it refers to is a function.
2. *Does the body run?* No. The same paragraph: "The function definition does not execute the function body; this gets executed only when the function is called."
3. *What are the parts?* The tutorial lists them: "The keyword `def` introduces a function definition. It must be followed by the function name and the parenthesized list of formal parameters. The statements that form the body of the function start at the next line, and must be indented" ([Tutorial: Defining Functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions)). **Formal parameters** is the tutorial's term for the parameters: the input names in the header. This describes the multiline form used in our programs. Python also permits simple statements on the same line after the colon; the [compound-statement reference](https://docs.python.org/3.13/reference/compound_stmts.html) allows "one or more semicolon-separated simple statements on the same line as the header" (accessed 2026-12-08).
4. *What is fixed and what varies?* The body and the parameter names are fixed when the definition runs. The objects the parameters refer to vary from call to call.
5. *What would break it?* Using the name before the `def` statement has run. A function is a name like any other; before its binding exists, the name is not defined, and a call raises `NameError`.
6. *What is the smallest example?* A function with no parameters and a one-line body: `def five():` followed by an indented `return 5`.
7. *What is it not saying?* A definition is not a promise that the body is correct, or even that it can run. A runtime error, such as reading an undefined name, is raised only when execution reaches that expression. A syntax error in the body is different: Python checks the body's syntax before the file runs, even if the function is never called. The keyword-argument example below shows how `compile` checks syntax without executing the code.

**By hand, every step.** Number the lines of this program and write the order in which Python executes them.

```text
1  print("start")
2  def affine(x, slope, offset):
3      print("  the body is running")
4      return slope * x + offset
5  print("defined")
6  result = affine(3, 2, 1)
7  print(result)
```

1. Line 1 runs. It prints `start`. (Statements run from the top, one after another: lesson 031.)
2. Line 2 runs. Python builds a function object from lines 2 to 4 and binds the name `affine` to it. Lines 3 and 4 are stored, not executed. (Rule: the definition does not execute the body.)
3. Line 5 runs. It prints `defined`. Note that the output so far does not contain "the body is running".
4. Line 6 starts. The right side is a call. Python pauses line 6 and enters the body with `x = 3`, `slope = 2`, `offset = 1`. (Idea 2 traces this step in detail.)
5. Line 3 runs. It prints `  the body is running`.
6. Line 4 runs. It evaluates `2 * 3 + 1`: first `2 * 3 = 6` (multiplication before addition, lesson 031), then `6 + 1 = 7`. `return` ends the call and hands 7 back to line 6.
7. Line 6 resumes. The call expression has the value 7. The name `result` is bound to 7.
8. Line 7 runs. It prints `7`.

The order of execution is 1, 2, 5, 6, 3, 4, 6, 7. Lines 3 and 4 run after line 5 although they are written before it.

**In Python, line by line.** Plain Python only.

<!-- run:034-01 -->
```python
print("start")

def affine(x, slope, offset):
    print("  the body is running")
    return slope * x + offset

print("defined")
print("affine is a", type(affine).__name__, "named", affine.__name__)
result = affine(3, 2, 1)
print(result)

try:
    print(later(2))
except NameError as error:
    print("calling before the def has run:", type(error).__name__, "-", error)

def later(value):
    return value + 1

print("after its def has run:", later(2))
```
<!-- out:034-01 -->
```text
start
defined
affine is a function named affine
  the body is running
7
calling before the def has run: NameError - name 'later' is not defined
after its def has run: 3
```

- `print("start")` runs first.
- The `def` statement (three lines) builds the function object and binds `affine`. Nothing is printed by it.
- `print("defined")` runs. The words "the body is running" have not appeared yet: the body has not run.
- `type(affine).__name__` is `function`: the name `affine` refers to an object whose type is function. `affine.__name__` is the function's own record of its name. Say: "affine is a function object".
- `result = affine(3, 2, 1)` calls the function. Now the body runs and prints its line. The call returns 7, and `result` is bound to 7.
- `print(later(2))` is attempted before the `def later` statement has run. The name `later` has no binding yet: `NameError - name 'later' is not defined`. The documentation's definition: "Raised when a local or global name is not found" ([Built-in Exceptions: NameError](https://docs.python.org/3.13/library/exceptions.html#NameError)).
- After the `def later` statement runs, the same call works and gives 3.

**Common mistake.** Writing the function's name without parentheses and expecting a call. `result = affine` runs without error. It binds `result` to the function object, and no body runs. The symptom appears later, when `result` is used as a number: a message such as `unsupported operand type(s) for +: 'function' and 'int'`, or a printed `<function affine at ...>` where a number was expected. Notice it by asking of every function name on a line: "is it followed by parentheses?" The parentheses are the call. The repair is to add them with the arguments: `result = affine(3, 2, 1)`.

#### Idea 2: a call binds parameters to arguments in a new frame, runs the body, and returns

**Say it aloud.** Read `affine(3, 2, 1)` as "affine of three, two, one", and by meaning as "call affine with arguments three, two and one". Read `result = affine(3, 2, 1)` as "result is assigned the value returned by affine of three, two, one". Say "parameter" for the names in the header (`x`, `slope`, `offset`) and "argument" for the values in the call (3, 2, 1). Do not say "the parameters are three, two and one".

**How to think about it.** The two words are defined in the glossary and separated in the FAQ: "Parameters are defined by the names that appear in a function definition, whereas arguments are the values actually passed to a function when calling it" ([Programming FAQ: What is the difference between arguments and parameters?](https://docs.python.org/3.13/faq/programming.html#what-is-the-difference-between-arguments-and-parameters)).

For the ordinary functions here, a successful call follows these five stages. An exception can interrupt them; then the call raises instead of returning a value.

1. *Find the callable, then evaluate the arguments.* A **callable** is an object that can be called, such as a function. First evaluate the expression before the call's parentheses. Then evaluate the argument expressions in the caller, from left to right. In `affine(result, 2, 1)`, look up `affine` first, then look up `result` (7), then evaluate the literals 2 and 1. The [evaluation-order rule](https://docs.python.org/3.13/reference/expressions.html#evaluation-order) applies to both the function expression and its arguments (accessed 2026-12-08).
2. *Make a new frame.* Python makes a new, empty table of local names for this call. The tutorial: "The execution of a function introduces a new symbol table used for the local variables of the function" ([Tutorial: Defining Functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions)). **Symbol table** is the tutorial's term for what this lesson calls a frame's table of names.
3. *Bind the parameters.* Each parameter name is bound, in the new frame, to the matching argument object. The same page: "The actual parameters (arguments) to a function call are introduced in the local symbol table of the called function when it is called".
4. *Run the body* in that frame until a `return` statement or the end of the body.
5. *Return.* The value of the `return` expression becomes the value of the call expression in the caller. The frame is removed. The caller's paused line continues.

The frames that exist at one moment form the **call stack**: the module frame at the bottom, and above it one frame for each call that has started and not yet returned. The newest frame is on top, and it is the one whose body is running.

The questions to ask at every call: What are the argument values, after evaluation? Which parameter gets which? What names exist in the new frame? What value comes back? Where does it go?

**By hand, every step.** Trace the section's first two calls. Each row shows the module frame and, while a call is running, that call's frame.

| Moment | Module frame | Frame of the running call | Value handed back |
|---|---|---|---|
| after the `def` | `affine` → function | — | — |
| `affine(3, 2, 1)`: frame made, parameters bound | `affine` → function | `x` → 3, `slope` → 2, `offset` → 1 | — |
| `return slope * x + offset` | `affine` → function | `x` → 3, `slope` → 2, `offset` → 1 | `2 * 3 + 1 = 7` |
| `result = ...` completes | `affine` → function, `result` → 7 | (removed) | — |
| `affine(result, 2, 1)`: argument `result` evaluated to 7; new frame | `affine` → function, `result` → 7 | `x` → 7, `slope` → 2, `offset` → 1 | — |
| `return slope * x + offset` | same | same | `2 * 7 + 1 = 15` |
| `print(...)` receives 15 | `affine` → function, `result` → 7 | (removed) | — |

1. First call. Arguments: the literals 3, 2 and 1. A new frame is made. `x` is bound to 3, `slope` to 2, `offset` to 1: first argument to first parameter, and so on. (Positional matching, Idea 4.)
2. The body's single statement evaluates `slope * x + offset` using the frame's names: `2 * 3 = 6`, then `6 + 1 = 7`. `return` hands back 7.
3. The frame is removed. In the module frame, `result` is bound to 7.
4. Second call. The argument expression `result` is evaluated in the module frame: 7. A second, new frame is made: `x` → 7, `slope` → 2, `offset` → 1. This frame has nothing to do with the first call's frame, which no longer exists.
5. The body evaluates `2 * 7 = 14`, then `14 + 1 = 15`, and returns 15.
6. `print` receives 15 and prints it. The value was not given a name in the module frame.

Check by a different route: compose the formula. The second call computes `2 * (2 * 3 + 1) + 1`. Inside the brackets: `2 * 3 + 1 = 7`. Then `2 * 7 + 1 = 15`. The check agrees.

**Picture.** Read the three panels left to right. Panel 1 is the moment after the `def` line: the blue box is the module frame, and it holds one name, `affine`. No other frame exists. Panel 2 is the moment during the call: a second box, dashed and orange, sits above the module frame. It is the call's frame, and it holds the three parameters with their values. The text beside it shows what the body computes. The module's line is paused. Panel 3 is the moment after the return: the call's frame is drawn dotted and grey because it has been removed, the arrow shows the returned value 7 going to the module frame, and the module frame has a new name, `result`. Conclude: the parameters exist only between the start of the call and its return.

![Three panels: before the call only the module frame exists with the name affine; during the call a second frame holds x, slope and offset bound to three, two and one; after the return that frame is removed and the module frame has result bound to seven](../../figures/034_call_frames.png)

**In Python, line by line.** The snippet makes the frame visible with the built-in function `locals()`, which the documentation describes as "Return a mapping object representing the current local symbol table, with variable names as the keys, and their currently bound references as the values" ([Built-in Functions: locals](https://docs.python.org/3.13/library/functions.html#locals)). Called inside a function, it gives a dictionary of that call's local names.

<!-- run:034-02 -->
```python
def affine(x, slope, offset):
    print("  frame of this call:", locals())
    value = slope * x + offset
    print("  frame before returning:", locals())
    return value

result = affine(3, 2, 1)
print("first call returned", result)

print("second call returned", affine(result, 2, 1))

for name in ("x", "slope", "value"):
    print(f"is {name!r} a name in the module frame?", name in globals())
```
<!-- out:034-02 -->
```text
  frame of this call: {'x': 3, 'slope': 2, 'offset': 1}
  frame before returning: {'x': 3, 'slope': 2, 'offset': 1, 'value': 7}
first call returned 7
  frame of this call: {'x': 7, 'slope': 2, 'offset': 1}
  frame before returning: {'x': 7, 'slope': 2, 'offset': 1, 'value': 15}
second call returned 15
is 'x' a name in the module frame? False
is 'slope' a name in the module frame? False
is 'value' a name in the module frame? False
```

- The `def` statement binds `affine`. The body has one extra local name, `value`, so that the frame can be printed before and after it is created.
- `result = affine(3, 2, 1)`: the first `print` inside the body shows the frame as soon as the parameters are bound: `{'x': 3, 'slope': 2, 'offset': 1}`. After `value = slope * x + offset` the frame has a fourth name, `value`, bound to 7. `return value` hands 7 back.
- The second call's frame shows `x` bound to 7: the argument `result` was evaluated to 7 before the frame was made. Its `value` is 15.
- The last loop asks whether the function's local names exist in the module frame. `globals()` returns "the dictionary implementing the current module namespace" ([Built-in Functions: globals](https://docs.python.org/3.13/library/functions.html#globals)): the table of global names. All three answers are `False`. The parameters and the local name `value` were never names of the module.

#### Idea 3: `return` hands back a value; `print` writes text; they are different actions

**Say it aloud.** Read `return slope * x + offset` as "return slope times x plus offset", and by meaning as "evaluate the expression, end this call, and give the value to the caller". Read `print(2 * value)` as "print two times value": "write the text of the value to the screen". Say "the function returns seven" when a caller can use the 7. Say "the function prints eight" when 8 appears on the screen. Do not say "the function gives eight" or "outputs eight": those words do not say which of the two happened.

**How to think about it.** A function can do two kinds of thing, and you ask about each separately.

1. *What does the call evaluate to?* That is the return value. The language reference: "`return` leaves the current function call with the expression list (or `None`) as return value" ([Simple statements: The return statement](https://docs.python.org/3.13/reference/simple_stmts.html#the-return-statement)).
2. *What does the call do besides?* Those are its **effects**: text printed, a list changed, a file written.
3. *What if there is no `return`?* The tutorial: "The `return` statement returns with a value from a function. `return` without an expression argument returns `None`. Falling off the end of a function also returns `None`" ([Tutorial: Defining Functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions)). A call that returns normally evaluates to an object. Reaching the end of the body normally returns `None`. If an exception escapes the function, the call raises instead; it supplies no return value.
4. *Does anything after `return` run?* No. `return` ends that call at once. Statements below it in the same path are skipped.
5. *What is it not saying?* Text on the screen is not a value the program can use. Once printed, the 8 is characters shown to a person. No name refers to it.

**By hand, every step.** Trace `answer = display_double(4)` and then `print(answer)`.

1. The argument 4 is evaluated. A new frame is made: `value` → 4.
2. The body runs `print(2 * value)`: `2 * 4 = 8`, and the text `8` is written to the screen. This is an effect.
3. The body has no more statements. The call falls off the end, so it returns `None`. (Rule: falling off the end returns `None`.)
4. The frame is removed. In the module frame, `answer` is bound to `None`.
5. `print(answer)` writes the text `None`.

The screen shows `8` and then `None`. The 8 came from inside the function. The `None` is what the function returned.

**In Python, line by line.** The first half shows the bug failing for real when the "result" is used in arithmetic. The second half is the repair.

<!-- run:034-03 -->
```python
def display_double(value):
    print(2 * value)

answer = display_double(4)
print("answer is", answer)
try:
    total = display_double(4) + 1
except TypeError as error:
    print("using the result fails:", type(error).__name__, "-", error)

def double(value):
    return 2 * value
    print("this line is never reached")

answer = double(4)
print("answer is", answer)
total = double(4) + 1
print("total is", total)
```
<!-- out:034-03 -->
```text
8
answer is None
8
using the result fails: TypeError - unsupported operand type(s) for +: 'NoneType' and 'int'
answer is 8
total is 9
```

- `answer = display_double(4)` prints `8` (the effect) and binds `answer` to `None` (the return value). The next line shows it: `answer is None`.
- `display_double(4) + 1` prints `8` again, because the call runs again. Then Python tries to add 1 to the returned `None` and fails: `unsupported operand type(s) for +: 'NoneType' and 'int'`. The message names the two types on either side of the `+`. Learn to translate it: "a call I expected to give a number gave `None`; that function has no `return`, or its `return` was not reached".
- `double` returns its result. `answer` is 8 and `total` is 9. Nothing was printed by the calls themselves.
- The `print` under `return` inside `double` never runs: the call ends at `return`.

**Common mistake.** Writing `print` where `return` is needed, because in a single test both make a number appear on the screen. The difference shows as soon as a second computation needs the number. The symptoms: the word `None` in output; or `unsupported operand type(s) ... 'NoneType'`. Notice it by asking of every function, "what does a caller receive?" and reading the body for the word `return`. The repair is to return the value and let the caller decide whether to print it.

#### Idea 4: matching arguments to parameters, by position and by keyword

**Say it aloud.** Read `affine(3, offset=1, slope=2)` as "affine of three, with offset equal to one and slope equal to two". By meaning: "call affine; the first parameter gets three by position; the parameters named offset and slope get one and two by name". In a call, `offset=1` is not an assignment statement and creates no name in the caller. Say "keyword argument offset".

**How to think about it.** Python must end with every parameter bound exactly once. The questions:

1. *Which arguments are positional?* The ones with no name. They fill the parameters from the left, in header order.
2. *Which are keyword arguments?* The ones written `name=value`. Each goes to the parameter with that name, whatever its place in the header. The tutorial: "Functions can also be called using keyword arguments of the form `kwarg=value`" ([Tutorial: Keyword Arguments](https://docs.python.org/3.13/tutorial/controlflow.html#keyword-arguments)).
3. *Is the order legal?* "In a function call, keyword arguments must follow positional arguments. All the keyword arguments passed must match one of the arguments accepted by the function ... and their order is not important" (same section).
4. *Is any parameter bound twice or not at all?* "No argument may receive a value more than once" (same section). And a parameter with no default value must receive an argument.

The reason to use keywords: a call such as `affine(3, 2, 1)` relies on the reader remembering the order. `affine(3, slope=2, offset=1)` says which number is which, and swapping two keyword arguments changes nothing.

**By hand, every step.** Decide the binding, or the error, for six calls of `affine(x, slope, offset)`.

1. `affine(3, 2, 1)`: three positional arguments, three parameters. `x` → 3, `slope` → 2, `offset` → 1. Result `2 * 3 + 1 = 7`.
2. `affine(3, offset=1, slope=2)`: one positional argument fills `x` → 3. Keywords: `offset` → 1, `slope` → 2. Every parameter is bound once. Result 7, the same as call 1.
3. `affine(1, 2, 3)`: `x` → 1, `slope` → 2, `offset` → 3. Result `2 * 1 + 3 = 5`. Same three numbers as call 1 in another order, and a different result: position carries meaning.
4. `affine(3, 2)`: `x` → 3, `slope` → 2, and `offset` has no argument. Error: a required argument is missing.
5. `affine(3, 2, slope=5)`: positions give `x` → 3, `slope` → 2. The keyword tries to bind `slope` again. Error: multiple values for one parameter.
6. `affine(3, slope=2, 1)`: a positional argument after a keyword argument. This breaks the order rule. Python rejects the text of the program before running any of it: a `SyntaxError`.

**In Python, line by line.** To show the sixth case without stopping the whole snippet, the snippet asks Python to check that one line as text, using the built-in `compile`, which the documentation describes as "Compile the source into a code or AST object" ([Built-in Functions: compile](https://docs.python.org/3.13/library/functions.html#compile)). Here it is used for one purpose: to see whether a piece of text is legal Python. In `compile(source, "example", "eval")`, `source` is the text to check. `"example"` labels that text in error reports; it does not name a file that Python must open. `"eval"` asks for a single expression. `compile` prepares code but does not run it; a separate evaluation would be needed to call the function named in that text.

<!-- run:034-04 -->
```python
def affine(x, slope, offset):
    return slope * x + offset

print(affine(3, 2, 1), affine(3, offset=1, slope=2), affine(x=3, slope=2, offset=1))
print(affine(1, 2, 3))

try:
    affine(3, 2)
except TypeError as error:
    print("too few:", error)

try:
    affine(3, 2, 1, 0)
except TypeError as error:
    print("too many:", error)

try:
    affine(3, 2, slope=5)
except TypeError as error:
    print("bound twice:", error)

try:
    affine(3, 2, offst=1)
except TypeError as error:
    print("unknown name:", error)

try:
    compile("affine(3, slope=2, 1)", "example", "eval")
except SyntaxError as error:
    print("wrong order:", type(error).__name__, "-", error.msg)
```
<!-- out:034-04 -->
```text
7 7 7
5
too few: affine() missing 1 required positional argument: 'offset'
too many: affine() takes 3 positional arguments but 4 were given
bound twice: affine() got multiple values for argument 'slope'
unknown name: affine() got an unexpected keyword argument 'offst'. Did you mean 'offset'?
wrong order: SyntaxError - positional argument follows keyword argument
```

- The first `print` shows three spellings of the same call; all give 7. The second shows that reordering positional arguments changes the result to 5.
- "too few": the message names the parameter that received nothing, `offset`.
- "too many": the function takes 3 positional arguments and 4 were given.
- "bound twice": `got multiple values for argument 'slope'`.
- "unknown name": the misspelled keyword `offst` matches no parameter. Python reports it and suggests the nearest name.
- "wrong order": `positional argument follows keyword argument`. This is a `SyntaxError`, the kind of error raised when the text is not legal Python ("Raised when the parser encounters a syntax error", [Built-in Exceptions: SyntaxError](https://docs.python.org/3.13/library/exceptions.html#SyntaxError)). In an ordinary file, this error stops the program before its first line runs.

**Common mistake.** Passing arguments in the wrong order when all have the same type. `affine(2, 3, 1)` when `affine(3, 2, 1)` was meant runs without error and returns `3 * 2 + 1 = 7`, the right answer here by luck, because slope and x are multiplied. With `affine(1, 2, 3)` against `affine(3, 2, 1)` the results are 5 and 7. No message appears: the numbers are all valid. Notice it by reading each call beside the header. The repair is keyword arguments for every parameter after the first, so the call states its own meaning.

**Why a researcher cares.** Model code uses many arguments of the same type. Swapping two can silently change the result or raise an error, depending on their shapes and values. In this repository, [code/transformer.py](../../../code/transformer.py) line 49 defines `scaled_dot_product_attention(q, k, v, mask=None, dropout=None)`: three tensors of the same kind in a fixed order, query, key, value. Line 104 calls it as `scaled_dot_product_attention(q, k, v, mask, self.dropout)`. When query and key sequence lengths match and the other arguments have compatible shapes, swapping `q` and `k` can run and change the result silently. With different lengths, the swap can instead raise a shape error. For example, let `q` have shape `(1, 1, 2, 4)` and `k` and `v` have shape `(1, 1, 3, 4)`. The ordinary call multiplies weights of final shape `2 × 3` by values of final shape `3 × 4`. After the swap it tries `(3 × 2) @ (3 × 4)`: the inner sizes 2 and 3 disagree. Line 69 of the same function is `return attn @ v, attn`: the function returns its results to the caller and prints nothing, so that the caller on line 104 can use them. Line 318 defines `noam_lr(step, d_model=512, warmup=4000, factor=1.0)`, and line 329 calls it by position: `noam_lr(s + 1, d_model, warmup, factor)`. The second and third arguments are both integers, so a swapped pair would run and give a wrong learning rate with no message; a reader has to check that call against the header. The return-against-print distinction matters every time a metric is computed: a function that prints the validation loss and returns `None` cannot be used to choose the best checkpoint. [The Python tracing primer, sections T.14 and T.15](../../../tutorial/00_primer_python_tracing.md) and [the model-calls unit, section B.1](../../../tutorial/00_cs_foundations_python_model_calls.md) trace more calls with the same frame tables.

## Scope keeps separate calls' local names distinct

A **local name** belongs to one function invocation. Assigning to a local name ordinarily does not rebind a name in the caller. A function can read a module-level name when no local definition shadows it, but relying on such external values can make its behavior harder to reproduce. Prefer explicit arguments for changing scientific inputs.

```python
scale = 10

def rescale(value, scale):
    result = value * scale
    scale = 99
    return result

print(rescale(3, 2))
print(scale)
print(rescale(4, 5))
```

Expect `6`, `10`, and `20`. The parameter named scale shadows the outer name while the function runs. Rebinding that local parameter to 99 changes neither the outer scale nor the result already computed. The second call receives its own local state. A name such as result created only inside the function is not thereby made available to the caller.

Python decides that a name assigned within a function is local to that function unless explicitly declared otherwise. Reading that local name before it has a value can raise UnboundLocalError, even if a same-spelled module-level name exists. Later work will teach closures and deliberate shared state. For this foundation, pass values in and return results rather than trying to repair unclear scope with global assignments.

### Step by step: local names, the lookup order, shadowing, and names used before they are bound

This part takes the section above one idea at a time: each call's private names; the four places Python looks for a name; what happens when a local name has the same spelling as an outer one; and the error raised when a local name is read before it has a value.

#### Idea 1: each call has its own local names

**Say it aloud.** Read `rescale(3, 2)` as "rescale of three, two": "call rescale with value three and scale two". Say "the local name scale" for the parameter and "the global name scale" or "the module-level name scale" for the one bound by `scale = 10` at the top of the file. Do not say "scale is two" without saying which one: for a moment, two names with that spelling exist, in two frames, bound to two different objects.

**How to think about it.** A **scope** is a region of the program text in which a name refers to a particular binding. The tutorial on classes defines two words that go together: "A *namespace* is a mapping from names to objects" and "A *scope* is a textual region of a Python program where a namespace is directly accessible" ([Tutorial: Python Scopes and Namespaces](https://docs.python.org/3.13/tutorial/classes.html#python-scopes-and-namespaces)). The frame of a call is the namespace for the local scope of that call. The same section says when it lives: "The local namespace for a function is created when the function is called, and deleted when the function returns or raises an exception that is not handled within the function."

Which names are local? The rule is about assignment: "If a name is bound in a block, it is a local variable of that block, unless declared as nonlocal or global" ([Execution model: Binding of names](https://docs.python.org/3.13/reference/executionmodel.html#binding-of-names)). A **block** here is a function body or the top level of a file. **Bound** means given an object by an assignment, by being a parameter, by a `for` loop, or by a `def`. So inside a function body, the parameters and names assigned in the body are local unless a declaration says otherwise. `global name` directs that name to the module; `nonlocal name` directs it to an existing binding in an enclosing function. Our examples use neither declaration.

The questions to ask for every name in a function body:

1. *Is it a parameter, or assigned anywhere in this body?* Without a `global` or `nonlocal` declaration, it is local to each call.
2. *When does it come into existence?* A parameter exists from the start of the call. An assigned name exists from the moment its assignment runs.
3. *When does it stop existing?* When the call returns.
4. *Can the caller see it?* No. The caller receives the return value and nothing else from the frame.
5. *Does a second call see the first call's values?* No. Each call gets a new frame.

**By hand, every step.** Trace the section's program. One table per frame.

```text
1  scale = 10
2  def rescale(value, scale):
3      result = value * scale
4      scale = 99
5      return result
6  print(rescale(3, 2))
7  print(scale)
8  print(rescale(4, 5))
```

| Step | Line | Module frame | Frame of the running call |
|---|---|---|---|
| 1 | 1 | `scale` → 10 | — |
| 2 | 2 | `scale` → 10, `rescale` → function | — |
| 3 | 6 (call starts) | same | `value` → 3, `scale` → 2 |
| 4 | 3 | same | `value` → 3, `scale` → 2, `result` → 6 |
| 5 | 4 | same | `value` → 3, `scale` → 99, `result` → 6 |
| 6 | 5 (return 6) | same | removed after the return |
| 7 | 7 | `scale` → 10, `rescale` → function | — |
| 8 | 8 (call starts) | same | `value` → 4, `scale` → 5 |
| 9 | 3 | same | `value` → 4, `scale` → 5, `result` → 20 |
| 10 | 4 | same | `value` → 4, `scale` → 99, `result` → 20 |
| 11 | 5 (return 20) | same | removed after the return |

1. Steps 1 and 2 bind two global names: `scale` and `rescale`.
2. Step 3: the call `rescale(3, 2)` makes a frame and binds the parameters. The frame has its own `scale`, bound to 2. The module's `scale` is still bound to 10. Two names, same spelling, two frames.
3. Step 4: `value * scale` reads `scale`. Python looks in the local frame first and finds 2. `3 * 2 = 6`. `result` is bound to 6 in the frame. (Lookup order: Idea 2.)
4. Step 5: `scale = 99` is an assignment to a bare name inside the function, so it rebinds the local `scale`. The module's `scale` is not touched. `result` was computed already and stays 6. (An assignment inside a function binds a local name.)
5. Step 6: `return result` hands back 6. The frame, with its `scale` → 99, is removed. Line 6 prints `6`.
6. Step 7: line 7 is at the top level, so `scale` here is the module's name: 10. It prints `10`.
7. Steps 8 to 11: the second call gets a new frame. Its `scale` starts at 5, not at 99: the first call's frame is gone. `4 * 5 = 20`. It prints `20`.

The three outputs are `6`, `10`, `20`, as the section says.

**In Python, line by line.**

<!-- run:034-05 -->
```python
scale = 10

def rescale(value, scale):
    result = value * scale
    print("  inside, before rebinding:", locals())
    scale = 99
    print("  inside, after rebinding: ", locals())
    return result

print("first call returns", rescale(3, 2))
print("module-level scale is still", scale)
print("second call returns", rescale(4, 5))

try:
    print(result)
except NameError as error:
    print("reading result at the top level:", type(error).__name__, "-", error)
```
<!-- out:034-05 -->
```text
  inside, before rebinding: {'value': 3, 'scale': 2, 'result': 6}
  inside, after rebinding:  {'value': 3, 'scale': 99, 'result': 6}
first call returns 6
module-level scale is still 10
  inside, before rebinding: {'value': 4, 'scale': 5, 'result': 20}
  inside, after rebinding:  {'value': 4, 'scale': 99, 'result': 20}
second call returns 20
reading result at the top level: NameError - name 'result' is not defined
```

- `scale = 10` binds the global name.
- Inside the first call, `locals()` shows the frame after line 3: `value` 3, `scale` 2, `result` 6. After `scale = 99` the frame's `scale` is 99 and `result` is still 6.
- Back at the top level, `scale` prints 10: the assignment inside the function did not reach it.
- The second call's frame starts with `scale` 5. Nothing of the first call survives.
- `print(result)` at the top level fails: `name 'result' is not defined`. The name existed only inside each call's frame. The way to get the value out of a function is `return`.

#### Idea 2: where Python looks for a name: local, enclosing, global, built-in

**Say it aloud.** Say "Python looks the name up in the local scope, then in any enclosing function's scope, then in the global scope, then among the built-in names, and uses the first one it finds". A common short form is the four initials L, E, G, B.

**How to think about it.** The rule, from the tutorial: "all variable assignments in a function store the value in the local symbol table; whereas variable references first look in the local symbol table, then in the local symbol tables of enclosing functions, then in the global symbol table, and finally in the table of built-in names" ([Tutorial: Defining Functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions)). A **reference** here means a place where a name is read. The scopes tutorial lists the same four levels: "the innermost scope, which is searched first, contains the local names"; "the scopes of any enclosing functions, which are searched starting with the nearest enclosing scope"; "the next-to-last scope contains the current module's global names"; "the outermost scope (searched last) is the namespace containing built-in names" ([Tutorial: Python Scopes and Namespaces](https://docs.python.org/3.13/tutorial/classes.html#python-scopes-and-namespaces)).

Four words, then.

- **Local**: the frame of the call that is running.
- **Enclosing**: if the running function was defined inside another function, the local names of that outer function. Most functions are defined at the top level of a file and have no enclosing function scope. The original text leaves functions that deliberately keep such outer values (closures) to later work; this part shows only that the lookup step exists.
- **Global**: the names bound at the top level of the file (the module frame).
- **Built-in**: the names Python provides without any import, such as `print`, `len`, `min`, `range`.

Reading and writing are not symmetric. A read searches outward through all four. An assignment to a bare name binds in the local scope unless that name is declared `global` or `nonlocal`. An item assignment such as `values[0] = 7` changes the object; it does not bind a bare name. That asymmetry is the source of the two surprises in Ideas 3 and 4. If no level has the name, the result is the error from the language reference: "When a name is not found at all, a `NameError` exception is raised" ([Execution model: Resolution of names](https://docs.python.org/3.13/reference/executionmodel.html#resolution-of-names)).

The questions to ask for each name that is read: Is it bound in this function's body (local)? If not, is this function inside another function that binds it (enclosing)? If not, is it bound at the top level of the file (global)? If not, is it a built-in?

**By hand, every step.** Find where each name is found when the line `return min(scaled, limit)` runs in this program.

```text
1  limit = 10
2  def outer():
3      factor = 3
4      def inner(value):
5          scaled = value * factor
6          return min(scaled, limit)
7      return inner(4)
8  print(outer())
```

1. Line 1 binds the global name `limit` to 10. Line 2 binds the global name `outer` to a function. Line 8 calls `outer()`: a frame for `outer` is made, with no parameters.
2. Line 3 binds `factor` to 3 in `outer`'s frame. Line 4 is a `def` statement inside `outer`'s body: it binds the name `inner`, in `outer`'s frame, to a function object. (A `def` binds a name in the block where it appears.)
3. Line 7 calls `inner(4)`: a frame for `inner` is made, with `value` → 4. Two call frames now exist above the module frame.
4. Line 5 reads `value`: local to `inner`, found at level 1, value 4. It reads `factor`: `inner`'s body never assigns `factor`, so it is not local. Level 2, the enclosing function `outer`, has `factor` → 3. Found. `4 * 3 = 12`. `scaled` is bound to 12 in `inner`'s frame.
5. Line 6 reads `min`: not local to `inner`; not in `outer`; not at the top level of the file; found among the built-ins, level 4. It reads `scaled`: local, 12. It reads `limit`: not local, not in `outer`, found at the global level 3: 10.
6. `min(12, 10)` is 10. `inner` returns 10 to line 7. `outer` returns 10 to line 8. It prints `10`.

**Picture.** Start with the innermost dashed box, number 1: the local scope of the running call to `inner`, with its two names and the line being run. Each larger box contains the smaller ones: 2 is the enclosing function's names, 3 is the module's global names, 4 is Python's built-in names. The three short arrows at the right edge show the direction of the search: outward. On the right of the figure, five names are looked up. Read each line: `scaled` is found at once; `factor` one box out; `limit` two boxes out; `min` three boxes out; `total` is in no box, and reading it would raise `NameError`. Conclude: a name's meaning is decided by the nearest box that has it, counting outward from the line that reads it.

![Four nested boxes labelled local, enclosing, global and built-in, each listing example names, with a table on the right showing in which box each of the names scaled, factor, limit, min and total is found](../../figures/034_scope_lookup.png)

**In Python, line by line.** `locals()` gives a dictionary. Iterating a dictionary yields its keys (lesson 033), and `sorted(...)` builds a sorted list of those items. So `sorted(locals())` shows the names in alphabetical order, without their values.

<!-- run:034-06 -->
```python
limit = 10

def outer():
    factor = 3

    def inner(value):
        scaled = value * factor
        print("    local names of inner:", sorted(locals()))
        print("    'limit' is a global name:", "limit" in globals(), " 'min' is a global name:", "min" in globals())
        return min(scaled, limit)

    print("  names bound in outer:", sorted(locals()))
    return inner(4)

print("result:", outer())

try:
    print(factor)
except NameError as error:
    print("reading factor at the top level:", type(error).__name__, "-", error)
```
<!-- out:034-06 -->
```text
  names bound in outer: ['factor', 'inner']
    local names of inner: ['factor', 'scaled', 'value']
    'limit' is a global name: True  'min' is a global name: False
result: 10
reading factor at the top level: NameError - name 'factor' is not defined
```

- `limit = 10` is global. `def outer():` binds the global name `outer`.
- Inside `outer`, `factor = 3` and the nested `def inner` bind two names in `outer`'s frame. The `print` in `outer` shows them: `['factor', 'inner']`.
- Inside `inner`, the local names are printed. `value` and `scaled` are there. `factor` is there too, and that needs a word: the documentation of `locals()` says that inside a function it returns the function's local variables and also any names the function uses from an enclosing function ([Built-in Functions: locals](https://docs.python.org/3.13/library/functions.html#locals)). `factor` is such a name. It is still bound in `outer`: `inner` did not assign it. `limit` and `min` are not in the list.
- `"limit" in globals()` is `True`: found at the global level. `"min" in globals()` is `False`: `min` is not a global name of this file. It is found one level further out, among the built-ins.
- The result is 10.
- At the top level, `factor` does not exist: the search from the top level looks at global names and then built-ins, never inward into a function's frame. Scopes are searched outward only.

#### Idea 3: a local name can shadow an outer name

**Say it aloud.** Say "the parameter scale shadows the global scale inside the function": "while the body runs, the spelling `scale` means the local name, and the global one cannot be reached by that spelling".

**How to think about it.** **Shadowing** is a consequence of the lookup order: the search stops at the first level that has the name, so a local name hides every outer name with the same spelling. Sometimes this is what you want: the section's `rescale(value, scale)` takes the scale as an explicit argument and ignores the global one, which is the better design. Sometimes it is an accident. The worst accidents shadow a built-in. Python does not protect its built-in names: `sum = 0` is a legal assignment. After it, in that scope, `sum` is an integer, and the built-in function is unreachable by that name.

The questions: Does this body assign a name that also exists further out? Did I mean the outer one? Is the name a built-in (`sum`, `max`, `min`, `len`, `list`, `input`, `type`, `id`)?

**By hand, every step.** Trace the failure of this function, called as `mean_and_total([2, 4, 6])`. It adds the values with a loop, into a local name that the programmer called `sum`, and then, on line 5, tries to use the built-in `sum` as a check. The last line, `return a, b`, packs the two values into one tuple, the ordered collection introduced in lesson 033. The "Multiple results" section below traces packing and unpacking in full.

```text
1  def mean_and_total(values):
2      sum = 0
3      for value in values:
4          sum = sum + value
5      check = sum(values)
6      return sum / len(values), check
```

1. Line 2 binds the local name `sum` to 0. From here to the end of this call, `sum` means this integer. (An assignment in the body makes the name local.)
2. Lines 3 and 4 add the values: 0 + 2 = 2, 2 + 4 = 6, 6 + 6 = 12. The local `sum` is 12.
3. Line 5 evaluates `sum(values)`. Look up `sum`: found at level 1, local, the integer 12. The parentheses ask to call it. An integer cannot be called. `TypeError: 'int' object is not callable`.

**In Python, line by line.** The failure, then the repair: a local name that does not collide.

<!-- run:034-07 -->
```python
def mean_and_total_bug(values):
    sum = 0
    for value in values:
        sum = sum + value
    check = sum(values)
    return sum / len(values), check

try:
    print(mean_and_total_bug([2, 4, 6]))
except TypeError as error:
    print("BUG  ", type(error).__name__, "-", error)

def mean_and_total(values):
    total = 0
    for value in values:
        total = total + value
    check = sum(values)
    return total / len(values), check

print("FIXED", mean_and_total([2, 4, 6]))
print("the built-in is untouched at the top level:", sum([2, 4, 6]))
```
<!-- out:034-07 -->
```text
BUG   TypeError - 'int' object is not callable
FIXED (4.0, 12)
the built-in is untouched at the top level: 12
```

- In the buggy function the local name `sum` holds 12 when line 5 tries to call it: `'int' object is not callable`. Translate the message: "a name I am calling refers to an integer; some assignment gave that name a number".
- The repaired function calls its accumulator `total`. Now `sum` is found among the built-ins, and the function returns the mean 4.0 and the check 12 as a tuple.
- At the top level the built-in `sum` still works. The shadowing existed only inside the calls of the buggy function. Had the line `sum = 0` been at the top level of the file, every later `sum(...)` in the file would have failed.

**Common mistake.** Naming a variable `sum`, `max`, `min`, `len`, `list`, `input` or `type`. The assignment succeeds. The failure comes later, at the first call of the built-in in that scope, as `'int' object is not callable` or `'list' object is not callable`. In a notebook it is worse: the shadowing assignment may be in a cell run an hour earlier. Notice it by the word "callable" in the message together with a built-in's name in the failing line. The repair is to rename the variable (`total`, `largest`, `count`, `items`) and, in a notebook, to restart so that the built-in is restored.

#### Idea 4: reading a local name before it is bound

**Say it aloud.** Read the message `cannot access local variable 'count' where it is not associated with a value` as "the name count is local to this function, and at this point of the call it has not been given an object yet".

**How to think about it.** Python decides which names are local to a function by looking at the whole body, before any call. The language reference: "If a name binding operation occurs anywhere within a code block, all uses of the name within the block are treated as references to the current block. This can lead to errors when a name is used within a block before it is bound" ([Execution model: Resolution of names](https://docs.python.org/3.13/reference/executionmodel.html#resolution-of-names)). Without a `global` or `nonlocal` declaration, one assignment to `count` anywhere in the body, even on the last line, makes every use of `count` in that body local. If a line reads it before the assignment has run, the local name exists as a name with no object: `UnboundLocalError`, "Raised when a reference is made to a local variable in a function or method, but no value has been bound to that variable" ([Built-in Exceptions: UnboundLocalError](https://docs.python.org/3.13/library/exceptions.html#UnboundLocalError)). Python does not fall back to a global name with the same spelling. The FAQ explains the classic form: "when you make an assignment to a variable in a scope, that variable becomes local to that scope and shadows any similarly named variable in the outer scope" ([Programming FAQ: Why am I getting an UnboundLocalError when the variable has a value?](https://docs.python.org/3.13/faq/programming.html#why-am-i-getting-an-unboundlocalerror-when-the-variable-has-a-value)).

The questions: Does this body assign this name anywhere, including with `+=`, without a `global` or `nonlocal` declaration? Then it is local everywhere in the body. Does every path reach an assignment before the first read?

**By hand, every step.** Trace `count_call()` for this program.

```text
1  count = 0
2  def count_call():
3      count = count + 1
4      return count
5  count_call()
```

1. Before any call, Python notes that the body of `count_call` assigns `count` (line 3). So `count` is a local name of every call of this function. (Rule: a binding anywhere in the block makes the name local.)
2. Line 5 calls the function. A frame is made. It has the local name `count` with no object yet.
3. Line 3, right side first: evaluate `count + 1`. Look up `count`: it is local, and it is not bound. `UnboundLocalError`. The global `count`, which is 0, is not consulted.

The line `count += 1` fails the same way: `+=` is an assignment, and it reads the name first.

The repair that this course uses: pass the value in and return the new value. The function then depends only on its argument, and the caller decides what to do with the result.

**In Python, line by line.**

<!-- run:034-08 -->
```python
count = 0

def count_call_bug():
    count = count + 1
    return count

try:
    count_call_bug()
except UnboundLocalError as error:
    print("BUG  ", type(error).__name__, "-", error)

def read_only():
    return count + 1

print("a function that only reads the global:", read_only())

def next_count(current):
    return current + 1

count = next_count(count)
count = next_count(count)
print("FIXED count after two calls:", count)
```
<!-- out:034-08 -->
```text
BUG   UnboundLocalError - cannot access local variable 'count' where it is not associated with a value
a function that only reads the global: 1
FIXED count after two calls: 2
```

- `count_call_bug` assigns `count`, so `count` is local there, and the read on the right side fails: `cannot access local variable 'count' where it is not associated with a value`.
- `read_only` never assigns `count`, so the name is not local; the lookup goes outward and finds the global 0. It returns 1. Reading a global works. The function now depends on a value that is not in its argument list, which the section warns "can make its behavior harder to reproduce".
- `next_count(current)` takes the value as an argument and returns the new value. The assignment `count = next_count(count)` at the top level rebinds the global name where the reader can see it. After two calls, `count` is 2.

**Common mistake.** Adding one assignment to a function that used to read a global. The function worked yesterday; today a line `threshold = threshold * 2` is added near the bottom, and a line near the top that reads `threshold` starts to fail with `UnboundLocalError`. The error message points at the read; the cause is the new assignment further down. Notice it by searching the body for any assignment to the name in the message. Python has a statement, `global`, that makes an assignment inside a function target the global name. This course does not use it, for the reason the section gives: pass values in and return results, so that every input and output of a function is visible at the call.

**Why a researcher cares.** Hidden dependence on global names is one of the commonest reasons an experiment cannot be reproduced. A function that reads a global learning rate, random seed or dataset computes different things depending on which lines ran before it, and in a notebook that order is whatever the cells were run in. A function whose inputs are all parameters gives the same result for the same arguments. A local rebinding is also how real code normalises an argument without touching the caller: in [code/transformer.py](../../../code/transformer.py), line 320 inside `noam_lr` is `step = max(step, 1)`. It rebinds the parameter `step` in the call's frame, so that step 0 is treated as step 1 in the formula on the next line; the caller's own step counter is not changed, because an assignment inside a function binds a local name. The built-in shadowing bug appears in research code as a variable named `input`, `max` or `sum` in a training loop, followed by a failure many lines later.

## Passing an object does not copy it

Arguments make local parameter names refer to the supplied objects. Rebinding the parameter affects the local name; mutating a supplied list changes the shared object. This is why “Python passes by value” without explaining what is shared often creates the wrong mental model.

```python
def append_marker(values):
    values.append(9)
    return len(values)

def replace_local(values):
    values = [100]
    return values

data = [1, 2]
print(append_marker(data))
print(data)
print(replace_local(data))
print(data)
```

Expect `3`, `[1, 2, 9]`, `[100]`, and `[1, 2, 9]`. The first function's mutation is visible to its caller. The second creates another list and returns it without changing data. Neither behavior is automatically wrong: an API can deliberately mutate a collection, but the contract must say so. A function named `sorted_values` should not unexpectedly destroy the ordering of its input.

A **pure function** in the sense used here derives its result only from explicit inputs and produces no observable external mutation or other effect. For example, a function returning a new list of squared numbers can leave the original unchanged. Purity helps compare repeated runs and test behavior, but does not prove correctness. A pure function can consistently calculate the wrong formula.

### Step by step: what a call does with the object you pass

This part takes the section above one idea at a time: passing an argument is an assignment to the parameter, so no copy is made; a mutation through the parameter reaches the caller and a rebinding of the parameter does not; the classic bug of a function that changes its caller's data, and its repair; what "pure" means; and the same rule for NumPy arrays and PyTorch tensors.

#### Idea 1: passing an argument binds the parameter to the same object

**Say it aloud.** Read `append_marker(data)` as "append_marker of data", and by meaning as "call append_marker; its parameter `values` becomes a second name for the list that `data` refers to". Say "the argument is passed by assignment" or "the parameter is an alias for the caller's object". Do not say "the function gets a copy of data", and be careful with "passed by value" and "passed by reference": each phrase suggests something false, as explained below.

**How to think about it.** Lesson 033 established that `b = a` gives one object two names. A call does exactly that, across two frames. The FAQ says it in six words: "Remember that arguments are passed by assignment in Python" ([Programming FAQ: How do I write a function with output parameters (call by reference)?](https://docs.python.org/3.13/faq/programming.html#how-do-i-write-a-function-with-output-parameters-call-by-reference)). The tutorial gives the careful version: "arguments are passed using *call by value* (where the *value* is always an object *reference*, not the value of the object)" ([Tutorial: Defining Functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions)). In plain words: what is handed over is the arrow, not a duplicate of the thing at the end of the arrow.

Why both common phrases mislead:

- "Pass by value" suggests the function receives its own copy, so nothing it does can reach the caller. False: a mutation through the parameter changes the caller's object.
- "Pass by reference" suggests the parameter *is* the caller's name, so assigning to the parameter would rebind the caller's name. False: rebinding the parameter moves only the local name.

The two questions from lesson 033 settle every case. Inside the function, for each line that involves the parameter, ask: **"Does this line change the object, or does it move the local name?"** A method call such as `values.append(9)`, an item assignment such as `values[0] = 7`, and `+=` on a list change the object: the caller sees it. An assignment to the bare parameter name, `values = [100]`, moves the local name: the caller sees nothing.

**By hand, every step.** Trace the section's program. `L1` and `L2` label list objects.

```text
1  def append_marker(values):
2      values.append(9)
3      return len(values)
4  def replace_local(values):
5      values = [100]
6      return values
7  data = [1, 2]
8  print(append_marker(data))
9  print(data)
10 print(replace_local(data))
11 print(data)
```

| Step | Line | Module frame | Frame of the running call | L1 | L2 |
|---|---|---|---|---|---|
| 1 | 7 | `data` → L1 | — | `[1, 2]` | — |
| 2 | 8 (call starts) | `data` → L1 | `values` → L1 | `[1, 2]` | — |
| 3 | 2 | `data` → L1 | `values` → L1 | `[1, 2, 9]` | — |
| 4 | 3 (return 3) | `data` → L1 | removed | `[1, 2, 9]` | — |
| 5 | 9 | `data` → L1 | — | `[1, 2, 9]` | — |
| 6 | 10 (call starts) | `data` → L1 | `values` → L1 | `[1, 2, 9]` | — |
| 7 | 5 | `data` → L1 | `values` → L2 | `[1, 2, 9]` | `[100]` |
| 8 | 6 (return L2) | `data` → L1 | removed | `[1, 2, 9]` | `[100]` |
| 9 | 11 | `data` → L1 | — | `[1, 2, 9]` | `[100]` |

1. Step 1: line 7 builds L1 and binds `data`.
2. Step 2: the call evaluates the argument `data`, which is L1, makes a frame, and binds the parameter `values` to L1. One list, two names, in two frames. (Passing is assignment.)
3. Step 3: `values.append(9)` is a method call on L1. L1 becomes `[1, 2, 9]`. (Mutation.)
4. Step 4: `len(values)` is 3. The call returns 3 and its frame is removed. Line 8 prints `3`.
5. Step 5: line 9 prints the list `data` refers to: L1, now `[1, 2, 9]`. The mutation made inside the call is visible to the caller.
6. Step 6: the second call binds its own `values` to L1.
7. Step 7: `values = [100]` builds a new list L2 and rebinds the local name `values` to it. L1 is untouched, and `data` still refers to L1. (Rebinding a local name.)
8. Step 8: the call returns L2. Line 10 prints `[100]`.
9. Step 9: line 11 prints L1: `[1, 2, 9]`, unchanged by the second call.

The four outputs are `3`, `[1, 2, 9]`, `[100]`, `[1, 2, 9]`, as the section says.

**Picture.** Look at the left panel: the moment inside `append_marker` after the append. The blue box is the module frame with the name `data`; the dashed orange box is the call's frame with the name `values`. Both arrows end on one hatched list, and that list has the 9. Now the right panel: the moment inside `replace_local` after `values = [100]`. The dashed arrow from `values` goes to a new dotted list holding 100. The dotted grey arrow shows where `values` pointed when the call began. The caller's list at the bottom still has its three items, and `data` still points to it. The text under each panel is the identity test and what the caller sees afterwards. Conclude: the frames are separate, the object is shared, and only a change to the object crosses the boundary.

![Two panels of frames and list objects: in the first, the caller's name data and the function's parameter values both point to one list that has gained a nine; in the second, values points to a new list holding one hundred while data still points to the original list](../../figures/034_pass_object.png)

**In Python, line by line.** The functions are the section's, with two identity tests added inside them. Inside a function, the name `data` is not local, so the lookup finds the global `data` (previous part, Idea 2); that lets the body compare its parameter with the caller's list.

<!-- run:034-09 -->
```python
def append_marker(values):
    print("  on entry, values is data:", values is data)
    values.append(9)
    print("  after append, values is data:", values is data)
    return len(values)

def replace_local(values):
    values = [100]
    print("  after values = [100], values is data:", values is data)
    return values

data = [1, 2]
print("append_marker returned", append_marker(data))
print("data is now", data)

returned = replace_local(data)
print("replace_local returned", returned, " returned is data:", returned is data)
print("data is still", data)
```
<!-- out:034-09 -->
```text
  on entry, values is data: True
  after append, values is data: True
append_marker returned 3
data is now [1, 2, 9]
  after values = [100], values is data: False
replace_local returned [100]  returned is data: False
data is still [1, 2, 9]
```

- On entry to `append_marker`, `values is data` is `True`: the parameter and the caller's name refer to one object. After the append it is still `True`: a mutation does not move a name.
- The call returns 3, and `data` prints `[1, 2, 9]`.
- Inside `replace_local`, after `values = [100]`, `values is data` is `False`: the local name moved to a new list.
- The returned list is `[100]`, a different object from `data`, and `data` still prints `[1, 2, 9]`.

#### Idea 2: a function that changes its caller's data, failing for real, and the repair

**Say it aloud.** Say "this function mutates its argument" or "this function works in place" when the caller's object changes. Say "this function returns a new list and leaves its argument unchanged" when it does not. The two sentences describe two different contracts.

**How to think about it.** The section says a mutation is not automatically wrong, "but the contract must say so". The questions for every function that receives a list, dictionary, set, array or tensor:

1. *Does the body mutate the argument?* Look for method calls that mutate (`append`, `sort`, `reverse`, `pop`, `clear`), item assignments, and `+=`, `-=`, `*=`.
2. *Does the name of the function suggest that?* `sort_in_place(values)` announces a mutation. `sorted_values(values)` announces a new list.
3. *Does the caller still need the original?* If yes, either the function must not mutate, or the caller must pass a copy.
4. *What does the function return?* List methods such as `append`, `sort` and `reverse` mutate the list and return `None`. Other mutating methods return a useful value: `pop` removes an item and returns it. Check each method's contract. For your own function, state its effects and return value separately, including whether a returned object is shared with the input.

A **pure function**, in the sense the section uses, has no effects and depends only on its arguments: same arguments, same result, and nothing else changes. Building a new result list helps preserve the input. Purity also requires avoiding changes to shared inner objects and dependence on hidden state.

**By hand, every step.** A function should return the scores sorted from high to low, for a report. The caller's list is in the order the experiments were run, and that order is needed later.

```text
1  def top_scores_bug(scores):
2      scores.sort(reverse=True)
3      return scores
4  run_order = [0.71, 0.93, 0.85]
5  ranking = top_scores_bug(run_order)
```

1. Line 4 builds L1 = `[0.71, 0.93, 0.85]` and binds `run_order`.
2. Line 5 calls the function. The parameter `scores` is bound to L1.
3. Line 2: `scores.sort(reverse=True)` sorts L1 in place, largest first. L1 becomes `[0.93, 0.85, 0.71]`. (`sort` mutates: lesson 033.)
4. Line 3 returns `scores`, which is L1.
5. Back in the caller, `ranking` is bound to L1. `run_order` also refers to L1. There is one list, sorted. The run order is lost, and `ranking is run_order` is `True`.

The repair: `sorted(scores, reverse=True)` builds a new list and leaves `scores` alone.

**In Python, line by line.**

<!-- run:034-10 -->
```python
def top_scores_bug(scores):
    scores.sort(reverse=True)
    return scores

run_order = [0.71, 0.93, 0.85]
ranking = top_scores_bug(run_order)
print("BUG   ranking:", ranking)
print("      run_order:", run_order, " same object:", ranking is run_order)

def top_scores(scores):
    return sorted(scores, reverse=True)

run_order = [0.71, 0.93, 0.85]
ranking = top_scores(run_order)
print("FIXED ranking:", ranking)
print("      run_order:", run_order, " same object:", ranking is run_order)

def squares(values):
    return [value * value for value in values]

numbers = [-2, 0, 3]
print("squares:", squares(numbers), " input unchanged:", numbers, " same result twice:", squares(numbers) == squares(numbers))

original = [[1]]
scores = list(original)
scores[0].append(2)
print("shallow copy: same outer:", scores is original, " same inner:", scores[0] is original[0])
print("caller after inner append:", original)

values = [1, 2]
removed = values.pop()
print("pop: remaining:", values, " returned:", removed)
```
<!-- out:034-10 -->
```text
BUG   ranking: [0.93, 0.85, 0.71]
      run_order: [0.93, 0.85, 0.71]  same object: True
FIXED ranking: [0.93, 0.85, 0.71]
      run_order: [0.71, 0.93, 0.85]  same object: False
squares: [4, 0, 9]  input unchanged: [-2, 0, 3]  same result twice: True
shallow copy: same outer: False  same inner: True
caller after inner append: [[1, 2]]
pop: remaining: [1]  returned: 2
```

- BUG: the ranking is correct, and the caller's `run_order` has been reordered too. `same object: True` shows why: the function returned its argument.
- FIXED: `sorted` returns a new list. `run_order` keeps the order of the runs, and the two names refer to different objects.
- `squares` is a pure function built with a list comprehension: a new list, the input untouched, and two calls with the same argument give equal results.
- `scores = list(original)` makes a new outer list, but both outer lists still refer to the same inner list. `scores[0].append(2)` changes that shared inner list, so `original` changes too.
- `removed = values.pop()` both mutates `values` and binds `removed` to the removed item, 2. Its return value is not `None`.

**Common mistake.** Returning the argument after mutating it. The call `ranking = top_scores_bug(run_order)` reads as if it produced a new list, and the test "is the ranking right?" passes. The damage is to a different variable, and it shows up wherever the original order is used next: a plot of score against run number, or a pairing of scores with run names by position. Notice it by testing `result is argument` and by comparing the argument with a copy made before the call. The repair is to build a new object inside the function, or to make a copy as the function's first line: `scores = list(scores)` rebinds the local name to a shallow copy. Sorting that outer list leaves the caller's order unchanged. Its items remain shared: changing an inner list can still change the caller's data. For example, after `original = [[1]]` and `scores = list(original)`, `scores[0].append(2)` changes `original` to `[[1, 2]]`. Lesson 033's shallow-copy rule applies across this call boundary too.

#### Idea 3: arrays and tensors are passed the same way

**Say it aloud.** Read `x -= x.mean()` inside a function as "x minus-equals x dot mean": "subtract the mean in place, inside the caller's array". Read `x = x - x.mean()` as "x is assigned x minus x dot mean": "build a new array and rebind the local name".

**How to think about it.** The NumPy documentation states the rule for arrays in one sentence: "Python passes mutable objects as references, so function calls make no copy" ([NumPy quickstart: Copies and views, No copy at all](https://numpy.org/doc/stable/user/quickstart.html#no-copy-at-all)). So everything in Ideas 1 and 2 holds, with the two extra facts from lesson 033's layer: `+=`, `-=` and `*=` on an array work in place, and PyTorch methods whose names end in an underscore work in place. Inside a function this makes two lines that look alike behave in opposite ways:

- `x -= x.mean()` writes into the caller's array.
- `x = x - x.mean()` builds a new array and moves the local name; the caller's array is untouched, and unless the new array is returned, the work is lost.

The questions: Is this parameter an array or tensor? Does any line use an augmented assignment, an indexed assignment `x[...] = ...`, or an underscore method on it? Is that the contract? What is returned?

**By hand, every step.** Trace `center_bug(data)` with `data` holding 1.0, 2.0, 6.0. `A1`, `A2` label array objects.

| Step | Line | Module frame | Frame of the call | Numbers in A1 | Numbers in A2 |
|---|---|---|---|---|---|
| 1 | `data = np.array([1.0, 2.0, 6.0])` | `data` → A1 | — | 1.0, 2.0, 6.0 | — |
| 2 | call `center_bug(data)` | `data` → A1 | `x` → A1 | 1.0, 2.0, 6.0 | — |
| 3 | `x -= x.mean()` | `data` → A1 | `x` → A1 | -2.0, -1.0, 3.0 | — |
| 4 | `return x` | `data` → A1 | removed | -2.0, -1.0, 3.0 | — |

1. The mean of 1.0, 2.0 and 6.0 is `(1.0 + 2.0 + 6.0) / 3 = 9.0 / 3 = 3.0`.
2. `x -= 3.0` subtracts in place: `1.0 - 3.0 = -2.0`, `2.0 - 3.0 = -1.0`, `6.0 - 3.0 = 3.0`. These are written into A1.
3. The caller's `data` refers to A1, so the caller's data is now centred. If the caller needed the raw values again, they are gone.

With the body `x = x - x.mean()`, step 3 builds A2 holding -2.0, -1.0, 3.0 and rebinds the local `x`; A1 keeps 1.0, 2.0, 6.0; and the function returns A2.

Check by a different route: the centred values must add to zero. `-2.0 + (-1.0) + 3.0 = 0.0`. They do.

**In Python, line by line.** NumPy first. Then the same bug in PyTorch.

<!-- run:034-11 -->
```python
import numpy as np

def center_bug(x):
    x -= x.mean()
    return x

def center(x):
    return x - x.mean()

data = np.array([1.0, 2.0, 6.0])
result = center_bug(data)
print("BUG   result:", result, " data:", data, " same object:", result is data)

data = np.array([1.0, 2.0, 6.0])
result = center(data)
print("FIXED result:", result, " data:", data, " shares memory:", np.shares_memory(result, data))

def center_lost(x):
    x = x - x.mean()

data = np.array([1.0, 2.0, 6.0])
returned = center_lost(data)
print("LOST  returned:", returned, " data:", data)
```
<!-- out:034-11 -->
```text
BUG   result: [-2. -1.  3.]  data: [-2. -1.  3.]  same object: True
FIXED result: [-2. -1.  3.]  data: [1. 2. 6.]  shares memory: False
LOST  returned: None  data: [1. 2. 6.]
```

- BUG: `center_bug` returns the centred values, and the caller's `data` now holds them too: `same object: True`.
- FIXED: `center` builds a new array with `x - x.mean()`. The caller's `data` still holds `[1. 2. 6.]`, and the result shares no memory with it.
- LOST: `center_lost` rebinds its local `x` to the new array and then falls off the end. It returns `None`, and the caller's data is unchanged. The work was done and thrown away. This is the mirror image of the bug: a programmer who intended an in-place change wrote a rebinding.

<!-- run:034-12 -->
```python
import torch

def scale_bug(batch):
    batch.mul_(0.5)
    return batch

def scale(batch):
    return batch * 0.5

data = torch.tensor([2.0, 4.0, 6.0])
out = scale_bug(data)
print("BUG   out:", out.tolist(), " data:", data.tolist(), " same object:", out is data)

data = torch.tensor([2.0, 4.0, 6.0])
out = scale(data)
print("FIXED out:", out.tolist(), " data:", data.tolist(), " same object:", out is data)
```
<!-- out:034-12 -->
```text
BUG   out: [1.0, 2.0, 3.0]  data: [1.0, 2.0, 3.0]  same object: True
FIXED out: [1.0, 2.0, 3.0]  data: [2.0, 4.0, 6.0]  same object: False
```

- `batch.mul_(0.5)` has the trailing underscore: it multiplies in place. The caller's tensor is halved, and the function returns the very same tensor.
- `batch * 0.5` builds a new tensor. The caller's tensor keeps 2.0, 4.0, 6.0.

**Why a researcher cares.** Each pointer below was checked by opening the file.

- *Out-of-place by default in model code.* In [code/transformer.py](../../../code/transformer.py), line 63 inside `scaled_dot_product_attention` is `scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)`: the method without an underscore builds a new tensor, and the local name `scores` is rebound to it. The caller's tensors `q`, `k`, `v` and `mask` are not modified by the call.
- *The same unit, traced.* [The model-calls unit, section B.2](../../../tutorial/00_cs_foundations_python_model_calls.md) is titled "Separate rebinding from mutation" and states: "A call does not promise an input copy." [The Python tracing primer, section T.16](../../../tutorial/00_primer_python_tracing.md) traces "changing an argument versus returning a new value".
- *Why PyTorch itself warns about it.* PyTorch can compute how a result changes when its inputs change (derivatives, which this course reaches in lesson 039). To do that it keeps some intermediate tensors after computing them. Its documentation says: "In-place operations can potentially overwrite values required to compute gradients" ([PyTorch 2.15: Autograd mechanics, In-place operations with autograd](https://docs.pytorch.org/docs/2.15/notes/autograd.html#in-place-operations-with-autograd)). Problem 7 at the end of this lesson runs that failure.

What goes wrong in real research when this is misunderstood: a preprocessing function that normalises "its" argument in place silently changes the dataset for every later step; an evaluation function that sorts or shuffles the list it was given changes the order the training loop relies on; a metric computed twice gives two different numbers because the first call altered the inputs. A check that catches all three: make a copy of the argument before the call, and compare after.

## Defaults are created at definition time

A **default argument value** is used when the caller omits that parameter. In `def scale(value, factor=2):`, omitting factor chooses two. Default expressions are evaluated when the definition executes, not freshly on every call. With an immutable numeric default this is usually harmless. With a mutable list, calls can unexpectedly share state.

```python
def collect_shared(value, items=[]):
    items.append(value)
    return items

print(collect_shared(1))
print(collect_shared(2))

def collect_fresh(value, items=None):
    if items is None:
        items = []
    items.append(value)
    return items

print(collect_fresh(1))
print(collect_fresh(2))
```

Expect `[1]`, `[1, 2]`, `[1]`, and `[2]`. The first pair of calls reuses one default list. The second pair creates a fresh list whenever no collection is supplied. If a caller supplies a list explicitly to collect_fresh, this implementation still mutates it. The None pattern fixes shared default state; it does not promise an entirely nonmutating function. The [official function tutorial](https://docs.python.org/3.14/tutorial/controlflow.html#default-argument-values) documents this definition-time rule.

Use a separate copy inside the function if its contract promises to preserve a supplied outer list. Decide whether nested contents also need copying. Do not copy everything reflexively: copying a large dataset can be expensive, and a shallow copy may fail to provide the independence the caller expects.

### Step by step: default values, built once

This part takes the section above one idea at a time: what a default value is and how a call uses it; the exact moment the default is built; the classic bug of a list as a default, failing for real, and its repair with `None`; and what the repair does not promise.

#### Idea 1: a default value fills in for an omitted argument

**Say it aloud.** Read `def scale(value, factor=2):` as "def scale of value, factor equals two, colon", and by meaning as "define scale with parameters value and factor; factor has the default two". Read `scale(5)` as "scale of five": "call scale with value five; factor takes its default". Say "factor defaults to two". In a header, `factor=2` gives a default. In a call, `factor=3` is a keyword argument. The two look the same and do different jobs.

**How to think about it.** The questions at each call:

1. *Which parameters have defaults?* Those written `name=expression` in the header.
2. *Did the caller supply an argument for it?* If yes, the argument is used and the default is ignored for this call. If no, the parameter is bound to the default object.
3. *Is every parameter without a default supplied?* If not, the call fails with the "missing required argument" error from the first part.
4. *What is it not saying?* A default is not a fixed setting. It is the value used when the caller says nothing.

**By hand, every step.** For `def scale(value, factor=2): return value * factor`, find the frame and the result of three calls.

1. `scale(5)`: `value` → 5 by position. `factor` has no argument, so it is bound to the default 2. Result `5 * 2 = 10`.
2. `scale(5, 3)`: `value` → 5, `factor` → 3 by position. The default is not used. Result `5 * 3 = 15`.
3. `scale(5, factor=10)`: `value` → 5 by position, `factor` → 10 by keyword. Result `5 * 10 = 50`.

**In Python, line by line.**

<!-- run:034-13 -->
```python
def scale(value, factor=2):
    print("  frame:", locals())
    return value * factor

print(scale(5))
print(scale(5, 3))
print(scale(5, factor=10))
print("stored defaults:", scale.__defaults__)
```
<!-- out:034-13 -->
```text
  frame: {'value': 5, 'factor': 2}
10
  frame: {'value': 5, 'factor': 3}
15
  frame: {'value': 5, 'factor': 10}
50
stored defaults: (2,)
```

- Each call prints its frame. In the first, `factor` is 2: the default. In the second and third it is the caller's value.
- The last line shows where the default is kept. A function object has an attribute `__defaults__`, described in the documentation as "A tuple containing default parameter values for those parameters that have defaults, or `None` if no parameters have a default value" ([Data model: function.\_\_defaults\_\_](https://docs.python.org/3.13/reference/datamodel.html#function.__defaults__)). It prints `(2,)`: a tuple with one item, the object 2. Recall lesson 033: the comma makes a one-item tuple; `(2)` alone is the integer 2. The same rule explains `([],)` and `(None,)` below. The default is stored *in the function object*. Keep that picture for the next idea.

#### Idea 2: the default expression is evaluated once, when the `def` statement runs

**Say it aloud.** Say "the default is evaluated at definition time, not at call time". For `def collect_shared(value, items=[]):` say "items defaults to one particular list, built when the def statement ran", not "items defaults to an empty list".

**How to think about it.** The first part established that the `def` statement is executed once and builds a function object. The default expressions are part of the header, and they are evaluated then. The tutorial: "The default values are evaluated at the point of function definition in the *defining* scope" ([Tutorial: Default Argument Values](https://docs.python.org/3.13/tutorial/controlflow.html#default-argument-values)). The language reference: "Default parameter values are evaluated from left to right when the function definition is executed. This means that the expression is evaluated once, when the function is defined, and that the same "pre-computed" value is used for each call" ([Compound statements: Function definitions](https://docs.python.org/3.13/reference/compound_stmts.html#function-definitions)).

So there is one default object per function, stored in the function object, and every call that omits the argument binds its parameter to that same object. Now apply lesson 033's question: can that object be changed?

- If the default is immutable (a number, a string, `None`, a tuple of numbers), no call can change it. Sharing it is harmless.
- If the default is mutable (a list, a dictionary, a set), a call that mutates its parameter mutates the stored default. The next call starts with what the last call left.

The tutorial's warning: "The default value is evaluated only once. This makes a difference when the default is a mutable object such as a list, dictionary, or instances of most classes" (same tutorial section). The FAQ: "It is often expected that a function call creates new objects for default values. This is not what happens. Default values are created exactly once, when the function is defined" ([Programming FAQ: Why are default values shared between objects?](https://docs.python.org/3.13/faq/programming.html#why-are-default-values-shared-between-objects)).

The questions to ask of every header: Is any default a list, dictionary, set or other mutable object? Does the body mutate that parameter or return it? If either, the default is shared state.

**By hand, every step.** First the timing, with an immutable default. Then the section's shared list.

```text
1  rate = 0.1
2  def step_size(gradient, lr=rate):
3      return lr * gradient
4  rate = 0.5
5  print(step_size(10))
```

1. Line 1 binds `rate` to 0.1.
2. Line 2 runs the `def`. The default expression `rate` is evaluated *now*: 0.1. The function object stores 0.1 as the default for `lr`. It does not store the name `rate`.
3. Line 4 rebinds the global `rate` to 0.5. The stored default is the object 0.1, unaffected.
4. Line 5: `lr` is bound to the stored default 0.1. `0.1 * 10 = 1.0`. It prints `1.0`, not `5.0`.

Now the list. `D` labels the default list, built when the `def` ran.

```text
1  def collect_shared(value, items=[]):
2      items.append(value)
3      return items
4  first = collect_shared(1)
5  second = collect_shared(2)
```

| Step | Line | Module frame | Frame of the running call | D (the stored default) |
|---|---|---|---|---|
| 1 | 1 | `collect_shared` → function | — | `[]` |
| 2 | 4 (call starts) | same | `value` → 1, `items` → D | `[]` |
| 3 | 2 | same | `value` → 1, `items` → D | `[1]` |
| 4 | 3 (return D) | `first` → D | removed | `[1]` |
| 5 | 5 (call starts) | `first` → D | `value` → 2, `items` → D | `[1]` |
| 6 | 2 | `first` → D | `value` → 2, `items` → D | `[1, 2]` |
| 7 | 3 (return D) | `first` → D, `second` → D | removed | `[1, 2]` |

1. Step 1: the `def` statement evaluates `[]` once. That builds one empty list, D, and stores it in the function object.
2. Steps 2 and 3: the first call omits `items`, so `items` is bound to D. `append(1)` mutates D to `[1]`.
3. Step 4: the call returns D. `first` refers to D. The frame is removed; D is not, because the function object still holds it.
4. Steps 5 and 6: the second call omits `items` again. `items` is bound to D, which is `[1]`, not empty. `append(2)` makes D `[1, 2]`.
5. Step 7: the call returns D. `second` refers to D. So does `first`. Printing `first` now shows `[1, 2]`: the first call's result changed after it was returned.

**Picture.** Look at the left panel. The blue box is the function object `collect_shared`; its arrow goes to the one list that was built when the `def` ran. The two dashed boxes are the frames of the two calls; each has an `items` name, and both dashed arrows end on that same list, which holds 1 and 2. Now the right panel: the function object's default is `None`, and each call's `items` points to its own small list, built inside that call. The text under each panel is what the two calls return. Conclude: in the left design the list outlives the calls because the function object owns it; in the right design each call builds and owns its list.

![Two panels: on the left the function object and both call frames point to one shared list holding one and two; on the right the default is None and each call frame points to its own separate list](../../figures/034_default_shared.png)

**In Python, line by line.** The bug failing for real, with the stored default shown between calls.

<!-- run:034-14 -->
```python
rate = 0.1

def step_size(gradient, lr=rate):
    return lr * gradient

rate = 0.5
print("default was fixed when def ran:", step_size(10), " stored:", step_size.__defaults__)

def collect_shared(value, items=[]):
    items.append(value)
    return items

print("stored default after def:", collect_shared.__defaults__)
first = collect_shared(1)
print("first call returned", first, " stored default:", collect_shared.__defaults__)
second = collect_shared(2)
print("second call returned", second, " stored default:", collect_shared.__defaults__)
print("first is now", first, " first is second:", first is second)
print("with an explicit list:", collect_shared(3, []))
```
<!-- out:034-14 -->
```text
default was fixed when def ran: 1.0  stored: (0.1,)
stored default after def: ([],)
first call returned [1]  stored default: ([1],)
second call returned [1, 2]  stored default: ([1, 2],)
first is now [1, 2]  first is second: True
with an explicit list: [3]
```

- `step_size(10)` gives `1.0`: the default for `lr` is the 0.1 that `rate` referred to when the `def` ran. Rebinding `rate` afterwards changed nothing in the function.
- After `def collect_shared`, the stored default is `([],)`: a tuple holding one empty list.
- The first call returns `[1]`, and the stored default is now `([1],)`. The call changed the function's own default.
- The second call returns `[1, 2]`. `first`, printed again, is also `[1, 2]`, and `first is second` is `True`: one list.
- With an explicit `[]` argument the call returns `[3]`: the bug appears only when the argument is omitted, which is why a test that always passes the list never sees it.

**Common mistake.** Writing `items=[]`, `cache={}` or `seen=set()` in a header to mean "start empty each time". The first call behaves correctly, so a single test passes. The symptom appears on the second call that omits the argument: results that contain data from earlier calls, or two results that turn out to be one object. Notice it by reading every header for `=[]`, `={}` and `=set()`, and by calling the function twice in a test and comparing the two results. The repair is the next idea.

#### Idea 3: the repair with `None`, and what it does not promise

**Say it aloud.** Read `if items is None:` as "if items is None": "if the caller did not supply a list". Read the two lines together as "when no list was given, build a new empty one for this call". Say "None is the sentinel": a **sentinel** is a special value that stands for "nothing was supplied".

**How to think about it.** The language reference gives the repair in the same paragraph as the rule: "A way around this is to use `None` as the default, and explicitly test for it in the body of the function" ([Compound statements: Function definitions](https://docs.python.org/3.13/reference/compound_stmts.html#function-definitions)). The FAQ gives the practice: "it is good programming practice to not use mutable objects as default values. Instead, use `None` as the default value and inside the function, check if the parameter is None and create a new list/dictionary/whatever if it is" ([Programming FAQ: Why are default values shared between objects?](https://docs.python.org/3.13/faq/programming.html#why-are-default-values-shared-between-objects)).

Why it works: `None` is immutable, so sharing it is harmless. The expression `[]` now sits in the body, and the body runs at every call, so each call that needs a list builds a new one. The test uses `is None` and not `== None` because the question is one of identity: there is exactly one `None` object.

Two limits, both stated in the section above.

1. *A supplied list is still mutated.* When the caller passes a list, `items` is the caller's list (previous part), and `append` changes it. If the contract promises to leave a supplied list unchanged, the function must copy it: `items = list(items)`.
2. *A shallow copy may not be enough.* If the list holds inner lists and the function changes those, lesson 033's rule applies: a shallow copy shares the inner objects.

Do not replace the test by `if not items:`. An empty list supplied by the caller is also "not true", so that test would discard the caller's own empty list and build another; the caller's list would then never receive the items.

**By hand, every step.** Trace two calls of `collect_fresh` that omit `items`, then one that supplies a list.

```text
1  def collect_fresh(value, items=None):
2      if items is None:
3          items = []
4      items.append(value)
5      return items
```

1. `collect_fresh(1)`: frame `value` → 1, `items` → `None`. Line 2: `items is None` is `True`. Line 3 builds a new list L1 and rebinds the local `items` to it. Line 4: L1 becomes `[1]`. Returns L1.
2. `collect_fresh(2)`: a new frame, `items` → `None` again, because the stored default is still `None`. Line 3 builds another new list L2. Line 4: L2 becomes `[2]`. Returns L2. L1 is still `[1]`.
3. `mine = [7]`, then `collect_fresh(8, mine)`: `items` → the caller's list. Line 2 is `False`, so line 3 is skipped. Line 4 appends 8 to the caller's list: `mine` is now `[7, 8]`. Returns the caller's list.

**In Python, line by line.**

<!-- run:034-15 -->
```python
def collect_fresh(value, items=None):
    if items is None:
        items = []
    items.append(value)
    return items

first = collect_fresh(1)
second = collect_fresh(2)
print("FIXED", first, second, " first is second:", first is second, " stored default:", collect_fresh.__defaults__)

mine = [7]
returned = collect_fresh(8, mine)
print("a supplied list is still mutated:", mine, " returned is mine:", returned is mine)

def collect_preserving(value, items=None):
    items = [] if items is None else list(items)
    items.append(value)
    return items

mine = [7]
returned = collect_preserving(8, mine)
print("with a copy inside:", mine, returned, " returned is mine:", returned is mine)

def collect_wrong_test(value, items=None):
    if not items:
        items = []
    items.append(value)
    return items

shared_log = []
collect_wrong_test(1, shared_log)
print("'if not items' loses the caller's empty list:", shared_log)
```
<!-- out:034-15 -->
```text
FIXED [1] [2]  first is second: False  stored default: (None,)
a supplied list is still mutated: [7, 8]  returned is mine: True
with a copy inside: [7] [7, 8]  returned is mine: False
'if not items' loses the caller's empty list: []
```

- FIXED: the two calls return `[1]` and `[2]`, two different objects, and the stored default is still `(None,)`.
- A supplied list is mutated: `mine` becomes `[7, 8]`, and the returned object is `mine`. The `None` pattern did not change that.
- `collect_preserving` rebinds its local `items` to a shallow copy when a list is supplied. The line `items = [] if items is None else list(items)` is a conditional expression: read it as "items is assigned an empty list if items is None, otherwise a copy of items". The caller's list stays `[7]`.
- `collect_wrong_test` uses `if not items:`. The caller passed its own empty list, expecting it to be filled. The test treated the empty list as "nothing supplied" and built another. The caller's `shared_log` is still `[]`.

**Common mistake.** Believing that the `None` default makes the function safe for the caller's data. It fixes one thing: state shared between calls through the default. A caller who passes a list still gets that list changed. The symptom is the aliasing bug of lesson 033, across a call boundary. Notice it by writing the contract in one sentence: "mutates the supplied list" or "returns a new list and leaves the supplied one unchanged", and testing exactly that sentence.

**Why a researcher cares.** The `None` pattern is everywhere in model code, for this reason and for a second one: `None` can mean "this optional part is switched off". In [code/transformer.py](../../../code/transformer.py), line 49 is `def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):`, and line 58 tests `if mask is not None:` before applying the mask. Numeric defaults, which are immutable and safe, record the paper's settings: line 83 is `def __init__(self, d_model, n_heads, dropout=0.1):` and line 318 is `def noam_lr(step, d_model=512, warmup=4000, factor=1.0):`. The timing rule matters for experiments too: a default such as `seed=current_seed` or `start=time.time()` is evaluated once, when the file is loaded, and every later call silently uses that first value. What goes wrong in practice: a metrics function with `history=[]` accumulates results across evaluation runs, so the second model's reported average includes the first model's numbers. [The Python tracing primer, section T.16](../../../tutorial/00_primer_python_tracing.md) covers default arguments with the same kind of trace.

## Contracts connect mathematical domains to code

A **contract** states permitted inputs, promised outputs, and effects. Its **preconditions** must hold before the operation; its **postconditions** describe the result. For batching, let records be a nonnegative integer and batch_size a positive integer. The result is the smallest nonnegative integer b such that `b * batch_size >= records`. This is the ceiling of the quotient, with zero batches for zero records.

For these integer inputs, `(records + batch_size - 1) // batch_size` computes that ceiling without converting large integers to approximate floats. A docstring is a string written as the first statement of a function body, commonly in triple quotes; it documents the operation. Documentation describes a contract but cannot enforce it alone.

The following block introduces `raise ValueError(message)`: it stops normal execution by reporting that an input value violates the function's requirements. Lesson 035 teaches how callers handle such exceptions. The demonstration calls below are valid, so no handler is needed yet.

```python
def batch_count(records, batch_size=4):
    """Return required batches for a nonnegative integer record count."""
    if type(records) is not int or records < 0:
        raise ValueError("records must be a nonnegative integer")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    return (records + batch_size - 1) // batch_size

print(batch_count(0))
print(batch_count(8))
print(batch_count(9))
print(batch_count(10, batch_size=3))
```

Expect `0`, `2`, `3`, and `4`. Type checks occur before order comparisons, and or short-circuits after a wrong type, so text is rejected without comparing it to zero. Exact type checks intentionally reject bool as a record count. Other APIs may accept a wider numeric domain; the choice must follow the intended meaning.

To verify the formula, write records as `q * batch_size + r`, with `0 <= r < batch_size`. If r=0, q batches suffice. If r>0, one more is needed. Substituting these cases into the expression gives q or q+1 respectively. This mathematical derivation supports the domain-wide claim; four printed cases only illustrate it.

### Step by step: contracts, checked inputs, and a formula proved for every input

This part takes the section above one idea at a time: what a contract is and how to write one; the batch-count formula worked by hand, proved for every valid input, and compared with a float computation that goes wrong; and the input checks, line by line, with every rejected input shown failing for real.

#### Idea 1: a contract says what may go in, what comes out, and what else happens

**Say it aloud.** Say "the precondition is that batch_size is a positive integer" for something that must be true before the call. Say "the postcondition is that the result is the smallest count of batches that covers all the records" for something the function promises about its result. Read `"""Return required batches for a nonnegative integer record count."""` as "docstring: return required batches for a nonnegative integer record count".

**How to think about it.** A contract has three parts, and you write a sentence for each before writing the body.

1. *Preconditions: which inputs are permitted?* Type, range and meaning. Here: `records` is an integer, 0 or more; `batch_size` is an integer, 1 or more.
2. *Postconditions: what is true of the result?* Here: the result `b` is the smallest nonnegative integer with `b * batch_size >= records`.
3. *Effects: what else changes?* Here: nothing. No argument is mutated, nothing is printed.

Then two more questions.

4. *What happens when a precondition is broken?* Either the function checks and reports (it raises an exception), or the contract says the caller must guarantee the input. The second option leaves a broken input to produce a wrong number or a confusing error from deep inside the body.
5. *Where is the contract written down?* In the **docstring**. The tutorial: "The first statement of the function body can optionally be a string literal; this string literal is the function's documentation string, or *docstring*" ([Tutorial: Defining Functions](https://docs.python.org/3.13/tutorial/controlflow.html#defining-functions)). Python stores it on the function object as `__doc__`, "The function's documentation string, or `None` if unavailable" ([Data model: function.\_\_doc\_\_](https://docs.python.org/3.13/reference/datamodel.html#function.__doc__)). A docstring is text. Python does not check that the body does what the text says.

Why the postcondition is a ceiling. The **ceiling** of a number is the smallest integer that is greater than or equal to it: the ceiling of 2.25 is 3, the ceiling of 2 is 2. The condition `b * batch_size >= records` is the same as `b >= records / batch_size` when `batch_size` is positive (dividing both sides of an inequality by a positive number keeps its direction). The smallest integer `b` that is at least `records / batch_size` is, by definition, the ceiling of `records / batch_size`.

**By hand, every step.** Find the batch count for 9 records in batches of 4 directly from the postcondition, with no formula. A **batch** is a group of records processed together; the last batch may be smaller.

1. Try `b = 0`: `0 * 4 = 0`. Is `0 >= 9`? No. Zero batches hold no records.
2. Try `b = 1`: `1 * 4 = 4`. Is `4 >= 9`? No.
3. Try `b = 2`: `2 * 4 = 8`. Is `8 >= 9`? No. One record is still left over.
4. Try `b = 3`: `3 * 4 = 12`. Is `12 >= 9`? Yes. Three batches have room for 12 records.
5. The smallest `b` that passed is 3. The batches hold 4, 4 and 1 records.

Check by the ceiling: `9 / 4 = 2.25`, and the smallest integer at or above 2.25 is 3. The two routes agree.

**In Python, line by line.** The search above, written as a function with a `while` loop (lesson 032), and the docstring read back from the function object.

<!-- run:034-16 -->
```python
def batch_count_by_search(records, batch_size):
    """Return the smallest b with b * batch_size >= records, by trying b = 0, 1, 2, ..."""
    b = 0
    while b * batch_size < records:
        b = b + 1
    return b

for records in (0, 8, 9):
    print(records, "records in batches of 4 need", batch_count_by_search(records, 4), "batches")
print(10, "records in batches of 3 need", batch_count_by_search(10, 3), "batches")
print("docstring:", batch_count_by_search.__doc__)
```
<!-- out:034-16 -->
```text
0 records in batches of 4 need 0 batches
8 records in batches of 4 need 2 batches
9 records in batches of 4 need 3 batches
10 records in batches of 3 need 4 batches
docstring: Return the smallest b with b * batch_size >= records, by trying b = 0, 1, 2, ...
```

- The loop keeps an invariant (lesson 032): every count below `b` is too small. It stops at the first `b` with `b * batch_size >= records`, which is the postcondition word for word.
- The four results are 0, 2, 3 and 4: the section's expected values, computed here straight from the definition.
- `__doc__` prints the docstring. Python kept the text and did nothing else with it.

#### Idea 2: the integer formula, by hand and proved for every valid input

**Say it aloud.** Read `(records + batch_size - 1) // batch_size` as "open bracket records plus batch size minus one close bracket, floor-divided by batch size". By meaning: "add one less than a full batch, then count the full batches". Read `//` as "floor-divided by" or "integer-divided by".

**How to think about it.** `//` is floor division (lesson 031): it gives the quotient rounded down to an integer. The language reference: "Division of integers yields a float, while floor division of integers results in an integer" ([Expressions: Binary arithmetic operations](https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations)). Rounding down is the wrong direction for counting batches: `9 // 4` is 2, and 2 batches hold only 8 records. The formula repairs the direction by adding `batch_size - 1` first. The questions:

1. *What does the added `batch_size - 1` do?* It is the largest amount that cannot by itself complete a batch. If the records already fill whole batches, adding it does not reach the next multiple, and the count is unchanged. If there is any remainder at all, even 1, adding it reaches or passes the next multiple, and the count goes up by one.
2. *Why not `math.ceil(records / batch_size)`?* The `/` produces a float, and a float holds only about 16 significant decimal digits. For very large integers the quotient is rounded before the ceiling is taken. Integer arithmetic in Python is exact: "Integers have unlimited precision" ([Built-in Types: Numeric Types](https://docs.python.org/3.13/library/stdtypes.html#numeric-types-int-float-complex)).
3. *How do I know it is right for every input, not only the ones I tried?* By a proof with two cases, which is the content of the section's last paragraph.

**By hand, every step.** First the four printed cases with `batch_size = 4` or 3.

| `records` | `batch_size` | `records + batch_size - 1` | floor-divided by `batch_size` | Check: batches hold |
|---|---|---|---|---|
| 0 | 4 | `0 + 3 = 3` | `3 // 4 = 0` | nothing to hold |
| 8 | 4 | `8 + 3 = 11` | `11 // 4 = 2` | 4, 4 |
| 9 | 4 | `9 + 3 = 12` | `12 // 4 = 3` | 4, 4, 1 |
| 10 | 3 | `10 + 2 = 12` | `12 // 3 = 4` | 3, 3, 3, 1 |

Each floor division in full: `3 // 4`: 4 goes into 3 zero times. `11 // 4`: `4 * 2 = 8` and `4 * 3 = 12` is too big, so 2. `12 // 4 = 3` exactly. `12 // 3 = 4` exactly.

Now the proof. Write `n` for `records` and `s` for `batch_size`, with `n >= 0` and `s >= 1`.

1. Divide `n` by `s` with remainder: there is exactly one pair of integers `q` and `r` with `n = q * s + r` and `0 <= r < s`. (`q` is `n // s` and `r` is `n % s`; lesson 031. For 9 and 4: `9 = 2 * 4 + 1`.)
2. Substitute into the formula's numerator: `n + s - 1 = q * s + r + s - 1 = q * s + (r + s - 1)`.
3. Case `r = 0`. The numerator is `q * s + (s - 1)`. Since `0 <= s - 1 < s`, this is `q` full groups of `s` and a remainder `s - 1` that is less than `s`. Floor division by `s` gives `q`. The need: `n = q * s` records fill exactly `q` batches. The formula gives `q`. Correct.
4. Case `r > 0`, so `1 <= r <= s - 1`. Write the numerator as `q * s + s + (r - 1) = (q + 1) * s + (r - 1)`. Since `0 <= r - 1 <= s - 2 < s`, this is `q + 1` full groups and a remainder less than `s`. Floor division by `s` gives `q + 1`. The need: `q` batches hold `q * s < n` records, which is not enough, and `q + 1` batches hold `(q + 1) * s > n`. The formula gives `q + 1`. Correct.
5. Every valid input falls in exactly one of the two cases, so the formula is correct for every valid input.

Check the proof's two cases on numbers: `n = 8, s = 4`: `q = 2, r = 0`, result `q = 2`. `n = 9, s = 4`: `q = 2, r = 1`, result `q + 1 = 3`. Both match the table.

**Picture.** The horizontal axis is the number of records, from 0 to 13. The vertical axis is a count of batches. The dashed grey line is the exact quotient, records divided by 4, which is usually not a whole number. Each blue dot is `batch_count` for that number of records. Follow the dots from the left: one dot at height 0 for zero records, then four dots at height 1 (records 1 to 4), four at height 2 (records 5 to 8), four at height 3 (records 9 to 12), and the dot for 13 at height 4. Every dot is on or above the dashed line, and never a full unit above it. The dots touch the line exactly where the records fill whole batches: 0, 4, 8, 12. Those four dots are marked with orange squares. Conclude: the formula rounds the quotient up to the next whole number, and leaves it alone when it is already whole.

![Dots showing the batch count for zero to thirteen records with batch size four, rising in steps of one above a dashed line showing records divided by four, and touching that line at zero, four, eight and twelve](../../figures/034_batch_count.png)

**In Python, line by line.** The formula against the search for many inputs; then against the float route for one large input.

<!-- run:034-17 -->
```python
import math

def batch_count_formula(records, batch_size):
    return (records + batch_size - 1) // batch_size

def batch_count_by_search(records, batch_size):
    b = 0
    while b * batch_size < records:
        b = b + 1
    return b

checked = 0
disagreements = 0
for batch_size in range(1, 41):
    for records in range(0, 2001):
        checked = checked + 1
        if batch_count_formula(records, batch_size) != batch_count_by_search(records, batch_size):
            disagreements = disagreements + 1
print("pairs checked:", checked, " disagreements:", disagreements)

records = 10**16 + 1
print("exact integers:", batch_count_formula(records, 1))
print("through a float:", math.ceil(records / 1))
print("the float itself:", records / 1)
```
<!-- out:034-17 -->
```text
pairs checked: 80040  disagreements: 0
exact integers: 10000000000000001
through a float: 10000000000000000
the float itself: 1e+16
```

- The double loop compares the formula with the definition-based search for every batch size from 1 to 40 and every record count from 0 to 2000: 80,040 pairs, no disagreement. This supports the proof. It does not replace it: the loop covers a finite range, the proof covers every valid input.
- For 10,000,000,000,000,001 records in batches of 1, the answer is that same number. The integer formula gives it. The float route gives 10,000,000,000,000,000: one batch short. The last line shows why: `records / 1` is the float `1e+16`; the final digit was lost in the conversion to a float, before `math.ceil` ran. (`math.ceil(x)` is "the smallest integer greater than or equal to x", [math.ceil](https://docs.python.org/3.13/library/math.html#math.ceil).)

**Common mistake.** Counting batches with plain floor division, `records // batch_size`. It is right whenever the records fill whole batches, which is how test data is often chosen (64 records, batch size 8). With 9 records and batch size 4 it gives 2, and the last record is never processed. The symptom is a count of processed examples slightly below the dataset size, or the final partial batch missing from an average. Notice it by testing one input with a remainder and the input 0. The repair is the ceiling formula.

#### Idea 3: checking the preconditions and raising `ValueError`

**Say it aloud.** Read `if type(records) is not int or records < 0:` as "if the type of records is not int, or records is less than zero". Read `raise ValueError("records must be a nonnegative integer")` as "raise ValueError with the message records must be a nonnegative integer": "raise an exception reporting that an argument's value is not acceptable". In this `batch_count` function no local handler catches it, so it leaves the call.

**How to think about it.** The `raise` statement: "The `raise` statement allows the programmer to force a specified exception to occur" ([Tutorial: Raising Exceptions](https://docs.python.org/3.13/tutorial/errors.html#raising-exceptions)). It interrupts normal execution and searches for a matching exception handler. A `try`/`except` inside the same function can handle it, after which execution continues after that block. This `batch_count` function has no local handler, so its exception leaves the function without a return value. A handler in its caller, or in a caller further up the call stack, can catch it. If no handler is found, the exception stops this program. `ValueError` is the standard choice for a bad argument value: "Raised when an operation or function receives an argument that has the right type but an inappropriate value" ([Built-in Exceptions: ValueError](https://docs.python.org/3.13/library/exceptions.html#ValueError)). The section's function uses `ValueError` for a wrong type as well, to keep one kind of error for "this input is outside the contract"; many libraries use `TypeError` for the wrong-type case.

Read each guard as three questions.

1. *What does `type(records) is not int` test?* Whether the object's type is exactly `int`. `type(x)` gives the type of an object ("With one argument, return the type of an object", [Built-in Functions: type](https://docs.python.org/3.13/library/functions.html#type)), and `is not` is the identity test negated.
2. *Why is the type test first?* Because of how `or` works: "The expression `x or y` first evaluates *x*; if *x* is true, its value is returned; otherwise, *y* is evaluated and the resulting value is returned" ([Expressions: Boolean operations](https://docs.python.org/3.13/reference/expressions.html#boolean-operations)). When the type is wrong, the left side is `True` and the right side, `records < 0`, is never evaluated. That matters: comparing the text `"8"` with 0 would itself raise a `TypeError`. Skipping the evaluation of the right side is called **short-circuit** evaluation.
3. *Why does it reject `True`?* A **class** defines a type of object. A **subclass** is a more specific type derived from another class. `isinstance(value, int)` accepts an `int` or an instance of any subclass of `int`; `type(value) is int` accepts only the exact type. In Python, `bool` is a kind of integer: "The `bool` class is a subclass of `int`" ([Built-in Functions: bool](https://docs.python.org/3.13/library/functions.html#bool)), and `True == 1`. A test with `isinstance(records, int)` would accept `True` as one record. The exact test `type(records) is not int` rejects it, because the type of `True` is `bool`, not `int`. The section calls this choice intentional: a truth value passed as a record count is almost certainly a mistake.

**By hand, every step.** Classify six inputs by walking the two guards.

| `(records, batch_size)` | Guard 1: type not int? | Guard 1: `records < 0`? | Guard 2: type not int? | Guard 2: `batch_size <= 0`? | Outcome |
|---|---|---|---|---|---|
| `(0, 3)` | no | no | no | no | returns `(0 + 2) // 3 = 0` |
| `(7, 3)` | no | no | no | no | returns `(7 + 2) // 3 = 3` |
| `(7, 0)` | no | no | no | yes | raises: batch_size must be a positive integer |
| `(True, 3)` | yes | not evaluated | — | — | raises: records must be a nonnegative integer |
| `(-5, 4)` | no | yes | — | — | raises: records must be a nonnegative integer |
| `("8", 4)` | yes | not evaluated | — | — | raises: records must be a nonnegative integer |

1. `(0, 3)` and `(7, 3)` pass both guards. `2 // 3 = 0` and `9 // 3 = 3`.
2. `(7, 0)`: guard 1 passes. In guard 2 the type is `int`, so the right side is evaluated: `0 <= 0` is true. The function raises.
3. `(True, 3)`: `type(True)` is `bool`, which is not `int`. The left side is true, the right side is skipped, and the function raises.
4. `(-5, 4)`: the type is `int`; `-5 < 0` is true. Raises.
5. `("8", 4)`: the type is `str`. The left side is true, so `"8" < 0` is never evaluated. Raises with the function's own message.

The first four rows are the section's Exercise 6.

**In Python, line by line.** First the function with no checks, to see what a broken precondition does when nobody checks it. Then the section's function. `Exception` is a base class for many errors, including `TypeError` and `ZeroDivisionError`. `except Exception as error:` catches either because a handler also matches subclasses of its named type. Here that broad handler prints several failures for comparison; it does not repair their causes. Lesson 035 teaches how to choose a narrower handler.

<!-- run:034-18 -->
```python
def batch_count_unchecked(records, batch_size=4):
    return (records + batch_size - 1) // batch_size

print("UNCHECKED")
for arguments in [(7, 0), (-5, 4), ("8", 4), (7.5, 4), (True, 3)]:
    try:
        print("  ", arguments, "->", batch_count_unchecked(*arguments))
    except Exception as error:
        print("  ", arguments, "->", type(error).__name__, "-", error)

def batch_count(records, batch_size=4):
    """Return required batches for a nonnegative integer record count."""
    if type(records) is not int or records < 0:
        raise ValueError("records must be a nonnegative integer")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    return (records + batch_size - 1) // batch_size

print("CHECKED")
for arguments in [(0, 3), (7, 3), (7, 0), (-5, 4), ("8", 4), (7.5, 4), (True, 3)]:
    try:
        print("  ", arguments, "->", batch_count(*arguments))
    except ValueError as error:
        print("  ", arguments, "->", type(error).__name__, "-", error)

answer = "unchanged"
try:
    answer = batch_count(7, 0)
except ValueError as error:
    print("assignment interrupted:", error)
print("answer is still:", answer)

def handled_here():
    try:
        raise ValueError("bad")
    except ValueError as error:
        print("handled inside the function:", error)
    return 7

print("after its local handler, the function returns:", handled_here())
```
<!-- out:034-18 -->
```text
UNCHECKED
   (7, 0) -> ZeroDivisionError - integer division or modulo by zero
   (-5, 4) -> -1
   ('8', 4) -> TypeError - can only concatenate str (not "int") to str
   (7.5, 4) -> 2.0
   (True, 3) -> 1
CHECKED
   (0, 3) -> 0
   (7, 3) -> 3
   (7, 0) -> ValueError - batch_size must be a positive integer
   (-5, 4) -> ValueError - records must be a nonnegative integer
   ('8', 4) -> ValueError - records must be a nonnegative integer
   (7.5, 4) -> ValueError - records must be a nonnegative integer
   (True, 3) -> ValueError - records must be a nonnegative integer
assignment interrupted: batch_size must be a positive integer
answer is still: unchanged
handled inside the function: bad
after its local handler, the function returns: 7
```

- The loop variable `arguments` is a tuple, and `batch_count(*arguments)` passes its items as separate positional arguments: for `(7, 0)` it is the call `batch_count(7, 0)`. The star in a call means "unpack this sequence into arguments".
- UNCHECKED, `(7, 0)`: `ZeroDivisionError`. An error is raised, and its message speaks of division, not of batch sizes.
- UNCHECKED, `(-5, 4)`: returns `-1`. No error at all: a negative number of batches flows on into the program. This is the dangerous kind.
- UNCHECKED, `("8", 4)`: a `TypeError` about concatenating `str` and `int`, from inside the formula. UNCHECKED, `(7.5, 4)`: returns the float `2.0`, which is wrong (7.5 records is not meaningful, and a count should be an integer). UNCHECKED, `(True, 3)`: returns 1, treating `True` as one record.
- CHECKED: the two valid inputs return 0 and 3. Every other input raises `ValueError` with a message that names the parameter and the rule. Nothing wrong passes silently.
- The later assignment starts with `answer` bound to `"unchanged"`. `batch_count(7, 0)` raises before supplying a value, so the assignment never rebinds `answer`; it does not set it to `None`.
- `handled_here` catches its own `ValueError`, prints its message and continues after the `try`/`except` block. The final `return 7` still runs. Raising an exception does not by itself mean the function must end.

**Common mistake.** Putting the range test before the type test: `if records < 0 or type(records) is not int:`. For the text `"8"`, the left side `"8" < 0` is evaluated first and raises `TypeError: '<' not supported between instances of 'str' and 'int'`, so the caller sees a comparison error from inside the guard, and the function's own message is never produced. Notice it by testing each guard with a value of the wrong type. The repair is the section's order: type first, then range, joined by `or` so that the second test is skipped when the first is true.

**Why a researcher cares.** Each pointer below was checked by opening the file.

- *The same ceiling in this repository.* [code/00_foundations.py](../../../code/00_foundations.py) line 428 computes the number of training steps as `epochs * math.ceil(n / batch)`: the number of batches per pass over the data is the ceiling of records over batch size. For dataset sizes far below 10^15 the float route and the integer formula agree; the snippet above shows where they stop agreeing.
- *A precondition stated in code.* [code/transformer.py](../../../code/transformer.py) line 85 is `assert d_model % n_heads == 0, "d_model must be divisible by n_heads"`. With assertions enabled, `assert condition, message` raises `AssertionError(message)` when the condition is false. Python omits assertions under `-O` or `-OO`, its command-line optimization options. The [assert reference](https://docs.python.org/3.13/reference/simple_stmts.html#the-assert-statement) documents this limit (accessed 2026-12-08). Use an explicit `if` and `raise`, as in `batch_count`, for validation that must always run. The model's width must split evenly across attention heads, and the check sits near the start of `__init__`, the method that initializes a new model object: immediately after `super().__init__()` initializes its base-class state, and before this method builds its layers.

What goes wrong in real research without contracts: a batch size of 0 from a mistyped configuration surfaces as a division error far from the configuration file; a record count of -1, used by some code to mean "unknown", flows through arithmetic and produces a negative step count and a training loop that runs zero times with no message; a count read from a file as the text `"64"` is repeated or concatenated where it should be multiplied. A check at the boundary turns each of these into one clear message at the place where the bad value entered.

## Multiple results and explicit scientific meaning

A function can return a tuple of related results. `return total, count` returns one tuple object containing two values; a caller can unpack it. This is useful when an average needs both numerator and denominator. Do not return only a formatted string if later calculations need numbers. Formatting can be a separate reporting operation.

Parameter names and units are part of the contract. A function receiving time in seconds should not silently interpret one call's input as milliseconds. A **type annotation**, such as `duration: float` in a parameter or `-> float` after a function header, can communicate expected types to readers and analysis tools. Ordinary Python does not enforce such annotations automatically. They also do not encode physical units or prove that the value is finite.

Avoid hiding model assumptions inside a generic name such as `calculate`. Prefer a name describing the quantity, then document the domain and interpretation. For instance, “mean training loss over a nonempty validated batch” states more than “compute score.” Include whether input collections are mutated and whether returned objects share their contents.

For a floating-point input, `math.isfinite(value)` after `import math` checks that the value is neither an infinity nor NaN, the floating-point “not a number” value. Built-in integers are finite, although a contract may additionally bound their size. Use type checks before operations that assume a number. Chapter 035 develops failure handling, and lesson 036 applies these checks to external data.

### Step by step: returning several values, annotations, units, and finite numbers

This part takes the section above one idea at a time: a function that returns two values as one tuple, and how the caller unpacks it; what a type annotation is and what it does not do; why units belong in names; and the finiteness check.

#### Idea 1: `return total, count` returns one tuple; the caller unpacks it

**Say it aloud.** Read `return total, count` as "return total comma count": "return one tuple holding total and count". Read `total, count = sum_and_count(values)` as "total comma count is assigned sum_and_count of values": "call the function, then unpack the returned pair into the two names, in order".

**How to think about it.** A call that returns normally evaluates to one object; a call whose exception escapes raises instead. To hand back two results, the function packs them into one tuple. A **tuple** is an ordered collection, like a list, that cannot be changed after it is built (lesson 033 used tuples as dictionary keys). The comma makes the tuple; the round brackets are optional here. The tutorial's words for both directions: "The statement `t = 12345, 54321, 'hello!'` is an example of *tuple packing*: the values `12345`, `54321` and `'hello!'` are packed together in a tuple. The reverse operation is also possible", and of `x, y, z = t`: "This is called, appropriately enough, *sequence unpacking* and works for any sequence on the right-hand side" ([Tutorial: Tuples and Sequences](https://docs.python.org/3.13/tutorial/datastructures.html#tuples-and-sequences)).

The questions:

1. *How many values does the function return, and in what order?* The order is part of the contract: `(total, count)` is not `(count, total)`.
2. *Does the caller unpack into the same number of names?* Unpacking requires as many names on the left as items in the tuple; otherwise `ValueError`.
3. *Are the results numbers that later code can use?* The section's warning: do not return only a formatted string such as `"mean = 4.0"`. Text cannot be averaged, compared or plotted without being taken apart again. Return numbers; format them in a separate reporting step.
4. *What about an empty input?* The sum of no numbers is 0 and the count is 0, so `(0, 0)` is a sensible documented result. A mean needs `total / count`, and division by a zero count is undefined. The mean function must decide: reject the empty input, or return a documented "missing" result. (This is the section's Exercise 7.)

**By hand, every step.** Trace `total, count = sum_and_count([2, 4, 6])` and then a mean.

1. Call: frame `values` → the list `[2, 4, 6]`.
2. `total = 0`, `count = 0` in the frame.
3. Loop, first item 2: `total = 0 + 2 = 2`, `count = 0 + 1 = 1`.
4. Second item 4: `total = 2 + 4 = 6`, `count = 1 + 1 = 2`.
5. Third item 6: `total = 6 + 6 = 12`, `count = 2 + 1 = 3`.
6. `return total, count` builds the tuple `(12, 3)` and returns that one object.
7. In the caller, the tuple `(12, 3)` is unpacked: the module's `total` → 12, the module's `count` → 3. These are new global names; the function's local `total` and `count` went away with its frame.
8. Mean: `total / count = 12 / 3 = 4.0`.

For the empty list: the loop body never runs, the function returns `(0, 0)`, and a mean computed without a check would evaluate `0 / 0`.

**In Python, line by line.**

<!-- run:034-19 -->
```python
def sum_and_count(values):
    """Return (total, count) for a list of numbers; (0, 0) for an empty list. Does not mutate values."""
    total = 0
    count = 0
    for value in values:
        total = total + value
        count = count + 1
    return total, count

result = sum_and_count([2, 4, 6])
print("the call returns one object:", result, " of type", type(result).__name__)
total, count = sum_and_count([2, 4, 6])
print("unpacked:", total, count, " mean:", total / count)

try:
    only = sum_and_count([])
    print("empty input returns", only)
    print(only[0] / only[1])
except ZeroDivisionError as error:
    print("mean of nothing, unchecked:", type(error).__name__, "-", error)

def mean(values):
    """Return the arithmetic mean of a nonempty list of numbers. Raises ValueError for an empty list."""
    total, count = sum_and_count(values)
    if count == 0:
        raise ValueError("mean of an empty collection is undefined")
    return total / count

print("mean:", mean([2, 4, 6]))
try:
    mean([])
except ValueError as error:
    print("mean of nothing, checked:", type(error).__name__, "-", error)

try:
    a, b, c = sum_and_count([2, 4, 6])
except ValueError as error:
    print("wrong number of names:", type(error).__name__, "-", error)

def report_bug(values):
    total, count = sum_and_count(values)
    return f"mean = {total / count}"

try:
    print(report_bug([2, 4, 6]) + 1)
except TypeError as error:
    print("a formatted string is not a number:", type(error).__name__, "-", error)

count, total = sum_and_count([2, 4, 6])
print("reversed names: count =", count, " total =", total)
print("wrong mean total / count:", total / count)
print("second reversal count / total:", count / total)
```
<!-- out:034-19 -->
```text
the call returns one object: (12, 3)  of type tuple
unpacked: 12 3  mean: 4.0
empty input returns (0, 0)
mean of nothing, unchecked: ZeroDivisionError - division by zero
mean: 4.0
mean of nothing, checked: ValueError - mean of an empty collection is undefined
wrong number of names: ValueError - not enough values to unpack (expected 3, got 2)
a formatted string is not a number: TypeError - can only concatenate str (not "int") to str
reversed names: count = 12  total = 3
wrong mean total / count: 0.25
second reversal count / total: 4.0
```

- `result` is `(12, 3)`, and its type is `tuple`: one object came back.
- Unpacking gives 12 and 3, and the mean is 4.0.
- The empty list returns `(0, 0)`. Dividing its parts raises `ZeroDivisionError`: an accurate error with a message about division, not about the data.
- `mean` checks `count == 0` first and raises a `ValueError` whose message states the real problem.
- Unpacking a pair into three names fails: `not enough values to unpack (expected 3, got 2)`.
- `report_bug` returns text. Adding 1 to it fails. A caller that needs the number would have to cut it back out of the string.
- The reversed unpacking assigns 12 to `count` and 3 to `total`. `total / count` then gives 0.25. Reversing the division too gives 4.0, hiding the first mistake for this calculation.

**Common mistake.** Unpacking in the wrong order: `count, total = sum_and_count(values)`. Nothing fails; both are numbers. For `[2, 4, 6]`, the returned pair is `(12, 3)`, so the reversed unpacking binds `count` to 12 and `total` to 3. If the caller still uses the intended formula `total / count`, it computes `3 / 12 = 0.25` instead of `12 / 3 = 4.0`. Computing `count / total` after that reversed unpacking would give 4.0 by cancelling the first mistake. Notice it by reading the function's `return` line beside the unpacking line, and by testing with an input whose total and count differ clearly. The repair is to match the documented order.

#### Idea 2: annotations inform readers and tools; Python does not enforce them

**Say it aloud.** Read `def square(x: float) -> float:` as "def square of x, annotated float, returning float". By meaning: "define square; the author states that x is expected to be a float and that the result is a float". Say "annotated as float". Do not say "x must be a float" or "x is converted to a float".

**How to think about it.** The glossary: a function annotation is "An annotation of a function parameter or return value" and "Function annotations are usually used for type hints" ([Glossary: function annotation](https://docs.python.org/3.13/glossary.html#term-function-annotation)). The tutorial says where they go and what they do: "Annotations are stored in the `__annotations__` attribute of the function as a dictionary and have no effect on any other part of the function" ([Tutorial: Function Annotations](https://docs.python.org/3.13/tutorial/controlflow.html#function-annotations)). And the `typing` documentation: "The Python runtime does not enforce function and variable type annotations. They can be used by third party tools such as type checkers, IDEs, linters, etc." ([typing](https://docs.python.org/3.13/library/typing.html)). The **runtime** is Python while it is running your program.

So ask three separate questions of any annotated function.

1. *What does the annotation claim?* An expected type.
2. *What checks it?* Nothing, while the program runs. A separate tool may, before the program runs.
3. *What does it leave out?* The range (positive? finite?), the unit (seconds? milliseconds?), and whether the body is correct. Those need validation code, good names and tests.

**By hand, every step.** Predict three calls of `def square(x: float) -> float: return x * x`.

1. `square(3.0)`: `3.0 * 3.0 = 9.0`. A float in, a float out, as annotated.
2. `square(3)`: the argument is an `int`, not a `float`. Nothing checks. `3 * 3 = 9`, an `int`. The return annotation said `float`; the function returned an `int`; nothing complains.
3. `square("ab")`: nothing checks at the call. The body runs `"ab" * "ab"`. Text cannot be multiplied by text: `TypeError`, raised by the multiplication inside the body, not by the annotation.

**In Python, line by line.**

<!-- run:034-20 -->
```python
def square(x: float) -> float:
    return x * x

print("annotations are stored:", square.__annotations__)
print(square(3.0), type(square(3.0)).__name__)
print(square(3), type(square(3)).__name__)
try:
    square("ab")
except TypeError as error:
    print("the body fails, not the annotation:", type(error).__name__, "-", error)

def square_wrong(x: float) -> float:
    return x + x

print("a wrong body with the same annotations:", square_wrong(3.0))
```
<!-- out:034-20 -->
```text
annotations are stored: {'x': <class 'float'>, 'return': <class 'float'>}
9.0 float
9 int
the body fails, not the annotation: TypeError - can't multiply sequence by non-int of type 'str'
a wrong body with the same annotations: 6.0
```

- `__annotations__` is a dictionary: the parameter `x` and the special key `return`, each mapped to the type `float`. The annotations are stored and nothing more.
- `square(3.0)` gives `9.0`, a float. `square(3)` gives `9`, an int: the annotation did not convert or reject anything.
- `square("ab")` fails inside the body with a message about multiplying a sequence.
- `square_wrong` has the same annotations and adds where it should multiply. It returns 6.0 for 3.0. Every annotation is satisfied and the result is wrong. Annotations say nothing about correctness. This is the section's Exercise 8.

#### Idea 3: units and finiteness are part of the contract, and only code can check them

**Say it aloud.** Read `math.isfinite(value)` as "math dot is-finite of value": "is this number neither an infinity nor NaN?" Say "NaN" as the three letters, or "nan" to rhyme with "can"; it stands for "not a number".

**How to think about it.** Two kinds of meaning that a type cannot carry.

1. *Units.* `duration: float` does not say seconds or milliseconds. A call with 1500 meaning milliseconds, given to a function that assumes seconds, computes with a number 1000 times too large and raises nothing. The defence is in the names: a parameter called `duration_s`, a function called `speed_m_per_s`. Then the call `speed_m_per_s(distance_m=300.0, duration_s=1.5)` can be checked by reading it.
2. *Finiteness.* Floats include three special values (lesson 031 introduced floats): positive infinity, negative infinity, and NaN, the result of an undefined operation such as infinity minus infinity. NaN propagates through the additions and divisions used here. Order comparisons (`<`, `<=`, `>`, `>=`) and equality (`==`) between a float NaN and a number are false, including `nan == nan`; inequality (`!=`) is true, including `nan != nan`. So a guard such as `if value < 0:` does not catch it. The check is `math.isfinite(x)`, documented as "Return `True` if *x* is neither an infinity nor a NaN, and `False` otherwise" ([math.isfinite](https://docs.python.org/3.13/library/math.html#math.isfinite)).

The order of checks matters, as in the previous part: test the type first. `math.isfinite` applied to text raises its own `TypeError`.

**By hand, every step.** Predict what a mean function with a "no negative values" guard does with the list `[1.0, nan, 3.0]`, where `nan` stands for the NaN value.

1. Guard for the first item: `1.0 < 0` is false. Accepted.
2. Guard for the second item: `nan < 0` is false, because order comparisons with float NaN are false. Accepted, wrongly.
3. Guard for the third item: `3.0 < 0` is false. Accepted.
4. Sum: `1.0 + nan` is NaN. `nan + 3.0` is NaN. The total is NaN.
5. Mean: `nan / 3` is NaN. The function returns NaN. No error was raised anywhere.

With a finiteness check added before the nonnegativity check, step 2 raises `ValueError` and names the bad item.

**The numeric limits of this example.** The checked mean below uses float arithmetic. It accepts only a built-in list of built-in `int` or `float` items, not `bool`, and requires each item to lie within finite float range and the computed float total to remain finite. These are explicit limits of this implementation. A Python integer can be finite yet too large to convert to float. `sys.float_info.max` is "The maximum representable positive finite float" ([Python 3.13 sys documentation](https://docs.python.org/3.13/library/sys.html#sys.float_info), accessed 2026-12-08); comparing an integer to this bound does not convert that integer to float. The guard uses `abs(value)`, read "absolute value of value": its distance from zero. For example, `abs(-7)` and `abs(7)` both give 7. This lets one comparison with the positive maximum reject magnitudes that are too large on either side of zero; it does not make a negative input acceptable. See [lesson 003](../01_foundations/003_signed_numbers_and_order.md) for absolute value and [the Python definition of `abs`](https://docs.python.org/3.13/library/functions.html#abs) (accessed 2026-12-08). After validation, `[float(value) for value in values]` builds a new list of floats, and `sum` adds those floats. Even finite items can overflow during addition. The extra total check catches that case before division. Integers may also round during conversion: this function promises a float approximation, not an exact rational mean.

**In Python, line by line.**

<!-- run:034-21 -->
```python
import math
import sys

nan = float("nan")
inf = float("inf")
print("nan < 0:", nan < 0, " nan >= 0:", nan >= 0, " nan == nan:", nan == nan, " nan != nan:", nan != nan)
print("isfinite:", math.isfinite(3.5), math.isfinite(7), math.isfinite(nan), math.isfinite(inf))

def mean_nonnegative_bug(values):
    for value in values:
        if value < 0:
            raise ValueError("values must be nonnegative")
    return sum(values) / len(values)

print("BUG  ", mean_nonnegative_bug([1.0, nan, 3.0]))

def mean_nonnegative(values):
    """Return a float mean; require a nonempty list, nonnegative int/float items
    (not bool) within finite float range, and a finite float total.
    Raise ValueError for inputs outside this contract; do not mutate values.
    """
    if type(values) is not list:
        raise ValueError("values must be a list")
    if len(values) == 0:
        raise ValueError("values must be nonempty")
    for position, value in enumerate(values):
        if type(value) is not int and type(value) is not float:
            raise ValueError(f"item {position} is not an int or float")
        if type(value) is int and abs(value) > sys.float_info.max:
            raise ValueError(f"item {position} is outside float range")
        if not math.isfinite(value):
            raise ValueError(f"item {position} is not finite")
        if value < 0:
            raise ValueError(f"item {position} is negative")
    total = sum([float(value) for value in values])
    if not math.isfinite(total):
        raise ValueError("the float total must be finite")
    return total / len(values)

print("FIXED", mean_nonnegative([1.0, 2.0, 3.0]))
for label, bad in (
    ('[1.0, nan, 3.0]', [1.0, nan, 3.0]),
    ('[1.0, inf]', [1.0, inf]),
    ('[1.0, "2"]', [1.0, "2"]),
    ('[1.0, -2.0]', [1.0, -2.0]),
    ('[]', []),
    ('42', 42),
    ('(1, 2)', (1, 2)),
    ('[10**309]', [10**309]),
    ('[1e308, 1e308]', [1e308, 1e308]),
    ('[10**308, 10**308]', [10**308, 10**308]),
):
    try:
        mean_nonnegative(bad)
    except ValueError as error:
        print("  rejected", label, "-", error)

def speed_m_per_s(distance_m: float, duration_s: float) -> float:
    return distance_m / duration_s

print("seconds:", speed_m_per_s(distance_m=300.0, duration_s=1.5))
print("milliseconds passed by mistake:", speed_m_per_s(distance_m=300.0, duration_s=1500.0))
```
<!-- out:034-21 -->
```text
nan < 0: False  nan >= 0: False  nan == nan: False  nan != nan: True
isfinite: True True False False
BUG   nan
FIXED 2.0
  rejected [1.0, nan, 3.0] - item 1 is not finite
  rejected [1.0, inf] - item 1 is not finite
  rejected [1.0, "2"] - item 1 is not an int or float
  rejected [1.0, -2.0] - item 1 is negative
  rejected [] - values must be nonempty
  rejected 42 - values must be a list
  rejected (1, 2) - values must be a list
  rejected [10**309] - item 0 is outside float range
  rejected [1e308, 1e308] - the float total must be finite
  rejected [10**308, 10**308] - the float total must be finite
seconds: 200.0
milliseconds passed by mistake: 0.2
```

- The first line: the order and equality checks are `False`, while `nan != nan` is `True`. NaN is neither below zero, nor at or above zero, nor equal to itself.
- `math.isfinite` is `True` for 3.5 and for the integer 7, and `False` for NaN and for infinity.
- BUG: the guard `value < 0` lets NaN through, and the function returns `nan`.
- FIXED: `enumerate(values)` gives each item together with its position (0, 1, 2, ...), so the message can say which item is bad. The function first checks that the container is a nonempty list. Each item then passes checks for type, float range, finiteness and nonnegativity. Finally the float total must be finite. Each bad input is rejected with a message that says why. In the test loop, `label` is a short text description and `bad` is the actual argument, so oversized integers need not be printed digit by digit.
- The two `speed_m_per_s` calls have valid floats and correct annotations. The second is wrong by a factor of 1000 because 1500 milliseconds was passed as seconds. Only the parameter name `duration_s`, visible in the call, gives a reader the chance to catch it.

**Common mistake.** Trusting a range check to catch NaN. `if loss < 0:` or `if loss > threshold:` are both false for NaN, so NaN passes every such guard and then poisons every average it enters. The symptom is `nan` in a results table, often many steps after the value was produced. Notice it by adding `math.isfinite` as its own check before any comparison. NumPy has the same check for whole arrays, `np.isfinite`.

**Why a researcher cares.** Each pointer below was checked by opening the file.

- *Tuple returns in the model.* In [code/transformer.py](../../../code/transformer.py), line 69 is `return attn @ v, attn`: the attention function returns a pair, the output and the attention weights. Line 104 unpacks it in the documented order: `out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)`. Unpacking in the other order would bind `out` to the weights, a tensor of a different shape, and the error would surface lines later.
- *Names that say what the quantity is.* The same file's line 336 is `def label_smoothed_loss(logits, target, eps=0.1, pad_idx=0):`. The name states the quantity, where a name such as `calculate` would not, and the parameter names say which input is the model's output and which is the reference.

What goes wrong in real research: a loss that became NaN at step 4,000 is averaged into a logged mean for the next thousand steps, because no check stopped it; a function returns `(loss, accuracy)` and a caller unpacks `accuracy, loss`, so the plotted "accuracy" falls during training; a timing function returns milliseconds and a caller divides by it as seconds. The checks that catch these are small: `math.isfinite` on every scalar that is logged; a test of each multi-value return with distinguishable values; units in names.

## Mental model

Think of a call as a temporary workspace containing parameter names and local names. It can return an object to its caller. Shared objects cross that boundary, so a workspace diagram must show references rather than imply every input was copied. A mathematical function suggests input-output dependence; Python functions can additionally read external state and cause effects unless their implementation and contract rule that out.

## Speaking the language

Read `def f(x)` as “define f with parameter x,” and `f(3)` as “call f with argument three.” Say “local rebinding,” “mutation of a shared object,” “precondition,” and “postcondition” when identifying the behavior promised by an operation.

## Translation practice

Translate “the smallest whole number of batches covering n records” into a ceiling relation with positive batch size, then the integer formula above. Repair “return displays the answer”: return supplies it to the caller; print displays text. Repair “the annotation checks the domain”: validation code or a caller's established precondition must enforce that domain.

## Exercises

1. Write a function definition returning `3x−2`. Give its argument and result in a call with x=4.
2. A function only executes `print(5)`. What value does its caller receive? How would you supply numeric five without printing?
3. In the scope example, why does assigning 99 to local scale not change the module-level scale?
4. A function calls `values.append(0)`. Does passing a list cause Python to copy it first? Explain the caller-visible effect.
5. Explain why a default `history=[]` can retain earlier calls' data. State what a None default fixes and what it does not guarantee.
6. Use the batch_count contract to classify inputs `(records,batch_size)` of `(0,3)`, `(7,3)`, `(7,0)`, and `(True,3)`.
7. Design the return value and empty-input policy of a function that reports both sum and count. How should a mean function use those results?
8. Does `def square(x: float) -> float:` ensure the caller supplies a float? Does it prove a returned value equals x squared?

## Worked solutions

1. The header is `def f(x):` and its indented body is `return 3 * x - 2`. Four is the argument in `f(4)`; the returned integer is ten.
2. The caller receives None after the effect of printing five. `return 5` supplies numeric five and produces no printed text by itself.
3. The parameter is a local name for that invocation. Rebinding it redirects that local name; it does not target the outer name with the same spelling.
4. No automatic copy occurs. The parameter refers to the supplied list, and the mutation appends zero to that list, visible through the caller's reference.
5. A default list is created once when the definition executes. None allows a fresh list to be created on omitted-input calls. An explicitly supplied list can still be mutated unless the function prevents that separately.
6. The first two are valid and return zero and three. A zero batch size violates the positive-size condition. True violates this API's strict integer-count type condition despite comparing equal to one.
7. Return `(total, count)`, allowing `(0,0)` for empty input if documented. A mean function must reject count zero or implement a separately specified missing-result policy before division.
8. Neither claim follows. Annotations communicate expectations; runtime input checks and the implementation determine behavior. Tests and mathematical reasoning supply evidence about correctness.

## Checkpoint

Specify and implement a function returning a new list containing the squares of supplied finite real numbers, leaving the input unchanged. State whether bool is allowed, what empty input returns, and what happens to a nonnumeric value. Trace the valid input `[−2,0,3]`, whose result is `[4,0,9]`, and explain how to test preservation of the original list. Then distinguish the contract, implementation, return value, effects, and evidence from that test.

[Previous lesson](033_collections_mutation_and_copying.md) · [Next lesson](035_errors_modules_and_testing.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you read or write a function.

1. **Is this line a definition or a call?** A `def` binds a name to a function object and runs no body. Parentheses after a name make a call.
2. **At this call, which parameter gets which argument?** By position from the left, then by keyword; defaults fill what is left. Write the new frame.
3. **What does the call return, and what does it do besides?** Find every `return` and every path that can raise. Reaching the end normally, or executing a bare `return`, returns `None`. An exception that escapes the function supplies no return value; an assignment waiting for that call does not complete. List the effects: printing, mutation of an argument, writing to a file.
4. **For each name the body reads: where is it found?** Local, then enclosing, then global, then built-in. A bare name assigned in the body is local throughout it unless declared `global` or `nonlocal`.
5. **Does the result depend on anything that is not an argument?** A global that is read, a default that was evaluated earlier, state kept in a mutable default.
6. **For each argument that is a list, dictionary, set, array or tensor: does the body change the object, or move the local name?** Changes to the object reach the caller. Rebinding does not.
7. **Is any default mutable, or computed from something that changes?** The default is built once, when the `def` runs.
8. **What is the contract?** Permitted inputs, promised result, effects. What happens for an input outside it: a clear error, a confusing error, or a silent wrong number?
9. **How do I confirm it?** Call twice with the same arguments and compare. Compare each argument with a copy made before the call. Test `result is argument`. Try one input at each edge of the contract: zero, empty, a remainder, a wrong type, NaN.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Optional parts switched by `None`.** [code/transformer.py](../../../code/transformer.py), line 49: `def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):`, with the test `if mask is not None:` on line 58.
- **A tuple returned and unpacked.** The same file, line 69: `return attn @ v, attn`, and line 104: `out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)`.
- **A precondition asserted near entry.** The same file, line 85: `assert d_model % n_heads == 0, "d_model must be divisible by n_heads"`. This check runs with assertions enabled; `-O` and `-OO` omit it. Use explicit validation when rejection is required in every mode.
- **Numeric defaults that record settings.** The same file, line 318: `def noam_lr(step, d_model=512, warmup=4000, factor=1.0):`, and line 320 inside it, `step = max(step, 1)`: a local rebinding of a parameter that leaves the caller's counter alone.
- **A new tensor, not an in-place change.** The same file, line 63: `scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)`.
- **The ceiling for batches per pass over the data.** [code/00_foundations.py](../../../code/00_foundations.py), line 428: `total = steps if steps is not None else epochs * math.ceil(n / batch)`. The line also uses `None` as "not supplied".
- **Frames traced by hand.** [The Python tracing primer](../../../tutorial/00_primer_python_tracing.md), sections T.14 (defining is not calling; return is not print), T.15 (the call frame) and T.16 (changing an argument against returning a new value; default arguments).
- **Calls into a model.** [The model-calls unit](../../../tutorial/00_cs_foundations_python_model_calls.md), sections B.1 (a call makes a local execution context) and B.2 (separate rebinding from mutation).

### A small investigation

**Question.** Does Python ever copy an argument when a function is called? And which operations inside the function are then visible to the caller?

**Prediction, written before running.** From the rule "arguments are passed by assignment": for every type of argument, the parameter is the same object as the argument, so `parameter is argument` is `True` eight times out of eight. For a list argument: `append`, item assignment, `+=`, `sort` and `clear` change the caller's list (five changes seen); `values = values + [4]`, `values = sorted(values)` and `values = []` do not (three changes not seen).

**Method.** Part 1: a function `same_object(parameter)` returns `parameter is thing`; `thing` is read directly from the module frame. Call it once for each of eight objects of different types. This compares the parameter with the caller's name across the call boundary. Part 2: for each of eight one-line bodies, build `data = [3, 1, 2]`, keep an independent copy `before = list(data)`, call a function whose body is that line, and print whether `data != before`.

**Criterion, decided before running.** The prediction is confirmed only if part 1 prints `True` eight times and part 2 prints `True` for the first five bodies and `False` for the last three. One mismatch refutes the rule as stated.

<!-- run:034-22 -->
```python
import numpy as np

def same_object(parameter):
    return parameter is thing

objects = [[1, 2], {"a": 1}, {1, 2}, (1, 2), "text", 12345678901234567890, 2.5, np.zeros(3)]
print("part 1: is the parameter the argument object?")
for thing in objects:
    print("  ", type(thing).__name__.ljust(8), same_object(thing))

def do_append(values):
    values.append(4)
def do_item(values):
    values[0] = 9
def do_plus_equals(values):
    values += [4]
def do_sort(values):
    values.sort()
def do_clear(values):
    values.clear()
def do_plus(values):
    values = values + [4]
def do_sorted(values):
    values = sorted(values)
def do_rebind(values):
    values = []

print("part 2: does the caller's list change?")
for function in (do_append, do_item, do_plus_equals, do_sort, do_clear, do_plus, do_sorted, do_rebind):
    data = [3, 1, 2]
    before = list(data)
    function(data)
    print("  ", function.__name__.ljust(15), data != before, data)
```
<!-- out:034-22 -->
```text
part 1: is the parameter the argument object?
   list     True
   dict     True
   set      True
   tuple    True
   str      True
   int      True
   float    True
   ndarray  True
part 2: does the caller's list change?
   do_append       True [3, 1, 2, 4]
   do_item         True [9, 1, 2]
   do_plus_equals  True [3, 1, 2, 4]
   do_sort         True [1, 2, 3]
   do_clear        True []
   do_plus         False [3, 1, 2]
   do_sorted       False [3, 1, 2]
   do_rebind       False [3, 1, 2]

```

**Result.** Part 1: `True` for all eight types, including the immutable ones and the NumPy array. No copy is made for any of them. Part 2: the first five bodies change the caller's list and the last three do not. The prediction is confirmed on all sixteen lines. Note `do_plus_equals` against `do_plus`: `values += [4]` changes the caller's list and `values = values + [4]` does not, the difference lesson 033 taught for two names in one frame, here across a call.

**What would change my mind.** A `False` in part 1 would mean some type is copied at the call; then the claim "a call never copies" would be wrong for that type and every trace in this lesson would need a per-type rule. A `True` for one of the last three bodies would mean rebinding a parameter can reach the caller, which is what "pass by reference" would predict. Neither happened. The limits of the evidence: eight types and eight operations in one Python version (3.13); the general claim rests on the documentation's rule, which these runs agree with.

### Say it in one minute

"A def statement builds a function object and binds a name; the body runs only at a call. A successful call finds the callable, evaluates its arguments, makes a new frame, binds each parameter to its argument object, and runs the body. It returns one object; reaching the end normally returns None. An exception that escapes the function interrupts the caller instead of returning a value. Printing shows text and returns None, not the printed value. Bare names assigned in the body are local to that call unless declared global or nonlocal. A name that is read is searched for locally, then in enclosing functions, then globally, then among the built-ins. Passing an argument is an assignment, so nothing is copied: mutating a list or an array through the parameter changes the caller's object, and rebinding the parameter does not. A default value is built once, when the def runs, so a list as a default is shared by every call; I use None and build the list inside. A contract states the permitted inputs, the promised result and the effects; I check the preconditions at the top, type first, and raise ValueError with a message that names the rule. Annotations are notes for readers and tools; Python does not enforce them."

## More practice, fully worked

Work each problem on paper before reading its solution. For every problem that has code, write the frames.

### Problem 1 (routine, by hand: two frames on the stack)

Trace this program. Give the call stack at the moment line 2 runs, and the printed value.

```text
1  def double(n):
2      return 2 * n
3  def add_then_double(a, b):
4      s = a + b
5      return double(s)
6  answer = add_then_double(3, 4)
7  print(answer)
```

**Solution.**

1. Lines 1 and 3 run two `def` statements: the module frame has `double` and `add_then_double`, both functions. No body has run.
2. Line 6 calls `add_then_double(3, 4)`. A frame is made: `a` → 3, `b` → 4. Line 6 is paused.
3. Line 4: `s = 3 + 4 = 7`. The frame is `a` → 3, `b` → 4, `s` → 7.
4. Line 5 evaluates the argument `s`, which is 7, and calls `double(7)`. A second frame is made on top: `n` → 7. Line 5 is paused.
5. Line 2 runs. At this moment the call stack, newest first, is:

| Frame | Names |
|---|---|
| `double` (running line 2) | `n` → 7 |
| `add_then_double` (paused at line 5) | `a` → 3, `b` → 4, `s` → 7 |
| module (paused at line 6) | `double` → function, `add_then_double` → function |

6. Line 2 returns `2 * 7 = 14`. The frame of `double` is removed. Line 5 resumes with the value 14 and returns it. The frame of `add_then_double` is removed.
7. Line 6 resumes: `answer` → 14. Line 7 prints `14`.

Check by another route: `2 * (3 + 4) = 2 * 7 = 14`.

<!-- run:034-23 -->
```python
def double(n):
    print("  in double:", locals())
    return 2 * n

def add_then_double(a, b):
    s = a + b
    print("  in add_then_double:", locals())
    return double(s)

answer = add_then_double(3, 4)
print(answer)
```
<!-- out:034-23 -->
```text
  in add_then_double: {'a': 3, 'b': 4, 's': 7}
  in double: {'n': 7}
14
```

The frames print in the order the calls start, and the answer is 14.

### Problem 2 (by hand: which name is which)

Predict the four printed lines.

```text
1  x = 5
2  def show(x):
3      x = x + 1
4      return x
5  def peek():
6      return x * 10
7  print(show(1))
8  print(show(x))
9  print(peek())
10 print(x)
```

**Solution.**

1. Line 1: global `x` → 5. Lines 2 and 5 bind two functions.
2. Line 7: `show(1)`. Frame: local `x` → 1 (the parameter). Line 3: the right side reads the local `x`, 1, and `1 + 1 = 2`; the local `x` is rebound to 2. Returns 2. Prints `2`. The global `x` is still 5. (No `UnboundLocalError` here: `x` is a parameter, so it is bound from the start of the call.)
3. Line 8: the argument `x` is evaluated at the top level: the global, 5. Frame: local `x` → 5. Line 3: `5 + 1 = 6`. Returns 6. Prints `6`. The global `x` is still 5: the function rebound its own local name.
4. Line 9: `peek()` has no parameters and assigns nothing, so its `x` is not local. The search goes outward and finds the global: 5. `5 * 10 = 50`. Prints `50`.
5. Line 10: prints the global `x`: `5`.

<!-- run:034-24 -->
```python
x = 5

def show(x):
    x = x + 1
    return x

def peek():
    return x * 10

print(show(1))
print(show(x))
print(peek())
print(x)
```
<!-- out:034-24 -->
```text
2
6
50
5
```

### Problem 3 (find and repair the error)

A function counts words, one call per word, and is meant to start a new tally whenever no dictionary is passed. Two documents are counted one after the other. The second document's tally is wrong. Find the cause, show it, and repair it.

```text
def tally(word, counts={}):
    counts[word] = counts.get(word, 0) + 1
    return counts

for word in ["loss", "step", "loss"]:
    first_document = tally(word)
for word in ["step"]:
    second_document = tally(word)
```

**Solution.** The header has a mutable default: `counts={}`. That dictionary is built once, when the `def` runs, and every call that omits `counts` uses it. (`counts.get(word, 0)` is lesson 033's counting line: the current count, or 0 for a word not seen yet.)

Trace. `D` is the one default dictionary.

1. `tally("loss")`: D becomes `{"loss": 1}`.
2. `tally("step")`: D becomes `{"loss": 1, "step": 1}`.
3. `tally("loss")`: D becomes `{"loss": 2, "step": 1}`. `first_document` → D.
4. Second document, `tally("step")`: `counts` is D again, not a new dictionary. D becomes `{"loss": 2, "step": 2}`. `second_document` → D.

Expected for the second document: `{"step": 1}`. Obtained: `{"loss": 2, "step": 2}`. And `first_document` now shows the same contents, because both names refer to D.

The repair: default `None`, build a new dictionary inside, and pass the tally back in while counting one document.

<!-- run:034-25 -->
```python
def tally_bug(word, counts={}):
    counts[word] = counts.get(word, 0) + 1
    return counts

for word in ["loss", "step", "loss"]:
    first_document = tally_bug(word)
for word in ["step"]:
    second_document = tally_bug(word)
print("BUG   first:", first_document, " second:", second_document, " same object:", first_document is second_document)

def tally(word, counts=None):
    if counts is None:
        counts = {}
    counts[word] = counts.get(word, 0) + 1
    return counts

first_document = None
for word in ["loss", "step", "loss"]:
    first_document = tally(word, first_document)
second_document = None
for word in ["step"]:
    second_document = tally(word, second_document)
print("FIXED first:", first_document, " second:", second_document, " same object:", first_document is second_document)
```
<!-- out:034-25 -->
```text
BUG   first: {'loss': 2, 'step': 2}  second: {'loss': 2, 'step': 2}  same object: True
FIXED first: {'loss': 2, 'step': 1}  second: {'step': 1}  same object: False
```

In the repaired version each document starts with `None`, so its first call builds a new dictionary, and the later calls for that document pass the same dictionary back in. The contract of `tally` is now: "mutates and returns the supplied dictionary; builds a new one when none is supplied".

### Problem 4 (explain aloud)

A colleague says: "Python passes lists by reference and numbers by value. That is why a function can change my list but not my number." Without writing, explain what is right and what is wrong in that sentence. Speak for about forty seconds. Then compare with the model answer.

**Model answer.** "The observation is right and the explanation is wrong. Python has one rule for every type: the parameter is bound to the same object as the argument, and nothing is copied, for a number as much as for a list. The difference comes from the objects, not from the way they are passed. A list is mutable, so the function can change it through the parameter with append or an item assignment, and the caller sees the change because it is the caller's object. A number is immutable, so there is no operation that changes it; `n = n + 1` inside the function builds a new number and rebinds the local name. The same rebinding does nothing to a caller's list either: `values = values + [4]` inside a function leaves the caller's list alone. So the question to ask is whether a line mutates the object or rebinds the local name, not what type was passed."

Check your spoken answer against five points: it said there is one passing rule; it said no copy is made for any type; it placed the difference in mutability; it gave an example of rebinding a list parameter that does not reach the caller; it ended with the mutate-or-rebind question.

### Problem 5 (coding: a function with a full contract)

Write `normalized(values)`: given a nonempty built-in list of finite, nonnegative numbers (built-in int or float, not bool) within float range whose computed float total is finite and positive, return a new list of the values divided by their total, so that the results add to 1 up to float rounding. The input list must not be changed. Inputs outside the contract raise `ValueError`. Then test: the result for `[1, 1, 2]`; that the input is preserved; that the result is a new object; and the twelve rejected inputs shown below, including a wrong container, an oversized integer and an overflowing total.

**Solution.** By hand first. The total of `[1, 1, 2]` is `1 + 1 + 2 = 4`. The results are `1 / 4 = 0.25`, `1 / 4 = 0.25`, `2 / 4 = 0.5`. Check: `0.25 + 0.25 + 0.5 = 1.0`.

The contract in three sentences. Preconditions: a nonempty built-in list; each item a built-in `int` or `float`, not `bool`, that is finite, at least 0 and within float range; the computed float total finite and greater than 0. Postcondition: a new list of floats, the same length, each item its float-converted input divided by the float total, subject to rounding. Effects: none.

<!-- run:034-26 -->
```python
import math
import sys

def normalized(values):
    """Return a new list: each value divided by the total.

    Preconditions: values is a nonempty list of finite, nonnegative int or float
    items (bool not allowed) within float range, and their float total
    is finite and positive.
    Postcondition: the result has the same length and its items add to 1
    (up to float rounding). Effects: none; values is not mutated.
    """
    if type(values) is not list:
        raise ValueError("values must be a list")
    if len(values) == 0:
        raise ValueError("values must be nonempty")
    for position, value in enumerate(values):
        if type(value) is not int and type(value) is not float:
            raise ValueError(f"item {position} is not an int or float")
        if type(value) is int and abs(value) > sys.float_info.max:
            raise ValueError(f"item {position} is outside float range")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"item {position} is not a finite nonnegative number")
    total = sum([float(value) for value in values])
    if not math.isfinite(total) or total == 0:
        raise ValueError("the float total must be finite and positive")
    return [float(value) / total for value in values]

data = [1, 1, 2]
before = list(data)
result = normalized(data)
print("result:", result, " adds to:", sum(result))
print("input preserved:", data == before, " result is a new object:", result is not data)
print("same result twice:", normalized(data) == normalized(data))

for label, bad in (
    ('[]', []),
    ('[1, "2"]', [1, "2"]),
    ('[1.0, nan]', [1.0, float("nan")]),
    ('[2, -1]', [2, -1]),
    ('[0, 0]', [0, 0]),
    ('[True, 1]', [True, 1]),
    ('42', 42),
    ('(1, 1, 2)', (1, 1, 2)),
    ('{1: 2}', {1: 2}),
    ('[10**309]', [10**309]),
    ('[1e308, 1e308]', [1e308, 1e308]),
    ('[10**308, 10**308]', [10**308, 10**308]),
):
    try:
        normalized(bad)
        print("  accepted", label)
    except ValueError as error:
        print("  rejected", label, "-", error)
```
<!-- out:034-26 -->
```text
result: [0.25, 0.25, 0.5]  adds to: 1.0
input preserved: True  result is a new object: True
same result twice: True
  rejected [] - values must be nonempty
  rejected [1, "2"] - item 1 is not an int or float
  rejected [1.0, nan] - item 1 is not a finite nonnegative number
  rejected [2, -1] - item 1 is not a finite nonnegative number
  rejected [0, 0] - the float total must be finite and positive
  rejected [True, 1] - item 0 is not an int or float
  rejected 42 - values must be a list
  rejected (1, 1, 2) - values must be a list
  rejected {1: 2} - values must be a list
  rejected [10**309] - item 0 is outside float range
  rejected [1e308, 1e308] - the float total must be finite and positive
  rejected [10**308, 10**308] - the float total must be finite and positive
```

- The checks run in the order: container type, nonempty, item type, float range, finiteness and nonnegativity, then total. The integer bound is checked before `math.isfinite` can try to convert an oversized integer. Converting each validated item to float makes the accumulation follow the stated float contract even for an all-integer list.
- The list comprehension builds a new list, so the input cannot be mutated by it.
- The test of preservation compares the input with a copy made *before* the call. Comparing `data` with itself after the call would prove nothing.
- All twelve bad inputs are rejected, each with a message that says which rule was broken. `[True, 1]` is rejected by the exact type test.

### Problem 6 (connects to machine learning: an update function and a saved "best" value)

A training loop keeps its parameters in a NumPy array. A function applies one update step: new parameters = parameters minus learning rate times gradient. (A **gradient** here is an array of numbers saying how to change each parameter; lesson 045 defines it. For this problem it is given.) The loop also saves the best parameters seen so far by `best = params`. Two versions of the update function are offered. Predict, for each, what `best` holds after the next update, then run it.

```text
def sgd_step_in_place(params, grads, lr):
    params -= lr * grads
    return params

def sgd_step_new(params, grads, lr):
    return params - lr * grads
```

**Solution.** Take `params` holding 1.0, 2.0, `grads` holding 10.0, 10.0, and `lr = 0.1`. The update subtracts `0.1 * 10.0 = 1.0` from each: the new parameters are 0.0 and 1.0.

1. `best = params` copies nothing: `best` and `params` are two names for one array, A1.
2. With `sgd_step_in_place`: the parameter `params` inside the call is A1. `params -= ...` writes 0.0 and 1.0 into A1. The function returns A1. `best` refers to A1, so `best` now holds 0.0, 1.0. The saved "best" has moved with the update. Nothing was saved.
3. With `sgd_step_new`: `params - lr * grads` builds a new array A2 holding 0.0, 1.0. The caller rebinds `params` to A2. `best` still refers to A1, which holds 1.0, 2.0. The saved value survives, by luck: the save still made no copy, and any later in-place change to A1 would alter it.
4. The robust repair is at the save: `best = params.copy()`. Then `best` owns its numbers whatever the update function does.

<!-- run:034-27 -->
```python
import numpy as np

def sgd_step_in_place(params, grads, lr):
    params -= lr * grads
    return params

def sgd_step_new(params, grads, lr):
    return params - lr * grads

grads = np.array([10.0, 10.0])

params = np.array([1.0, 2.0])
best = params
params = sgd_step_in_place(params, grads, 0.1)
print("BUG    in place, best = params:        params", params, " best", best, " shares memory:", np.shares_memory(best, params))

params = np.array([1.0, 2.0])
best = params
params = sgd_step_new(params, grads, 0.1)
print("LUCKY  new array, best = params:       params", params, " best", best, " shares memory:", np.shares_memory(best, params))

params = np.array([1.0, 2.0])
best = params.copy()
params = sgd_step_in_place(params, grads, 0.1)
print("FIXED  in place, best = params.copy(): params", params, " best", best, " shares memory:", np.shares_memory(best, params))
```
<!-- out:034-27 -->
```text
BUG    in place, best = params:        params [0. 1.]  best [0. 1.]  shares memory: True
LUCKY  new array, best = params:       params [0. 1.]  best [1. 2.]  shares memory: False
FIXED  in place, best = params.copy(): params [0. 1.]  best [1. 2.]  shares memory: False
```

- BUG: `best` shows the updated values `[0. 1.]`. The "saved" parameters were an alias, and the in-place function changed the one array.
- LUCKY: `best` keeps `[1. 2.]` only because this update function happened to build a new array.
- FIXED: with `.copy()` at the save, `best` keeps `[1. 2.]` even with the in-place update.

In-place updates are normal in training code, because they avoid allocating a new array for every step of a large model. That makes the save the place to be careful: a checkpoint, a "best so far" or an initial value kept for comparison must be a copy.

### Problem 7 (hard: an in-place change that breaks a later computation)

This problem uses PyTorch's ability to compute derivatives, which the course reaches in lesson 039 and after. One fact is enough here: after `loss.backward()`, the attribute `w.grad` holds, for each number in `w`, the rate at which `loss` changes when that number changes. To compute it, PyTorch reuses some of the tensors produced on the way to `loss`.

Recall [lesson 014](../02_algebra/014_exponentials_and_logarithms.md): the **exponential function** `exp(x)` means `e` raised to the power `x`, written `e**x` in Python, where `e ≈ 2.71828` (rounded to five decimal places). Say "exponential of x" or "e to the power x". For a tensor, `w.exp()` applies that operation separately to each entry and produces a new tensor ([PyTorch `torch.exp`](https://docs.pytorch.org/docs/2.15/generated/torch.exp.html), accessed 2026-12-08). Thus entries 0 and 1 become 1 and approximately 2.7183.

A function is meant to return `exp(w) + 1`. Version A adds the 1 in place. Version B builds a new tensor. Predict which version lets `backward()` run, and why.

```text
def shifted_exp_in_place(w):
    y = w.exp()
    y.add_(1)
    return y

def shifted_exp(w):
    y = w.exp()
    y = y + 1
    return y
```

**Solution.** Both versions return the same numbers. For `w` holding 0.0 and 1.0: `exp(0.0) = 1.0` and `exp(1.0)` is about 2.7183, so the result is about 2.0 and 3.7183.

1. The rate of change of `exp(w)` with respect to `w` is `exp(w)` itself (lesson 041 derives this). So to compute `w.grad`, PyTorch needs the tensor of values `exp(w)`: the very tensor that `w.exp()` returned and that the name `y` refers to.
2. Version A: `y.add_(1)` has the trailing underscore. It overwrites that tensor with `exp(w) + 1`. The values PyTorch needs are gone. PyTorch notices that the tensor was modified after it was recorded, and `backward()` raises a `RuntimeError`. This is the documentation's warning made concrete: "In-place operations can potentially overwrite values required to compute gradients" ([PyTorch 2.15: Autograd mechanics, In-place operations with autograd](https://docs.pytorch.org/docs/2.15/notes/autograd.html#in-place-operations-with-autograd)).
3. Version B: `y + 1` builds a new tensor, and the local name `y` is rebound to it. The tensor holding `exp(w)` is untouched. `backward()` runs, and `w.grad` is `exp(w)`: about 1.0 and 2.7183.

**Reading the PyTorch lines.** `requires_grad=True` asks PyTorch to track how the result depends on `w`; without it, these operations would not build the record needed for this backward calculation. Here `y` has two entries. `y.sum()` adds them into one scalar, which is the `loss` mentioned above; `.backward()` differentiates that scalar. A backward call on a result with more than one element needs an explicit gradient argument ([Tensor.backward](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html), accessed 2026-12-08). `.tolist()` converts the tensor to ordinary Python numbers in a list. The comprehension applies `round(v, 4)` to each for display to four decimal places; it does not round the tensor used in the calculation. `str(error)` gets the message, `.split(":")` divides it at colons, and `[0]` selects the first part.

<!-- run:034-28 -->
```python
import torch

def shifted_exp_in_place(w):
    y = w.exp()
    y.add_(1)
    return y

def shifted_exp(w):
    y = w.exp()
    y = y + 1
    return y

w = torch.tensor([0.0, 1.0], requires_grad=True)
y = shifted_exp_in_place(w)
print("in place, values:", [round(v, 4) for v in y.tolist()])
try:
    y.sum().backward()
    print("in place, gradient:", w.grad.tolist())
except RuntimeError as error:
    print("BUG   RuntimeError -", str(error).split(":")[0])

w = torch.tensor([0.0, 1.0], requires_grad=True)
y = shifted_exp(w)
print("new tensor, values:", [round(v, 4) for v in y.tolist()])
y.sum().backward()
print("FIXED gradient:", [round(v, 4) for v in w.grad.tolist()])
```
<!-- out:034-28 -->
```text
in place, values: [2.0, 3.7183]
BUG   RuntimeError - one of the variables needed for gradient computation has been modified by an inplace operation
new tensor, values: [2.0, 3.7183]
FIXED gradient: [1.0, 2.7183]
```

- Both versions print the same values, `[2.0, 3.7183]`. A test of the function's output alone cannot tell them apart.
- Version A fails at `backward()` with PyTorch's message about a variable "modified by an inplace operation". The snippet prints the first part of the message; the rest names the tensor and its version counter.
- Version B gives the gradient `[1.0, 2.7183]`, which is `exp(0.0)` and `exp(1.0)`.

Here PyTorch detected the problem and raised an error. The lesson for function design is the one from the third part: a function that works in place changes more than its return value, and the caller, here the gradient machinery, may still need the old values. The same documentation section says of in-place operations: "we discourage their use in most cases."

## Notebook

The companion notebook is [pq034_functions_scope_and_contracts.ipynb](../../../notebooks/prereq_steps/pq034_functions_scope_and_contracts.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the arguments of the traced call, the names looked up through the scopes, the list passed to a mutating and a rebinding function, the values collected through a default, the batch size and the range of record counts, and the array given to an in-place function. The notebook draws this lesson's figures live from your values, including the call-frame picture and the batch-count plot, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq034_functions_scope_and_contracts.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The Python pages are the documentation for version 3.13, the version installed here (3.13.5). The NumPy page is the "stable" manual, which was the NumPy v2.5 manual on that date; NumPy 2.5.4 is installed here. The PyTorch page is the 2.15 documentation; PyTorch 2.15.0 is installed here.

**Primary sources**

1. Python Software Foundation, "The Python Tutorial: More Control Flow Tools", Python 3.13 documentation, <https://docs.python.org/3.13/tutorial/controlflow.html>, accessed 2026-12-08. The sections "Defining Functions" (the `def` keyword, the docstring, the new symbol table and the lookup order, how arguments are passed, what `return` and falling off the end give), "Default Argument Values" (evaluated at the point of definition; evaluated only once), "Keyword Arguments" and "Function Annotations". Used in all six parts.
2. Python Software Foundation, "The Python Language Reference: Compound statements", <https://docs.python.org/3.13/reference/compound_stmts.html>, accessed 2026-12-08. The section "Function definitions": a definition is an executable statement that binds a name and does not execute the body; default values are evaluated once when the definition is executed; the `None` repair. Used in "defining, calling, returning", Idea 1, and "default values", Ideas 2 and 3.
3. Python Software Foundation, "The Python Language Reference: Execution model", <https://docs.python.org/3.13/reference/executionmodel.html>, accessed 2026-12-08. The sections "Binding of names" and "Resolution of names": which names are local, the `NameError` when a name is not found, and a binding anywhere in a block making the name local in the whole block. Used in "local names, the lookup order", Ideas 1, 2 and 4.
4. Python Software Foundation, "The Python Tutorial: Classes", <https://docs.python.org/3.13/tutorial/classes.html>, accessed 2026-12-08. The section "Python Scopes and Namespaces": the definitions of namespace and scope, the four nested scopes in search order, and the lifetime of a function's local namespace. Used in "local names, the lookup order", Ideas 1 and 2.
5. Python Software Foundation, "The Python Language Reference: Simple statements", <https://docs.python.org/3.13/reference/simple_stmts.html>, accessed 2026-12-08. The sections "The return statement" and "The assert statement". Used in "defining, calling, returning", Idea 3, and the contracts section's assertion limit.
6. Python Software Foundation, "The Python Language Reference: Expressions", <https://docs.python.org/3.13/reference/expressions.html>, accessed 2026-12-08. The sections "Binary arithmetic operations" (floor division of integers results in an integer), "Boolean operations" (how `x or y` is evaluated), and "Evaluation order" (the callable expression precedes the arguments). Used in "contracts", Ideas 2 and 3, and "defining, calling, returning", Idea 2.
7. Python Software Foundation, "The Python Language Reference: Data model", <https://docs.python.org/3.13/reference/datamodel.html>, accessed 2026-12-08. The function attributes `__defaults__` and `__doc__`. Used in "default values", Idea 1, and "contracts", Idea 1.
8. Python Software Foundation, "Programming FAQ", <https://docs.python.org/3.13/faq/programming.html>, accessed 2026-12-08. The entries "What is the difference between arguments and parameters?", "Why am I getting an UnboundLocalError when the variable has a value?", "Why are default values shared between objects?" and "How do I write a function with output parameters (call by reference)?". Used in the first four parts.
9. Python Software Foundation, "Built-in Functions", <https://docs.python.org/3.13/library/functions.html>, accessed 2026-12-08. The entries `locals`, `globals`, `compile` (source label and mode), `abs` (absolute value), `type` and `bool` (a subclass of `int`). Used where each appears.
10. Python Software Foundation, "Built-in Exceptions", <https://docs.python.org/3.13/library/exceptions.html>, accessed 2026-12-08. Defines `NameError`, `UnboundLocalError`, `SyntaxError` and `ValueError`. Used where each error is shown.
11. Python Software Foundation, "Built-in Types", <https://docs.python.org/3.13/library/stdtypes.html>, accessed 2026-12-08. "Integers have unlimited precision." Used in "contracts", Idea 2.
12. Python Software Foundation, "The Python Tutorial: Errors and Exceptions", <https://docs.python.org/3.13/tutorial/errors.html>, accessed 2026-12-08. The sections "Handling Exceptions" (how the `try` statement works) and "Raising Exceptions". Used for the `try`/`except` pattern and in "contracts", Idea 3.
13. Python Software Foundation, "The Python Tutorial: Data Structures", <https://docs.python.org/3.13/tutorial/datastructures.html>, accessed 2026-12-08. The sections "Tuples and Sequences" (tuple packing and sequence unpacking) and "More on Lists" (`pop` both removes and returns an item). Used in "returning several values", Idea 1, and "what a call does with the object you pass", Idea 2.
14. Python Software Foundation, "Glossary", <https://docs.python.org/3.13/glossary.html>, accessed 2026-12-08. Defines function annotation. Used in "returning several values", Idea 2.
15. Python Software Foundation, "`typing` — Support for type hints", <https://docs.python.org/3.13/library/typing.html>, accessed 2026-12-08. States that the Python runtime does not enforce function and variable type annotations. Used in "returning several values", Idea 2.
16. Python Software Foundation, "`math` — Mathematical functions", <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. Defines `math.isfinite`, `math.ceil` and `math.exp`. Used in "contracts", Idea 2, "returning several values", Idea 3, and the exponential reminder in Problem 7.
17. NumPy Developers, "NumPy quickstart", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/quickstart.html>, accessed 2026-12-08. States that function calls make no copy of a mutable object. Used in "what a call does with the object you pass", Idea 3.
18. PyTorch Contributors, "Autograd mechanics", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/notes/autograd.html>, accessed 2026-12-08. The section "In-place operations with autograd": in-place operations can overwrite values required to compute gradients, and their use is discouraged in most cases. Used in "what a call does with the object you pass" and Problem 7.

19. Python Software Foundation, "Lexical analysis", <https://docs.python.org/3.13/reference/lexical_analysis.html#f-strings>, accessed 2026-12-08: `!r` calls `repr()`. Used in the opening f-string explanation.
20. Python Software Foundation, "sys", <https://docs.python.org/3.13/library/sys.html#sys.float_info>, accessed 2026-12-08: `float_info.max` bounds finite floats. Used in the mean and normalization contracts.
21. PyTorch Contributors, "Tensor.backward", <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html>, accessed 2026-12-08: a nonscalar result requires a gradient argument. Used in Problem 7; source 18 also documents `requires_grad`.

22. PyTorch Contributors, "torch.exp", <https://docs.pytorch.org/docs/2.15/generated/torch.exp.html>, accessed 2026-12-08: applies the exponential function to each tensor entry. Used in Problem 7.
23. Python Software Foundation, "Command line and environment", <https://docs.python.org/3.13/using/cmdline.html#cmdoption-O>, accessed 2026-12-08: `-O` removes assertions; `-OO` also discards docstrings. Used in the contracts section.

**Secondary sources to expand with**

- Ned Batchelder, "Facts and myths about Python names and values", <https://nedbatchelder.com/text/names.html>: the names-and-values model behind this lesson, including the facts that function arguments are assignments and that names have no type of their own.
- Python Tutor, <https://pythontutor.com/>: a tool that runs your code in the browser one step at a time and draws the stack frames, the objects and the arrows between them. Paste any snippet of this lesson and compare its frames with your trace table.
- This repository, [the Python tracing primer](../../../tutorial/00_primer_python_tracing.md), sections T.14 to T.16: more frame traces for definitions, calls, returns, changed arguments and default arguments.
- This repository, [the model-calls unit](../../../tutorial/00_cs_foundations_python_model_calls.md), sections B.1 and B.2: the same ideas applied to a call into a small neural network.

**Unverified**

- Nothing in this lesson's added text rests on an unopened source. The original text's link to the Python 3.14 tutorial was left as it is; the added text cites the 3.13 pages, which match the Python installed here.

[Previous lesson](033_collections_mutation_and_copying.md) · [Next lesson](035_errors_modules_and_testing.md) · [Course map](../../COURSE_MAP.md)
