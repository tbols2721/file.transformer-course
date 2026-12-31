# 060 Classes, methods, and object contracts

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each line of code, how to think about it, the interpreter's steps traced by hand in a table with no step skipped, the same thing run in Python and explained line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Complete [Python 031–036](../04_python/031_values_names_and_types.md) and [059](059_iterators_generators_and_batching.md). Use names, identity, dictionaries, tuples, mutable lists, functions, exceptions, and callable objects. Lesson035 introduced enough class syntax to read a unittest case; this lesson explains ordinary classes directly. No inheritance hierarchy, decorator, numerical-array package, or previous object-oriented design experience is assumed. Both Python blocks run independently with the standard library.

## Learning goals

Distinguish a class, an instance, and a reference to an instance. Trace construction, initialization, bound-method calls, and attribute lookup in a simple class. Choose which state belongs to each object and which belongs to its class. Preserve ownership and validation invariants across successful and rejected operations. Define an informative representation and an explicit equality relation without confusing equality with identity or approximate numerical agreement.

## A class defines a kind of object and its operations

So far, a program might represent measurements with a list and manipulate them through separate functions. A **class** groups a kind of object's operations under a named type. An **instance** is one object of that class. Two Recorder instances can have different names and observations while using the same add method definition.

The statement `class Recorder:` starts an indented class body. Defining methods inside that body places function definitions on the class. After the class statement finishes, Recorder names a class object. The class object itself is callable: `Recorder("run A")` requests an instance. This use of parentheses is a construction operation, whereas `record.add(4)` operates on an already existing instance.

An **attribute** is a named value reached through a dot, such as record.name. It can hold data, or retrieving it can provide an operation such as record.add. A method is a function accessed through the class/instance mechanism described below. Names such as `shape` on a future numerical array are attributes; seeing a dot does not tell you whether the following value should be called with parentheses. Read the API's contract: a shape tuple is data, while a reshape method is callable.

A class is not required for every calculation. A pure function remains a good representation for a calculation without persistent state. Use an object when bundling related state and operations makes the contract clearer, not merely to wrap an existing function in more syntax.

### Step by step: class, instance, attribute, method

This part fixes four words with one small class and one tool for looking at an object's state. The Python installed for this layer is 3.13, so each language rule below is quoted from the Python 3.13 documentation, with the link. The original text links the 3.14 pages; the added text quotes and links the 3.13 pages.

#### Idea 1: an object is state plus the operations allowed on that state

**Say it aloud.** Read `class Recorder:` as "class Recorder": the start of a definition of a kind of object. Read `record = Recorder("run A")` as "record is a new Recorder, made with the name run A". Read `record.name` as "record dot name": the attribute called name on that object. Read `record.add(4)` as "record dot add of four": call the method add on record with the argument four. Do not say "Recorder is an object that holds my data": `Recorder` is the class, the description. The instances hold the data. Do not say "record is a Recorder class": record is an instance of the class.

**How to think about it.** Ask these questions, in order, about any object you meet.

1. *What kind of thing is the name in front of me: a class, or an instance?* A class is made once, by a `class` statement. Instances are made by calling the class, as many times as you like.
2. *What is the state?* The data this one instance holds. Each instance has its own.
3. *What are the operations?* The methods: functions defined in the class body. All instances share them.
4. *What is the contract?* What every method promises: which arguments it accepts, what it changes, what it returns, and what stays true about the state afterwards. The rest of this lesson is about writing and keeping that contract.
5. *What would break it?* Changing the state from outside in a way no method would allow.
6. *What is the smallest example?* `class Empty: pass`. It has no state and no methods of its own, and `Empty()` still makes an instance. (`pass` is a statement that does nothing; it fills a body that must not be empty.)

The words, from the [Python 3.13 glossary](https://docs.python.org/3.13/glossary.html#term-attribute): an **attribute** is "A value associated with an object which is usually referenced by name using dotted expressions." A **method** is "A function which is defined inside a class body. If called as an attribute of an instance of that class, the method will get the instance object as its first argument (which is usually called `self`)."

The tool: `vars(obj)`. The [Python 3.13 documentation](https://docs.python.org/3.13/library/functions.html#vars) says it will "Return the `__dict__` attribute for a module, class, instance, or any other object with a `__dict__` attribute." For an instance of an ordinary class, that is a dictionary of the instance's own attributes: its state, by name. This layer prints `vars(...)` after each step so that the state is never guessed.

**By hand, every step.** "By hand" in this lesson means: play the interpreter. Take one statement, write the state of every object after it, and name the rule. Trace these statements for the class in the snippet below.

| Step | Statement | Rule used | State of the first instance | State of the second instance |
|---|---|---|---|---|
| 1 | the `class Recorder:` block | a class statement runs its body once and binds the name `Recorder` to a class object | no instance yet | no instance yet |
| 2 | `record = Recorder("run A")` | calling a class makes a new instance and runs `__init__` on it | `name='run A'`, `values=[]` | no instance yet |
| 3 | `other = Recorder("run B")` | a second call makes a second instance | unchanged | `name='run B'`, `values=[]` |
| 4 | `record.add(4)` | the method runs with `record` as its receiver | `values=[4]` | unchanged |
| 5 | `record.add(9)` | same | `values=[4, 9]` | unchanged |

Check by a different route: count the lists. Step 2 runs `self.values = []` once and step 3 runs it once more, so there are two list objects. Appending to one cannot change the other. The run confirms it: the second instance's `values` is still `[]` at the end.

**In Python, line by line.** Plain Python, no imports.

<!-- run:060-01 -->
```python
class Recorder:
    def __init__(self, name):
        self.name = name
        self.values = []

    def add(self, value):
        self.values.append(value)


print("Recorder is a", type(Recorder).__name__, "| callable:", callable(Recorder))

record = Recorder("run A")
other = Recorder("run B")
print("record is a", type(record).__name__, "| type(record) is Recorder:", type(record) is Recorder)
print("record is other:", record is other)
print("state of record:", vars(record))

print("record.name is a", type(record.name).__name__, "with value", repr(record.name))
print("record.add is a", type(record.add).__name__)

record.add(4)
record.add(9)
print("state of record:", vars(record))
print("state of other: ", vars(other))
print("functions defined in the class body:", [name for name in vars(Recorder) if callable(vars(Recorder)[name])])
```
<!-- out:060-01 -->
```text
Recorder is a type | callable: True
record is a Recorder | type(record) is Recorder: True
record is other: False
state of record: {'name': 'run A', 'values': []}
record.name is a str with value 'run A'
record.add is a method
state of record: {'name': 'run A', 'values': [4, 9]}
state of other:  {'name': 'run B', 'values': []}
functions defined in the class body: ['__init__', 'add']
```

1. The `class Recorder:` block defines the class. The two `def` statements inside it define two functions that are stored on the class.
2. `type(Recorder).__name__` is `type`: a class is itself an object, and its type is called `type`. `callable(Recorder)` is `True`: a class can be called, and calling it makes an instance.
3. `record = Recorder("run A")` makes the first instance. `other = Recorder("run B")` makes the second.
4. `type(record).__name__` is `Recorder`, and `type(record) is Recorder` is `True`: the type of an instance is its class.
5. `record is other` is `False`: two calls, two objects.
6. `vars(record)` prints the state: `{'name': 'run A', 'values': []}`.
7. `record.name` is a `str`: data. `record.add` is a `method`: an operation. The dot looks the same in both. The type tells them apart.
8. Two calls to `record.add` change the first instance's state to hold `[4, 9]`. The second instance's state is unchanged.
9. The last line lists the functions stored on the class: `__init__` and `add`. They are stored once, on the class, not once per instance.

**Common mistake.** Reading a method without calling it, calling a data attribute, or misspelling an attribute name. Each has its own message.

<!-- run:060-02 -->
```python
class Recorder:
    def __init__(self, name):
        self.name = name
        self.values = []

    def add(self, value):
        self.values.append(value)

    def snapshot(self):
        return tuple(self.values)


record = Recorder("A")
record.add(4)

without_call = record.snapshot
with_call = record.snapshot()
print("record.snapshot   is a", type(without_call).__name__)
print("record.snapshot() is a", type(with_call).__name__, "->", with_call)

try:
    len(record.snapshot)
except TypeError as error:
    print("len(record.snapshot):", type(error).__name__ + ":", error)

try:
    record.name()
except TypeError as error:
    print("record.name():", type(error).__name__ + ":", error)

try:
    record.nmae
except AttributeError as error:
    print("record.nmae:", type(error).__name__ + ":", error)

try:
    record.values.add(5)
except AttributeError as error:
    print("record.values.add(5):", type(error).__name__ + ":", error)
```
<!-- out:060-02 -->
```text
record.snapshot   is a method
record.snapshot() is a tuple -> (4,)
len(record.snapshot): TypeError: object of type 'method' has no len()
record.name(): TypeError: 'str' object is not callable
record.nmae: AttributeError: 'Recorder' object has no attribute 'nmae'
record.values.add(5): AttributeError: 'list' object has no attribute 'add'
```

1. `record.snapshot` with no parentheses is a `method` object. Nothing ran. `record.snapshot()` runs it and returns a `tuple`.
2. `len(record.snapshot)` fails with `object of type 'method' has no len()`. The message names the type you passed. When a message contains the word `method` and you expected data, look for missing parentheses.
3. `record.name()` fails with `'str' object is not callable`: this attribute holds a string, and strings are not callable. An attribute can instead hold a function or a callable instance; its type and contract decide whether parentheses work.
4. `record.nmae` fails with `'Recorder' object has no attribute 'nmae'`. Python did not find that name on the instance or on its class.
5. `record.values.add(5)` fails with `'list' object has no attribute 'add'`. The method `add` belongs to `Recorder`, not to the list stored inside it. Read the message from its left: it names the type that was asked, and that tells you which object the dot was applied to.

**Why a researcher cares.** Every model in a deep-learning library is an instance of a class, and every line of model code uses the dot in both ways. In [code/transformer.py](../../../code/transformer.py), line 86 stores data (`self.h = n_heads`) and line 88 stores another object (`self.w_q = nn.Linear(d_model, d_model)`). Line 101 then uses both in one expression: `self._split(self.w_q(query))`. To read that line you must know that `self.w_q` is an attribute holding an object, that the parentheses after it call that object, and that `self._split` is a method of the same class. A tensor's `x.shape` is data and `x.view(...)` is a method (lines 97 and 98); writing `x.shape()` or `x.view` without a call are the two mistakes of the snippet above.

## Construction and initialization are different steps

For the ordinary classes here, calling a class creates an instance and invokes its `__init__` method to initialize it. The names with double underscores on both ends are **special method names**: Python recognizes them as participation points in defined operations. `__init__` initializes an instance that already exists; it is not the method that allocates the instance. Custom allocation through `__new__` is a later topic.

In `def __init__(self, name):`, self is the conventional name for the receiving instance. Python supplies that instance when it calls the initializer, while the caller supplies name. Assigning `self.name = name` creates an attribute on that instance. Assigning only `name = name` would merely rebind a local name, leaving no stored instance field.

The initializer must return None, usually by reaching its end. It should not return self. The class call supplies the initialized object as its result; the initializer's role is not to choose an arbitrary returned value. Raising an exception prevents the class call from returning a successfully initialized instance. It does not undo unrelated effects that initialization may already have performed. Keep validation ahead of external effects.

These construction hooks and their return contracts are specified in the [Python data model](https://docs.python.org/3.14/reference/datamodel.html#object.__init__). The examples here use ordinary construction only; metaclasses and custom allocation are not hidden prerequisites.

### Step by step: what a class call does, in order

This part traces one call `Recorder("A")` as the interpreter performs it, does the same two steps by hand, and runs the three mistakes the original text names.

#### Idea 1: create, then initialize, then return

The rules:

- "The instantiation operation (“calling” a class object) creates an empty object." And: "When a class defines an `__init__()` method, class instantiation automatically invokes `__init__()` for the newly created class instance." ([Python 3.13 tutorial, "Class Objects"](https://docs.python.org/3.13/tutorial/classes.html#class-objects))
- `object.__init__(self[, ...])`: "Called after the instance has been created (by `__new__()`), but before it is returned to the caller. The arguments are those passed to the class constructor expression." And: "no non-`None` value may be returned by `__init__()`; doing so will cause a `TypeError` to be raised at runtime." ([Python 3.13 data model](https://docs.python.org/3.13/reference/datamodel.html#object.__init__))

**Say it aloud.** Read `__init__` as "dunder init" ("dunder" is short for "double underscore") or "init". Read `def __init__(self, name):` as "define init, taking self and name". Read `self.name = name` as "set this instance's name attribute to the value of the parameter name". The two words "name" in that line are different things: the left one is an attribute of the instance, and the right one is a local name of the function. Do not say "init creates the object": the object exists before `__init__` starts. Say "init fills in a new object".

**How to think about it.** A class call is three steps, and it helps to see them as separate.

1. *Create.* Python makes a new, empty instance of the class. Its state is `{}`.
2. *Initialize.* Python calls `__init__` with that new instance as the first argument, followed by the arguments of the class call. The body of `__init__` stores attributes on the instance.
3. *Return.* The class call returns the instance. `__init__` itself returns `None`.

Ask of any `__init__`: *what attributes exist on the instance when it finishes?* Those are the state every later method may rely on. And ask: *what happens if it raises?* Then step 3 does not happen, and the assignment that was waiting for the result binds nothing.

**By hand, every step.** Trace `record = Recorder("A")` for the class in the snippet below.

| Step | What the interpreter does | Rule used | State of the new instance |
|---|---|---|---|
| 1 | evaluate the argument `"A"` | arguments are evaluated before a call (lesson 034) | no instance yet |
| 2 | create a new empty instance of `Recorder` | "creates an empty object" | `{}` |
| 3 | call `Recorder.__init__(instance, "A")`: bind `self` to the instance and `name` to `"A"` | "automatically invokes `__init__()` for the newly created class instance" | `{}` |
| 4 | run `self.name = name` | attribute assignment stores on the instance | `{'name': 'A'}` |
| 5 | run `self.values = []` | same; a new list is built now | `{'name': 'A', 'values': []}` |
| 6 | `__init__` reaches its end and returns `None` | a function with no `return` returns `None` | unchanged |
| 7 | the class call returns the instance | "before it is returned to the caller" | unchanged |
| 8 | bind the name `record` to the instance | assignment | unchanged |

Check by a different route: perform steps 2 and 3 yourself. `object.__new__(Recorder)` performs the creation step alone, and `Recorder.__init__(raw, "B")` performs the initialization step alone. (`__new__` is the method that creates; the original text leaves customizing it for later, and so does this layer. It is used here once, unmodified, only to separate the two steps.) The run shows the same states as the table.

**In Python, line by line.** The `__init__` of this class prints the state when it starts and when it ends.

<!-- run:060-03 -->
```python
class Recorder:
    def __init__(self, name):
        print("  __init__ starts: self is a", type(self).__name__, "with state", vars(self))
        print("  __init__ received name =", repr(name))
        self.name = name
        self.values = []
        print("  __init__ ends: state", vars(self))


print("A. the class call")
record = Recorder("A")
print("B. the call returned: state", vars(record))

print("C. the same two steps by hand")
raw = object.__new__(Recorder)
print("step 1, a new empty instance: type", type(raw).__name__, "| state", vars(raw))
returned = Recorder.__init__(raw, "B")
print("step 2, __init__ returned", returned, "| state", vars(raw))
print("two separate objects:", raw is not record, "| same class:", type(raw) is type(record))
```
<!-- out:060-03 -->
```text
A. the class call
  __init__ starts: self is a Recorder with state {}
  __init__ received name = 'A'
  __init__ ends: state {'name': 'A', 'values': []}
B. the call returned: state {'name': 'A', 'values': []}
C. the same two steps by hand
step 1, a new empty instance: type Recorder | state {}
  __init__ starts: self is a Recorder with state {}
  __init__ received name = 'B'
  __init__ ends: state {'name': 'B', 'values': []}
step 2, __init__ returned None | state {'name': 'B', 'values': []}
two separate objects: True | same class: True
```

1. After `A`, the first line printed inside `__init__` shows `self` is already a `Recorder` and its state is `{}`. The instance existed before the first line of `__init__` ran.
2. The second line shows the parameter `name` holds `'A'`.
3. The third shows the state at the end: `{'name': 'A', 'values': []}`.
4. After `B`, the caller sees the same state through the name `record`.
5. After `C`, `raw = object.__new__(Recorder)` creates an empty instance by hand. Its type is `Recorder` and its state is `{}`.
6. `returned = Recorder.__init__(raw, "B")` calls the initializer as the plain function it is. Its three lines print again. It returns `None`, and `raw` now has its state.
7. The last line confirms two separate objects of the same class.

**Common mistake.** Three of them, each named in the original text, each run.

<!-- run:060-04 -->
```python
class Forgetful:
    def __init__(self, name):
        name = name


forgetful = Forgetful("A")
print("Forgetful state:", vars(forgetful))
try:
    forgetful.name
except AttributeError as error:
    print(type(error).__name__ + ":", error)


class ReturnsSelf:
    def __init__(self, name):
        self.name = name
        return self


try:
    ReturnsSelf("A")
except TypeError as error:
    print(type(error).__name__ + ":", error)

log = []


class EffectFirst:
    def __init__(self, name):
        log.append("registered " + repr(name))
        if type(name) is not str or not name:
            raise ValueError("name must be nonempty text")
        self.name = name


try:
    bad = EffectFirst("")
except ValueError as error:
    print(type(error).__name__ + ":", error)
try:
    bad
except NameError as error:
    print(type(error).__name__ + ":", error)
print("the effect stayed:", log)


class ValidateFirst:
    def __init__(self, name):
        if type(name) is not str or not name:
            raise ValueError("name must be nonempty text")
        log.append("registered " + repr(name))
        self.name = name


log.clear()
try:
    ValidateFirst("")
except ValueError as error:
    print(type(error).__name__ + ":", error)
print("no effect before the check:", log)
```
<!-- out:060-04 -->
```text
Forgetful state: {}
AttributeError: 'Forgetful' object has no attribute 'name'
TypeError: __init__() should return None, not 'ReturnsSelf'
ValueError: name must be nonempty text
NameError: name 'bad' is not defined
the effect stayed: ["registered ''"]
ValueError: name must be nonempty text
no effect before the check: []
```

1. `Forgetful.__init__` contains `name = name`. That binds a local name to its own value and stores nothing. The state is `{}`, and reading `forgetful.name` raises `AttributeError: 'Forgetful' object has no attribute 'name'`. How to notice: the error appears later, at the first read, not at construction. The repair is `self.name = name`.
2. `ReturnsSelf.__init__` ends with `return self`. The class call raises `TypeError: __init__() should return None, not 'ReturnsSelf'`. The repair is to delete the `return` line: the class call already returns the instance.
3. `EffectFirst.__init__` appends to an outside list `log` and then validates. With an empty name it raises `ValueError`. The assignment `bad = EffectFirst("")` never completes, so the name `bad` does not exist: `NameError: name 'bad' is not defined`. The log entry stays: `["registered ''"]`. A failed construction does not undo what it already did.
4. `ValidateFirst.__init__` checks first and acts second. The same bad input raises the same error and leaves the log empty. The rule: in `__init__`, validate before any effect that reaches outside the new instance.

**Why a researcher cares.** The `__init__` of a model class is where its whole structure is fixed: which layers exist, of what sizes. [code/transformer.py](../../../code/transformer.py), lines 83 to 93, is the `__init__` of `MultiHeadAttention`. Line 85 validates before anything is built: `assert d_model % n_heads == 0, "d_model must be divisible by n_heads"`. Lines 86 to 93 then store the state: two numbers, four linear layers, a dropout layer and `self.attn = None`. If the check came after the layers were built and the layers had registered themselves somewhere, a failed construction would leave traces, as in the third mistake above. [Transformer line by line, part 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md) reads that `__init__` one line at a time.

## A bound method remembers its receiver

Suppose record is a Recorder instance. Reading `record.add` obtains a **bound method**: an operation associated with that particular receiver. Calling `record.add(4)` supplies record as the first argument to the method's function. For this ordinary method, `Recorder.add(record,4)` performs the corresponding explicit call. The [class tutorial's method explanation](https://docs.python.org/3.14/tutorial/classes.html#method-objects) describes that binding.

Self is an ordinary parameter name following a strong convention; it is not a reserved keyword. Naming it something else would not remove the receiver argument, but would make the code harder to read. Omitting the parameter and hoping Python will silently discard the receiver causes an argument mismatch.

You can store `operation = record.add` and call operation later. It still targets record even if some other name is subsequently rebound to another object. This extends lesson059's callable model: passing a bound method passes an operation together with a particular receiver. It does not copy that receiver or freeze its current state.

### Step by step: where `self` comes from

This part traces `self` through three spellings of the same call, looks inside a bound method, and runs the errors that a missing or misused `self` produces.

#### Idea 1: `record.add(4)` is `Recorder.add(record, 4)`

The rules, from the [Python 3.13 tutorial, "Method Objects"](https://docs.python.org/3.13/tutorial/classes.html#method-objects) and ["Random Remarks"](https://docs.python.org/3.13/tutorial/classes.html#random-remarks):

- "the special thing about methods is that the instance object is passed as the first argument of the function. In our example, the call `x.f()` is exactly equivalent to `MyClass.f(x)`."
- "In general, calling a method with a list of *n* arguments is equivalent to calling the corresponding function with an argument list that is created by inserting the method’s instance object before the first argument."
- "Often, the first argument of a method is called `self`. This is nothing more than a convention: the name `self` has absolutely no special meaning to Python."

**Say it aloud.** The **receiver** is the object in front of the dot in a method call. Read `record.add(4)` as "call add on record with four", and say what happens: "Python calls the function add with record as self and four as value." Read `bound = record.add` as "bound is the method add, already tied to record". Do not say "self is a keyword": it is an ordinary parameter name. Do not say "the method belongs to the instance": the function is stored once on the class, and the bound method is a small object that pairs the function with one instance.

**How to think about it.**

1. *What kind of object is `Recorder.add`?* A function. It has two parameters, `self` and `value`.
2. *What kind of object is `record.add`?* A bound method: the function `Recorder.add` together with the instance `record`. Calling it with one argument calls the function with two.
3. *What are the inputs of `record.add(4)`?* Two: the receiver `record`, written in front of the dot, and `4`, written in the parentheses.
4. *What is fixed and what varies?* The function is fixed and shared. The receiver varies from call to call.
5. *What would break it?* A method defined without the `self` parameter. A call on the class that forgets to supply an instance. Writing `values` where `self.values` is meant.
6. *What is it not saying?* A bound method does not copy the instance and does not freeze its state. It refers to the instance, and it keeps referring to that instance if the name you used is later bound to something else.

**By hand, every step.** Trace the calls for two instances: `record` (named `"A"`) and `other` (named `"B"`).

| Step | Call as written | Function actually called | `self` is | `value` is | `values` of A after | `values` of B after |
|---|---|---|---|---|---|---|
| 1 | `record.add(4)` | `Recorder.add` | instance A | 4 | `[4]` | `[]` |
| 2 | `Recorder.add(record, 5)` | `Recorder.add` | instance A | 5 | `[4, 5]` | `[]` |
| 3 | `Recorder.add(other, 6)` | `Recorder.add` | instance B | 6 | `[4, 5]` | `[6]` |
| 4 | `bound = record.add` then `bound(7)` | `Recorder.add` | instance A | 7 | `[4, 5, 7]` | `[6]` |
| 5 | `record = other` then `bound(8)` | `Recorder.add` | instance A (the bound method kept it) | 8 | `[4, 5, 7, 8]` | `[6]` |

Check by a different route: count the appends per instance. A is the receiver in steps 1, 2, 4 and 5: four values. B is the receiver in step 3: one value. The final lists have four and one.

**In Python, line by line.** The method prints `self.name` each time it runs, so the receiver is visible.

<!-- run:060-05 -->
```python
class Recorder:
    def __init__(self, name):
        self.name = name
        self.values = []

    def add(self, value):
        print(f"  add runs: self.name={self.name!r}, value={value}")
        self.values.append(value)


record = Recorder("A")
other = Recorder("B")

print("1. record.add(4)")
record.add(4)
print("2. Recorder.add(record, 5)")
Recorder.add(record, 5)
print("3. Recorder.add(other, 6)")
Recorder.add(other, 6)

bound = record.add
print("type of record.add:", type(bound).__name__, "| type of Recorder.add:", type(Recorder.add).__name__)
print("bound.__self__ is record:", bound.__self__ is record)
print("bound.__func__ is Recorder.add:", bound.__func__ is Recorder.add)

print("4. bound(7)")
bound(7)
first_object = record
record = other
print("5. after record = other, bound(8)")
bound(8)
print("first object:", first_object.values, "| object now named record:", record.values)
```
<!-- out:060-05 -->
```text
1. record.add(4)
  add runs: self.name='A', value=4
2. Recorder.add(record, 5)
  add runs: self.name='A', value=5
3. Recorder.add(other, 6)
  add runs: self.name='B', value=6
type of record.add: method | type of Recorder.add: function
bound.__self__ is record: True
bound.__func__ is Recorder.add: True
4. bound(7)
  add runs: self.name='A', value=7
5. after record = other, bound(8)
  add runs: self.name='A', value=8
first object: [4, 5, 7, 8] | object now named record: [6]
```

1. Call 1, `record.add(4)`: the method prints `self.name='A'`. The receiver is the first instance.
2. Call 2, `Recorder.add(record, 5)`: the function is taken from the class and the instance is passed by hand as the first argument. The printed line has the same form. This is the "exactly equivalent" call of the rule.
3. Call 3, `Recorder.add(other, 6)`: the same function, a different first argument. `self.name='B'`.
4. `bound = record.add` reads the attribute without calling. `type(bound).__name__` is `method`, and `type(Recorder.add).__name__` is `function`: the same code reached through the instance is a bound method, and reached through the class is a plain function.
5. `bound.__self__ is record` is `True`: the bound method stores its receiver in an attribute named `__self__`. `bound.__func__ is Recorder.add` is `True`: it stores the function in `__func__`. A bound method is that pair.
6. Call 4, `bound(7)`, runs with `self.name='A'`.
7. `first_object = record` keeps a name for the first instance, and `record = other` rebinds `record` to the second instance.
8. Call 5, `bound(8)`, still prints `self.name='A'`. The bound method refers to the object, not to the name `record`.
9. The last line shows the first object with `[4, 5, 7, 8]` and the object now named `record` with `[6]`.

**Common mistake.** Four ways to get `self` wrong, with the real messages.

<!-- run:060-06 -->
```python
class NoSelf:
    def add(value):
        return value


try:
    NoSelf().add(4)
except TypeError as error:
    print("no self parameter:", type(error).__name__ + ":", error)


class Recorder:
    def __init__(self, name):
        self.name = name
        self.values = []

    def add(self, value):
        self.values.append(value)


try:
    Recorder.add(4)
except TypeError as error:
    print("called on the class with no instance:", type(error).__name__ + ":", error)


class LocalOnly:
    def __init__(self):
        values = []

    def add(self, value):
        values.append(value)


try:
    LocalOnly().add(4)
except NameError as error:
    print("forgot self. in front of values:", type(error).__name__ + ":", error)

values = []
instance = LocalOnly()
instance.add(4)
print("with a global values list:", values, "| instance state:", vars(instance))


class OtherName:
    def __init__(this, name):
        this.name = name

    def shout(this):
        return this.name.upper()


print("another name for the receiver still works:", OtherName("quiet").shout())
```
<!-- out:060-06 -->
```text
no self parameter: TypeError: NoSelf.add() takes 1 positional argument but 2 were given
called on the class with no instance: TypeError: Recorder.add() missing 1 required positional argument: 'value'
forgot self. in front of values: NameError: name 'values' is not defined
with a global values list: [4] | instance state: {}
another name for the receiver still works: QUIET

```

1. `NoSelf.add` is defined as `def add(value):`, with no `self`. The call `NoSelf().add(4)` passes two arguments, the instance and 4, to a function that takes one: `NoSelf.add() takes 1 positional argument but 2 were given`. The message counts the receiver. When a message says one more argument was given than you wrote, look for a missing `self` in the `def`.
2. `Recorder.add(4)` calls the function through the class and supplies one argument. Python binds `self` to `4` and has nothing for `value`: `Recorder.add() missing 1 required positional argument: 'value'`. The repair is to call on an instance: `record.add(4)`.
3. `LocalOnly.__init__` writes `values = []`, which binds a local name for that call. `add` instead reads the bare name in `values.append(value)`. It follows the ordinary scope rules, not attribute lookup: local names, enclosing function names, module globals, then built-ins. In the first call none supplies `values`, so it raises `NameError`. After `values = []` at module level, the same method finds that global list and changes it to `[4]`; `vars(instance)` stays `{}`. The repair is `self.values` in both methods, so both reach this instance's attribute. The [Python 3.13 name-resolution rules](https://docs.python.org/3.13/reference/executionmodel.html#resolution-of-names) distinguish binding a name from reading it.
4. `OtherName` uses the parameter name `this` in place of `self`, and works: the output is `QUIET`. The name is a convention. Keep the convention, because every reader of Python expects `self`.

**Why a researcher cares.** A callback can keep a receiver in several ways. In [code/transformer.py](../../../code/transformer.py), line 158 passes a lambda that retains this encoder layer's `self` and calls `self.self_attn`. Line 159 passes the callable sub-module `self.ffn`; its methods run with that feed-forward object as their receiver. Neither callback is a bound method. Each encoder layer reaches its own attention and feed-forward weights through these attributes. A training script that stores `step = optimizer.step` and calls `step()` later does store a bound method: it keeps its optimizer as receiver. Lesson 059 introduced callbacks; here the extra question is which object each callback keeps.

## Separate class attributes from instance attributes

An assignment directly in the class body, such as `kind = "integer observations"`, defines a **class attribute**. An assignment through self during initialization defines an **instance attribute**. For the ordinary data attributes in this lesson, lookup checks the instance's own attributes before falling back to the class. Later features such as properties have additional lookup rules; this simple explanation is not the entire descriptor system.

An immutable class label can appropriately be shared. A mutable class list used for every object's measurements can accidentally combine unrelated experiments. Calling `first.values.append(3)` mutates whichever list attribute lookup finds. If values exists only on the class, both instances see that same list.

By contrast, `first.kind = "local label"` stores an instance attribute for first; it does not assign Recorder.kind. It **shadows** the class attribute for that instance's future lookups. Distinguish mutation of a shared object from rebinding one instance attribute. These are the object-level versions of the aliasing rules from lesson033.

Predict this program before running it:

```python
class SharedRecorder:
    values = []

left = SharedRecorder()
right = SharedRecorder()
left.values.append(3)
print("shared", left.values, right.values)

class Recorder:
    kind = "integer observations"

    def __init__(self, name):
        if type(name) is not str or not name:
            raise ValueError("name must be nonempty text")
        self.name = name
        self.values = []

    def add(self, value):
        if type(value) is not int:
            raise ValueError("observation must be an integer")
        self.values.append(value)

    def snapshot(self):
        return tuple(self.values)

first = Recorder("A")
second = Recorder("B")
saved_add = first.add
saved_add(2)
Recorder.add(first, 5)
print("separate", first.snapshot(), second.snapshot())
first.kind = "local label"
print("labels", first.kind, second.kind)
print("class label", Recorder.kind)
alias = first
alias.add(9)
print("aliased", first.snapshot(), alias is first)
print("type", type(first) is Recorder)
```

Expected output:

```text
shared [3] [3]
separate (2, 5) ()
labels local label integer observations
class label integer observations
aliased (2, 5, 9) True
type True
```

SharedRecorder has no custom initializer; ordinary instance construction still works. Its list was created once when the class body ran. Recorder instead evaluates `[]` separately on every successful initialization. Stored bound methods do not merge the two objects, but assigning alias=first does create a second name for the first object.

Recorder is deliberately transparent: callers can access its public values list directly. The add method validates its own calls, but `first.values.append("bad")` would bypass that check. An object contract must describe the supported operations and ownership boundaries; merely putting data in a class does not enforce every invariant.

### Step by step: where an attribute is stored, and where a lookup finds it

This part looks at where each attribute lives (`vars` of the instance against `vars` of the class), runs the shared-list bug and a quieter relative of it, and then shows shadowing step by step. The original program above is not repeated; each snippet isolates one fact.

#### Idea 1: two places to store, one order to search

The rules, from the [Python 3.13 tutorial, "Class and Instance Variables"](https://docs.python.org/3.13/tutorial/classes.html#class-and-instance-variables) and "Random Remarks":

- "Generally speaking, instance variables are for data unique to each instance and class variables are for attributes and methods shared by all instances of the class".
- "shared data can have possibly surprising effects involving mutable objects such as lists and dictionaries. For example, the *tricks* list in the following code should not be used as a class variable because just a single list would be shared by all *Dog* instances".
- "If the same attribute name occurs in both an instance and in a class, then attribute lookup prioritizes the instance".

**Say it aloud.** Read `values = []` written directly in a class body as "a class attribute named values, one list for the whole class". Read `self.values = []` inside `__init__` as "an instance attribute named values, a new list for each instance". Read `left.values.append(3)` as "find values starting from left, then append three to whatever list was found". Read `right.values = []` as "store a new attribute named values on right". The first is a lookup followed by a mutation. The second is an assignment. They follow different rules, and that difference is the whole section.

**How to think about it.** Two questions settle every case.

1. *Is this line reading an attribute or assigning one?* Reading `x.name` searches: first the instance's own state, then the class. Assigning `x.name = value` does not search: it stores on the instance `x`, always. (This is the rule for the ordinary attributes of this lesson; the original text notes that properties add further rules.)
2. *After the lookup, does the line mutate the object it found, or rebind a name?* `x.values.append(3)` mutates the found list, wherever it lives. If it lives on the class, every instance sees the change.

Then ask the design question: *should this data be the same for every instance, forever?* If yes and it is immutable (a label, a constant), a class attribute is fine. If it is a list, a dictionary or anything that will be changed per instance, create it in `__init__`.

**By hand, every step.** Trace this program. `SharedRecorder` has the class attribute `values = []` and no `__init__`. Call the one list L.

| Step | Statement | Read or assign? | Where the name is found or stored | `vars(left)` | `vars(right)` | L (on the class) |
|---|---|---|---|---|---|---|
| 1 | `left = SharedRecorder()` | — | — | `{}` | — | `[]` |
| 2 | `right = SharedRecorder()` | — | — | `{}` | `{}` | `[]` |
| 3 | `left.values.append(3)` | read, then mutate | not on `left`; found on the class: L | `{}` | `{}` | `[3]` |
| 4 | read `right.values` | read | not on `right`; found on the class: L | `{}` | `{}` | `[3]` |
| 5 | `right.values = []` | assign | stored on `right` (a new list M) | `{}` | `{'values': []}` | `[3]` |
| 6 | `right.values.append(8)` | read, then mutate | found on `right`: M | `{}` | `{'values': [8]}` | `[3]` |
| 7 | read `left.values` | read | not on `left`; found on the class: L | `{}` | `{'values': [8]}` | `[3]` |

Check by a different route: count list objects. The class body ran once and built one list, L. Step 5 built a second list, M. `left` never received a list of its own, so `vars(left)` is `{}` at every step. The same mechanism answers the original text's exercise 4. There the first instance appends `8`, and the second assigns `[]` with no later append: the first instance, second instance and class show `[8]`, `[]` and `[8]`.

**In Python, line by line.**

<!-- run:060-07 -->
```python
class SharedRecorder:
    values = []


left = SharedRecorder()
right = SharedRecorder()
print("state of left:", vars(left), "| state of right:", vars(right))
print("'values' is stored on the class:", "values" in vars(SharedRecorder))

left.values.append(3)
print("after left.values.append(3):", left.values, right.values, SharedRecorder.values)
print("one list object:", left.values is right.values is SharedRecorder.values)
print("state of left is still:", vars(left))


class Run:
    steps = 0
    losses = []

    def log(self, loss):
        self.steps += 1
        self.losses.append(loss)


a = Run()
b = Run()
a.log(0.9)
a.log(0.7)
b.log(5.0)
print("steps:", a.steps, b.steps, Run.steps)
print("losses of a:", a.losses)
print("losses of b:", b.losses)
print("state of a:", vars(a), "| state of b:", vars(b))
```
<!-- out:060-07 -->
```text
state of left: {} | state of right: {}
'values' is stored on the class: True
after left.values.append(3): [3] [3] [3]
one list object: True
state of left is still: {}
steps: 2 1 0
losses of a: [0.9, 0.7, 5.0]
losses of b: [0.9, 0.7, 5.0]
state of a: {'steps': 2} | state of b: {'steps': 1}
```

1. `SharedRecorder` has one statement in its body: `values = []`. It runs once, when the class statement runs.
2. Both instances have the state `{}`: they own nothing. `"values" in vars(SharedRecorder)` is `True`: the list is stored on the class.
3. `left.values.append(3)` looks up `values` (found on the class) and appends. Reading through `left`, through `right` and through the class all show `[3]`.
4. `left.values is right.values is SharedRecorder.values` is `True`: one object reached three ways.
5. `vars(left)` is still `{}`. The append did not give `left` an attribute.
6. The class `Run` has two class attributes: `steps = 0` and `losses = []`. Its method `log` runs `self.steps += 1` and `self.losses.append(loss)`.
7. `a.log(0.9)`, `a.log(0.7)` and `b.log(5.0)` are three calls. The step counts print as `2 1 0`: `a` counted 2, `b` counted 1, and the class still says 0.
8. The losses of `a` and the losses of `b` are both `[0.9, 0.7, 5.0]`: two experiments mixed into one list.
9. The states explain it. `vars(a)` is `{'steps': 2}` and `vars(b)` is `{'steps': 1}`. The statement `self.steps += 1` means `self.steps = self.steps + 1`: a read (found on the class the first time, value 0) and then an assignment (stored on the instance). So the counters separated by themselves. `self.losses.append(loss)` is a read and a mutation, never an assignment, so no instance ever received its own list.

The two attributes were written the same way in the class body and behaved in opposite ways. The integer looked safe because `+=` on an integer assigns. The list failed because `append` mutates. The counter is still a trap: it works only by accident of the operator.

**Picture.** Look first at the top box: the class object `Recorder`, made once. It holds the class attribute `kind` and the three functions. Then look at the two lower boxes: the instances, each with its own `name` and `values`. The dashed arrows are the search order for a read: first the instance's own box, and, when the name is not there, the class's box. The left instance also holds its own `kind`, so `first.kind` stops at the instance and never reaches the class: that is shadowing. At the bottom, the names `first` and `alias` both point at the left instance (two names, one object), and `second` points at the right one. Conclude: a method call such as `second.add(...)` finds `add` on the class, and the data it changes is in the instance's own box.

![A class object box above two instance boxes; dashed arrows show that a lookup tries the instance first and then the class; two names point at the first instance and one at the second](../../figures/060_class_and_instances.png)

#### Idea 2: the repair, and shadowing step by step

**Say it aloud.** To **shadow** is to hide a name by defining the same name closer to where the lookup starts. Read `a.kind = "local label"` as "store kind on a; from now on a dot kind finds a's own value, and the class's value is hidden for a only".

**In Python, line by line.**

<!-- run:060-08 -->
```python
class Run:
    kind = "training run"

    def __init__(self):
        self.steps = 0
        self.losses = []

    def log(self, loss):
        self.steps += 1
        self.losses.append(loss)


a = Run()
b = Run()
a.log(0.9)
a.log(0.7)
b.log(5.0)
print("state of a:", vars(a))
print("state of b:", vars(b))
print("separate lists:", a.losses is not b.losses)

print("kind before:", a.kind, "|", b.kind, "| in vars(a):", "kind" in vars(a))
a.kind = "local label"
print("after a.kind = ...:", a.kind, "|", b.kind, "|", Run.kind, "| in vars(a):", "kind" in vars(a))
Run.kind = "new default"
print("after Run.kind = ...:", a.kind, "|", b.kind, "|", Run.kind)
del a.kind
print("after del a.kind:", a.kind, "| in vars(a):", "kind" in vars(a))
```
<!-- out:060-08 -->
```text
state of a: {'steps': 2, 'losses': [0.9, 0.7]}
state of b: {'steps': 1, 'losses': [5.0]}
separate lists: True
kind before: training run | training run | in vars(a): False
after a.kind = ...: local label | training run | training run | in vars(a): True
after Run.kind = ...: local label | new default | new default
after del a.kind: new default | in vars(a): False
```

1. The repaired `Run` keeps the immutable label `kind` on the class and creates `steps` and `losses` in `__init__`, once per instance.
2. After the same three calls, `vars(a)` and `vars(b)` each hold their own counter and their own list, and `a.losses is not b.losses` is `True`.
3. Before any assignment, `a.kind` and `b.kind` both find the class's value, and `"kind" in vars(a)` is `False`.
4. `a.kind = "local label"` stores on `a`. Now `a.kind` is the local value, `b.kind` and `Run.kind` are unchanged, and `"kind" in vars(a)` is `True`.
5. `Run.kind = "new default"` assigns on the class. `b`, which has no attribute of its own, now reads the new default. `a` still reads its own value. This is the answer to the original text's exercise 5.
6. `del a.kind` removes the instance's attribute. The next read of `a.kind` falls through to the class and finds `new default`.

**Common mistake.** Declaring per-instance containers in the class body because it looks like a tidy list of fields: `losses = []`, `cache = {}`, `history = []` under the `class` line. Every instance then shares them. How to notice: `vars(instance)` does not contain the name, and `a.losses is b.losses` is `True`. A second symptom: results from one experiment appear in another, in the order the experiments ran. The repair is to create each container in `__init__` with `self.`. The same sharing happens through a mutable default argument, `def __init__(self, losses=[])` (lesson 034's rule that defaults are created once, at definition time); "More practice", problem 3, runs it.

**Why a researcher cares.** A hyperparameter sweep creates one object per configuration: several models, several loggers, several metric trackers. If a tracker's list is a class attribute, every configuration writes into one list, and the curve for the last configuration contains the points of all of them. Nothing fails. PyTorch's `nn.Module` makes the right choice for its registries: they are created per instance inside `Module.__init__`. That is why every model class must run that `__init__` first: in [code/transformer.py](../../../code/transformer.py), the line `super().__init__()` is the first statement of every `__init__` (lines 84, 117, 135, 151 and on), and each assignment after it, such as `self.w_1 = nn.Linear(d_model, d_ff)` on line 118, stores a per-instance attribute. The last section of this lesson builds a small version of that mechanism.

## Ownership determines which changes can cross a boundary

An **object invariant** is a condition expected to hold after successful construction and at the boundaries of supported operations. For a vector of counts, choose: values form a finite ordered tuple of nonnegative exact integers, excluding bool. Empty data is permitted and has total zero. We will preserve the invariant using a constructor and one replacement method.

The constructor accepts a plain list or tuple. Restricting the container deliberately avoids silently consuming an arbitrary or infinite iterator. Converting it to a tuple separates the stored outer sequence from later list edits. Since validated integers are immutable, sharing their references causes no nested mutation problem. With nested lists as elements, this same conversion would not provide an independent deep snapshot.

Store the tuple as `_values`. A leading underscore marks a non-public implementation detail by convention. It does not make assignment impossible: a caller can still write object._values directly. The intended invariant is maintained by the supported API, not guaranteed against deliberate internal modification. Full access-control machinery is unnecessary for understanding this distinction.

Return the immutable tuple through values(). A caller can retain that tuple as a snapshot while the object later replaces its own reference. Returning a live mutable list instead would let a caller alter state without passing through validation. Copying at every boundary is not automatically best, but every shared mutable boundary requires an explicit policy.

### Step by step: who can change the stored data

This part states the invariant in words and symbols, shows an object that leaks its storage in both directions, and then runs the original `CountVector` to show each boundary closed and the one boundary that a convention cannot close.

#### Idea 1: an invariant, and the two boundaries it must survive

**Say it aloud.** An **object invariant** is a statement about the state that is true after construction and after every supported operation. For the count vector, say: "the stored values are a tuple of integers, each at least zero, and none of them is a Boolean." In symbols the original text writes `c = (c₀, …, cₙ₋₁)` with each `cᵢ ∈ {0, 1, 2, …}`; read that as "c is the tuple c zero through c n minus one, and each c i is a member of the set zero, one, two, and so on". Read `self._values` as "self dot underscore values": the leading underscore says "not for outside use".

**How to think about it.** Data crosses the edge of an object at two moments: on the way in (constructor and update arguments) and on the way out (return values). At each crossing ask one question: *after this line, does anyone outside the object hold a reference to the same mutable thing the object stores?* If yes, the outside can change the state without passing through any check.

1. *On the way in.* If `__init__` stores the caller's list itself, the caller still holds that list. Appending to it later changes the object.
2. *On the way out.* If a method returns the stored list itself, the receiver of the return value can change the object.
3. *The repair in both directions* is to make the stored thing something that cannot be changed (a tuple of immutable items), or to copy at the crossing.
4. *What is it not saying?* A tuple is not a deep copy. It fixes which objects it holds. If those objects are themselves lists, they can still change. `CountVector` is safe because it admits only integers, and an integer cannot be changed.
5. *What about the underscore?* It is a message to readers, not a lock. The [Python 3.13 tutorial, "Private Variables"](https://docs.python.org/3.13/tutorial/classes.html#private-variables) says: "“Private” instance variables that cannot be accessed except from inside an object don’t exist in Python. However, there is a convention that is followed by most Python code: a name prefixed with an underscore (e.g. `_spam`) should be treated as a non-public part of the API".

**By hand, every step.** Trace two designs on the same four statements: `source = [2, 5]`; construct from `source`; `source.append(-100)`; read the stored values.

Design 1, `LeakyCounts`, whose `__init__` is `self.values = values`:

1. `source = [2, 5]` builds a list; call it L. (List display.)
2. `leaky = LeakyCounts(source)` runs `self.values = values`. The parameter `values` refers to L, so the attribute refers to L. No copy. (Passing an object does not copy it, lesson 034.)
3. `source.append(-100)` mutates L. L is now `[2, 5, -100]`.
4. `leaky.values` is L: `[2, 5, -100]`. The object's state changed, and no method of the object ran.

Design 2, `CountVector`, whose `replace` builds `candidate = tuple(values)`:

1. `source = [2, 5]` builds L.
2. `CountVector(source)` runs `tuple(values)`: a new tuple T holding the same two integers, `(2, 5)`. After the checks, `self._values = T`.
3. `source.append(-100)` mutates L. T is a different object and cannot be changed.
4. `safe.values()` returns T: `(2, 5)`.

Check by a different route: ask `leaky.values is source`. For design 1 it must be `True` (one object, two references). For design 2 the stored object is a tuple, so it cannot be the list.

**In Python, line by line.** `CountVector` here is the original text's class with its `replace`, `values` and `total` methods; `__repr__` and `__eq__` come in the next sections.

In `replace`, the first check permits only a plain list or tuple. `tuple(values)` builds the proposed stored sequence. The expression `type(value) is not int or value < 0 for value in candidate` generates one rejection test per entry. `any(...)` stops at the first true test and otherwise returns false, including for an empty candidate. `type(True)` is `bool`, so `type(True) is not int` is true even though `True >= 0` is also true. The `or` stops there; it need not evaluate the range test. Only after all entries pass does `self._values = candidate` commit the update.

<!-- run:060-09 -->
```python
class LeakyCounts:
    def __init__(self, values):
        self.values = values


source = [2, 5]
leaky = LeakyCounts(source)
source.append(-100)
print("leaky after the caller's append:", leaky.values, "| same list:", leaky.values is source)


class CountVector:
    def __init__(self, values):
        self.replace(values)

    def replace(self, values):
        if type(values) not in (list, tuple):
            raise ValueError("values must be a finite list or tuple")
        candidate = tuple(values)
        if any(type(value) is not int or value < 0 for value in candidate):
            raise ValueError("counts must be nonnegative integers")
        self._values = candidate

    def values(self):
        return self._values

    def total(self):
        return sum(self._values)


source = [2, 5]
safe = CountVector(source)
source.append(-100)
print("safe after the caller's append: ", safe.values(), "| total", safe.total())

kept = safe.values()
try:
    kept.append(1)
except AttributeError as error:
    print("the returned tuple cannot grow:", type(error).__name__ + ":", error)

try:
    CountVector(iter([1, 2]))
except ValueError as error:
    print("an iterator is refused:", error)

safe._values = (-1,)
print("underscore is a convention only:", safe.values(), "| total", safe.total())

inner = [1, 2]
outer = tuple([inner, [3]])
inner.append(99)
print("a tuple of lists still shows the change:", outer)
```
<!-- out:060-09 -->
```text
leaky after the caller's append: [2, 5, -100] | same list: True
safe after the caller's append:  (2, 5) | total 7
the returned tuple cannot grow: AttributeError: 'tuple' object has no attribute 'append'
an iterator is refused: values must be a finite list or tuple
underscore is a convention only: (-1,) | total -1
a tuple of lists still shows the change: ([1, 2, 99], [3])
```

1. `LeakyCounts` stores its argument directly. After the caller appends `-100` to `source`, the object holds `[2, 5, -100]`, and `leaky.values is source` is `True`. A negative count entered the object and no check ran.
2. `CountVector(source)` followed by the same append still holds `(2, 5)`, with total 7.
3. `kept = safe.values()` is the stored tuple. `kept.append(1)` fails: `'tuple' object has no attribute 'append'`. The way out is closed as well, because a tuple offers no operation that changes it.
4. `CountVector(iter([1, 2]))` is refused with the class's own message. The contract accepts a list or a tuple only, so that construction can never consume an iterator of unknown or endless length (lesson 059).
5. `safe._values = (-1,)` succeeds. The underscore did not prevent it, and the object now reports total `-1`: the invariant is broken. The contract covers callers who use the supported methods. It does not, and in Python cannot, cover callers who assign to the internals.
6. The last three lines show the limit of the tuple conversion: a tuple of lists still shows a change made to an inner list.

**Common mistake.** Returning the object's own list from a method ("a getter") and then being surprised that data changed with no call to `add` or `replace`. How to notice: `obj.values() is obj.values()` is `True` and the returned thing has an `append`. A related check for the way in: after construction, change the argument you passed and print the object. The repair is a decision written in the class's contract: store an immutable snapshot, or return a copy (`list(self._values)`), or document that the list is shared on purpose.

**Why a researcher cares.** Deep-learning code shares storage on purpose, and the same question decides whether that is a feature or a bug. In [code/transformer.py](../../../code/transformer.py), lines 286 and 287 make three layers hold one weight object: `self.tgt_embed.lut.weight = self.src_embed.lut.weight` and `self.generator.weight = self.src_embed.lut.weight`. That is weight tying from the paper, and it is exactly "two attributes refer to one mutable object": an update through one is an update to all three. The same mechanism by accident is the bug in which a dataset object returns its internal array, an augmentation step modifies the batch in place, and every later epoch trains on altered data. [Chapter 7](../../../tutorial/07_transformer_architecture.md) describes the shared embedding matrix.

## Validate a candidate before committing a state change

Consider replacing counts `(2,5)` with `[7,-1]`. If a method deletes the old values, appends seven, then discovers the negative entry, it has left a partial update after failure. That behavior is sometimes intentional in stream processing, but it is unsuitable for our replacement contract.

Instead, build and validate the entire **candidate** in local variables. Only after every check succeeds assign it to self._values. Then either the replacement succeeds completely, or a validation exception leaves the prior stored tuple unchanged. This is a precise exception guarantee for this method's own state; it does not promise to undo arbitrary work elsewhere in a program.

Proof follows execution order. Before the final assignment, the method reads its inputs and constructs a candidate but never rebinds self._values. Every rejection occurs in that prefix. If execution reaches the assignment, all candidate elements have passed the invariant's conditions. Thus a previously valid object remains valid on either path, assuming callers use the API rather than editing its internals.

### Step by step: all of the update, or none of it

This part runs the two designs of `replace` side by side on a bad input, traces each by hand, and slows the original text's proof down to one line of code per step.

#### Idea 1: where the first write to the stored state happens

**Say it aloud.** A **candidate** is a complete proposed new state, held in a local name. To **commit** is to make the candidate the stored state, with one assignment. Read `self._values = candidate` as "replace this instance's stored reference with the validated tuple". Say the rule as: "every line that can fail comes before the one line that changes the stored state."

**How to think about it.** For any method that updates state and can reject its input, find two line numbers: the first line that modifies the stored state, and the last line that can raise. Ask: *is the last line that can raise above the first line that modifies?* If yes, a rejection leaves the object as it was. If no, there is a window in which a failure leaves a half-finished update. The guarantee is about this object's own state. It says nothing about effects elsewhere (a file written, a log appended), which is why the original text limits the claim.

**By hand, every step.** Both designs start with the stored counts 2 and 5 and receive `replace([7, -1])`.

Design 1, `PartialUpdate.replace`: clear the stored list, then check and append one value at a time.

| Step | Line executed | Stored state after the line | Can this line raise? |
|---|---|---|---|
| 1 | `self._values.clear()` | `[]` | no |
| 2 | loop: `value = 7`; the check passes | `[]` | yes (not this time) |
| 3 | `self._values.append(7)` | `[7]` | no |
| 4 | loop: `value = -1`; the check fails; `raise ValueError` | `[7]` | yes: raises |

The first modifying line is step 1. The last line that can raise is step 4. The raise comes after the modification, so the object is left holding `[7]`: neither the old state nor the requested one.

Design 2, `CandidateFirst.replace`: build a tuple in a local name, check all of it, then assign.

| Step | Line executed | Local `candidate` | Stored state after the line | Can this line raise? |
|---|---|---|---|---|
| 1 | `candidate = tuple(values)` | `(7, -1)` | `(2, 5)` | yes (if `values` is not iterable) |
| 2 | loop: `value = 7`; the check passes | `(7, -1)` | `(2, 5)` | yes (not this time) |
| 3 | loop: `value = -1`; the check fails; `raise ValueError` | `(7, -1)` | `(2, 5)` | yes: raises |
| — | `self._values = candidate` | — | not reached | no |

The only modifying line is the last one, and it is below every line that can raise. The object still holds `(2, 5)`.

Check by a different route: test, not only the exception type, but the whole state before and after. The snippet stores `before`, attempts the bad replacement, reads `after` and compares.

The proof in the original text, one sentence per fact:

1. *To be shown.* If the object satisfied the invariant before `replace` was called, it satisfies the invariant afterwards, whether `replace` returns or raises.
2. *What may be assumed.* The object was valid before the call, and nobody assigns to `_values` from outside.
3. *Every line above the final assignment only reads its inputs and writes local names.* So while those lines run, `self._values` is the same valid tuple as before.
4. *Every `raise` is on one of those lines.* So if the method raises, `self._values` is unchanged and still valid.
5. *If the final assignment is reached, every check has passed.* So `candidate` is a tuple of nonnegative exact integers, and after the assignment the object is valid.
6. *Either case 4 or case 5 happens.* So the invariant holds after the call. The assumption in step 2 is used in step 3: an outside write to `_values` during the call would break "the same valid tuple as before".

**In Python, line by line.**

<!-- run:060-10 -->
```python
class PartialUpdate:
    def __init__(self, values):
        self._values = []
        self.replace(values)

    def replace(self, values):
        self._values.clear()
        for value in values:
            if type(value) is not int or value < 0:
                raise ValueError("counts must be nonnegative integers")
            self._values.append(value)


class CandidateFirst:
    def __init__(self, values):
        self.replace(values)

    def replace(self, values):
        candidate = tuple(values)
        for value in candidate:
            if type(value) is not int or value < 0:
                raise ValueError("counts must be nonnegative integers")
        self._values = candidate


for cls in (PartialUpdate, CandidateFirst):
    counts = cls([2, 5])
    before = tuple(counts._values)
    try:
        counts.replace([7, -1])
    except ValueError as error:
        print(f"{cls.__name__}: rejected: {error}")
    after = tuple(counts._values)
    print(f"  before {before} | after {after} | unchanged: {before == after}")
    counts.replace([7, 1])
    print(f"  a valid replacement gives {tuple(counts._values)}")
```
<!-- out:060-10 -->
```text
PartialUpdate: rejected: counts must be nonnegative integers
  before (2, 5) | after (7,) | unchanged: False
  a valid replacement gives (7, 1)
CandidateFirst: rejected: counts must be nonnegative integers
  before (2, 5) | after (2, 5) | unchanged: True
  a valid replacement gives (7, 1)
```

1. The two classes use different storage: `PartialUpdate` initializes a list and edits it in `replace`; `CandidateFirst` builds a tuple in `replace` and assigns it after validation.
2. `for cls in (PartialUpdate, CandidateFirst):` runs the same test on each class. A class is an object, so it can be an item of a tuple and can be called through the loop variable: `cls([2, 5])`.
3. `before = tuple(counts._values)` records the state. (The test reads the internal attribute directly. A test may look inside; ordinary callers should not.)
4. `counts.replace([7, -1])` is attempted. Both designs raise the same `ValueError` with the same message. A test that checked only the exception would pass for both.
5. `after` shows the difference. `PartialUpdate` went from `(2, 5)` to `(7,)`: `unchanged: False`. `CandidateFirst` stayed at `(2, 5)`: `unchanged: True`.
6. A valid replacement `[7, 1]` works in both designs. The partial-update bug is invisible on good input.

**Picture.** Read each row from left to right. In the top row every box is stored state; in the bottom row the dotted blue boxes are a local candidate. The label above each box names the step. The top row changes as it goes: the stored list `[2, 5]` becomes `[]`, then `[7]`, and when `-1` fails the check it stays at `[7]`. The hatched red boxes mark a partial update. In the bottom row the candidate `(7, -1)` is checked while the stored tuple stays `(2, 5)`. When `-1` fails, that stored tuple is still `(2, 5)` (green outline). Conclude: put the write to stored state after validation. In the notebook, a valid candidate instead reaches the final assignment; the figure then shows the committed tuple.

![Two rows of state boxes for a rejected update: the first design ends holding a partial list, the second builds a candidate aside and ends with the stored state unchanged](../../figures/060_validate_then_commit.png)

**Common mistake.** Testing a rejected update with only `assertRaises` (lesson 035), as in step 4 above. Both designs pass that test. The partial update is found only by asserting on the state after the failure. Write rejection tests in two parts: the error is raised, and the object equals what it was.

**Why a researcher cares.** A training step is an update of a large state: the model's parameters, the optimizer's running averages and the step counter. A run that fails in the middle of a step, or is interrupted between saving the model and saving the optimizer, can leave a checkpoint whose parts come from different steps. Resuming from it gives a run that differs from an uninterrupted one, and the difference is hard to trace. The common repair is this section's pattern at the level of files: write the complete new checkpoint to a temporary file, and rename it over the old one as the final action. [Chapter 44](../../../tutorial/44_debugging_training_runs.md) of the main tutorial works through training failures, and [Chapter 60](../../../tutorial/60_testing_ml_code.md) is about testing model code.

## Representation and equality are explicit choices

`repr(value)` requests a developer-facing text representation; `__repr__` supplies that text for our class. It must return a string. We will display `CountVector((2, 5))`, exposing both the type name and the stored values. This representation describes current state. It is not a file format, an ownership guarantee, or permission to execute displayed text as code.

`__eq__` supplies the class's equality rule. Here two CountVector instances are equal when their ordered count tuples are equal. Identity still uses is: distinct objects can compare equal, and aliases always identify the same object. Equality does not compare memory addresses or rerun a sampling experiment.

For an unsupported operand type, return the singleton NotImplemented. This means this implementation does not define that comparison; Python can attempt the other operand's comparison, then equality can fall back to identity if neither supplies a result. Returning False would assert a supported comparison with a negative answer. Returning NotImplemented is different from raising NotImplementedError, an exception used for an unimplemented operation. See the [rich-comparison contract](https://docs.python.org/3.14/reference/datamodel.html#object.__eq__).

Our demonstration sometimes calls __eq__ directly to inspect that returned sentinel. Ordinary application code uses `left == right`, which invokes the comparison protocol. Test the sentinel with `is NotImplemented`, not by treating it as a truth value.

```python
class CountVector:
    def __init__(self, values):
        self.replace(values)

    def replace(self, values):
        if type(values) not in (list, tuple):
            raise ValueError("values must be a finite list or tuple")
        candidate = tuple(values)
        if any(type(value) is not int or value < 0 for value in candidate):
            raise ValueError("counts must be nonnegative integers")
        self._values = candidate

    def values(self):
        return self._values

    def total(self):
        return sum(self._values)

    def __repr__(self):
        return f"CountVector({self._values!r})"

    def __eq__(self, other):
        if type(self) is not CountVector or type(other) is not CountVector:
            return NotImplemented
        return self._values == other._values

source = [2, 5]
left = CountVector(source)
right = CountVector([2, 5])
source.append(100)
print(repr(left))
print("total", left.total())
print("equal and identical", left == right, left is right)
print("unsupported", left.__eq__((2, 5)) is NotImplemented)
print("tuple equality", left == (2, 5))
kept = left.values()
try:
    left.replace([3, True])
except ValueError:
    print("replacement rejected")
print("preserved", left.values(), kept)
left.replace([7])
print("replaced", left.values(), kept)
print("equal afterward", left == right)
try:
    hash(left)
except TypeError:
    print("unhashable")
```

Expected output:

```text
CountVector((2, 5))
total 7
equal and identical True False
unsupported True
tuple equality False
replacement rejected
preserved (2, 5) (2, 5)
replaced (7,) (2, 5)
equal afterward False
unhashable
```

In the representation, the f prefix marks a formatted string and `!r` requests repr of the inserted tuple. Parentheses and the comma in `(7,)` identify a one-element tuple. The generator expression inside any checks candidate elements without constructing a second list of truth values; the earlier candidate tuple has already fixed the finite outer input.

The exact-type checks in equality deliberately restrict this lesson's value relation to this class. General inheritance-compatible equality is an additional design problem. No subclass contract is being promised by this small example.

### Step by step: special methods, added one at a time

This part starts with `Counts`, which has only `__init__`. Steps 2–5 demonstrate `__repr__`, `__eq__`, `__len__` and `__getitem__`; the independent snippets in steps 4–5 omit `__eq__` to focus on length and indexing. Step 6 switches to `Scale` to demonstrate `__call__`. Each step shows the ordinary syntax that the method supports. The original `CountVector` program above is not repeated.

A **special method** is a method whose name has two underscores on each side. Python calls it for you when you use a piece of built-in syntax on the object: `repr(x)`, `x == y`, `len(x)`, `x[i]`, `x(...)`. One rule applies to all of them, from the [Python 3.13 data model, "Special method lookup"](https://docs.python.org/3.13/reference/datamodel.html#special-lookup): "For custom classes, implicit invocations of special methods are only guaranteed to work correctly if defined on an object’s type, not in the object’s instance dictionary." So special methods are defined in the class body, not stored on one instance.

**Picture.** Use this table as the map of the section. Read each row from left to right: the syntax you write, the method Python calls on the class, and what the object can do once the method exists. The blue numbers are the order in which the steps below add them. Conclude: none of these behaviours is built into "being an object"; each one exists because one method was defined.

![A table with six rows, one per special method from init to call, giving the syntax that triggers it and the behaviour it unlocks](../../figures/060_special_methods.png)

#### Step 1: with only `__init__`

**Say it aloud.** "A new class starts with two defaults: its representation is its type name and a memory address, and its equality is identity."

**How to think about it.** Before adding anything, ask what Python already gives every object. The data model says: "By default, `object` implements `__eq__()` by using `is`", and `repr` falls back to "a string enclosed in angle brackets that contains the name of the type of the object together with additional information often including the name and address of the object" ([`repr`, Python 3.13](https://docs.python.org/3.13/library/functions.html#repr)). Nothing else: no length, no indexing, no iteration, no calling.

**In Python, line by line.**

<!-- run:060-11 -->
```python
class Counts:
    def __init__(self, values):
        self._values = tuple(values)


a = Counts([2, 5])
b = Counts([2, 5])

text = repr(a)
print("default repr:", text[:text.index(" at ")], "at <a memory address>>")
print("a == b:", a == b, "| a == a:", a == a, "| a is b:", a is b)
print("hash(a) is an", type(hash(a)).__name__)

try:
    len(a)
except TypeError as error:
    print("len(a):", type(error).__name__ + ":", error)
try:
    a[0]
except TypeError as error:
    print("a[0]:", type(error).__name__ + ":", error)
try:
    for value in a:
        pass
except TypeError as error:
    print("for value in a:", type(error).__name__ + ":", error)
try:
    a(3)
except TypeError as error:
    print("a(3):", type(error).__name__ + ":", error)
```
<!-- out:060-11 -->
```text
default repr: <__main__.Counts object at <a memory address>>
a == b: False | a == a: True | a is b: False
hash(a) is an int
len(a): TypeError: object of type 'Counts' has no len()
a[0]: TypeError: 'Counts' object is not subscriptable
for value in a: TypeError: 'Counts' object is not iterable
a(3): TypeError: 'Counts' object is not callable
```

1. `Counts` defines `__init__` only. `a` and `b` are two instances holding equal tuples.
2. The default `repr` is text of the form `<__main__.Counts object at 0x...>`. The snippet prints the part before the address, because the address changes from run to run. It says nothing about the values stored.
3. `a == b` is `False` although both hold `(2, 5)`. `a == a` is `True`. The default equality asks "the same object?".
4. `hash(a)` works and is an `int`: this class inherits identity equality and hashing from `object`. That is the default for an ordinary user-defined class with neither method overridden. It is not a rule for every object: lists, dictionaries and sets are unhashable, and even a tuple is unhashable if an item is unhashable.
5. `len(a)`, `a[0]`, `for value in a` and `a(3)` each raise `TypeError`, and each message names the missing ability: `has no len()`, `is not subscriptable`, `is not iterable`, `is not callable`.

#### Step 2: add `__repr__`

The rule, from the [Python 3.13 data model](https://docs.python.org/3.13/reference/datamodel.html#object.__repr__): `object.__repr__(self)` is "Called by the `repr()` built-in function to compute the “official” string representation of an object. If at all possible, this should look like a valid Python expression that could be used to recreate an object with the same value". And: "The return value must be a string object. If a class defines `__repr__()` but not `__str__()`, then `__repr__()` is also used when an “informal” string representation of instances of that class is required."

**Say it aloud.** Read `__repr__` as "dunder repper" or "repr". Read `return f"Counts({list(self._values)!r})"` as "return the text Counts, open parenthesis, the repr of the list of the stored values, close parenthesis". The `!r` inside the braces means "insert the `repr` of this value".

**How to think about it.** Ask who reads this text: you, in a debugger, a log or an error message, usually when something is wrong. So it should name the type and show the state, without ambiguity. A good target is text that, typed back into Python, would build an equal object.

**By hand, every step.** Evaluate `repr(Counts([2, 5]))` by hand.

1. `repr(a)` calls `type(a).__repr__(a)`, which is `Counts.__repr__(a)`. (The rule above.)
2. Inside, `self._values` is the tuple `(2, 5)`. (Stored by `__init__`.)
3. `list(self._values)` is the list `[2, 5]`. (Conversion.)
4. `{...!r}` inserts `repr([2, 5])`, the text `[2, 5]`. (Format conversion `!r`.)
5. The f-string joins the pieces: `Counts(` + `[2, 5]` + `)` gives `Counts([2, 5])`. (String formatting.)

Check by a different route: the text `Counts([2, 5])` is the expression that built the object.

**In Python, line by line.**

<!-- run:060-12 -->
```python
class Counts:
    def __init__(self, values):
        self._values = tuple(values)

    def __repr__(self):
        return f"Counts({list(self._values)!r})"


a = Counts([2, 5])
print("repr(a):       ", repr(a))
print("print(a):      ", a)
print("str(a):        ", str(a))
print("in an f-string:", f"{a} and {a!r}")
print("inside a list: ", [a, Counts([])])
print("called directly:", a.__repr__(), "|", Counts.__repr__(a))


class BadRepr:
    def __repr__(self):
        return 5


try:
    repr(BadRepr())
except TypeError as error:
    print("a repr that is not text:", type(error).__name__ + ":", error)
```
<!-- out:060-12 -->
```text
repr(a):        Counts([2, 5])
print(a):       Counts([2, 5])
str(a):         Counts([2, 5])
in an f-string: Counts([2, 5]) and Counts([2, 5])
inside a list:  [Counts([2, 5]), Counts([])]
called directly: Counts([2, 5]) | Counts([2, 5])
a repr that is not text: TypeError: __repr__ returned non-string (type int)
```

1. `repr(a)` now gives `Counts([2, 5])`.
2. `print(a)` and `str(a)` give the same text: with no `__str__` defined, they use `__repr__`, as the rule says.
3. In an f-string, `{a}` and `{a!r}` both show it.
4. A list that contains instances shows each one through its `__repr__`: `[Counts([2, 5]), Counts([])]`. Containers always use `repr` for their items.
5. `a.__repr__()` and `Counts.__repr__(a)` are the same call spelled in the two ways from the bound-method section.
6. `BadRepr.__repr__` returns the integer 5. `repr` refuses: `__repr__ returned non-string (type int)`.

#### Step 3: add `__eq__`

The rules, from the [Python 3.13 data model](https://docs.python.org/3.13/reference/datamodel.html#object.__eq__): "A rich comparison method may return the singleton `NotImplemented` if it does not implement the operation for a given pair of arguments." And: "For `__ne__()`, by default it delegates to `__eq__()` and inverts the result unless it is `NotImplemented`." And for hashing ([`__hash__`](https://docs.python.org/3.13/reference/datamodel.html#object.__hash__)): "A class that overrides `__eq__()` and does not define `__hash__()` will have its `__hash__()` implicitly set to `None`."

`NotImplemented` is a built-in constant: "A special value which should be returned by the binary special methods ... to indicate that the operation is not implemented with respect to the other type" ([Python 3.13 built-in constants](https://docs.python.org/3.13/library/constants.html#NotImplemented)). The documentation of the exception [`NotImplementedError`](https://docs.python.org/3.13/library/exceptions.html#NotImplementedError) warns that "`NotImplementedError` and `NotImplemented` are not interchangeable": the first is an exception to raise, the second is a value to return.

**Say it aloud.** Read `a == b` as "a equals b: ask a's class whether these two are equal". Read `a is b` as "a is b: the same object". Read `return NotImplemented` as "this method has no answer for that kind of other object; let Python try the other side". Do not say "returns not implemented error": nothing is raised.

**How to think about it.** Defining `__eq__` is choosing what "equal" means for your type. Ask four questions.

1. *Which part of the state decides equality?* Here, the ordered tuple of counts. Not the name of the variable, not the memory address.
2. *What should happen with a different type?* Return `NotImplemented`. Python then asks the other object, and if neither side has an answer, `==` gives `False` (and `!=` gives `True`).
3. *Is the relation sensible?* `a == a` should be true; if `a == b` then `b == a`; if `a == b` and `b == c` then `a == c`. Equality of tuples has all three.
4. *What did I give up?* Hashing. Once `__eq__` is defined and `__hash__` is not, instances cannot be dictionary keys or set members. The next section explains why that is the safe default.

**By hand, every step.** Evaluate `a == (2, 5)` where `a = Counts([2, 5])`.

1. Python calls `Counts.__eq__(a, (2, 5))`. (Left operand's method first.)
2. `type(other) is not Counts` is true, because `other` is a tuple. The method returns `NotImplemented`. (The first branch.)
3. Python then asks the right operand: `tuple.__eq__((2, 5), a)`. A tuple does not know how to compare itself with a `Counts`, and returns `NotImplemented` too. (The reflected attempt.)
4. Neither side answered. For `==`, Python falls back to identity: `a is (2, 5)` is false. The result is `False`. (The default for `==`.)

Check by a different route: the run shows the direct call `a.__eq__((2, 5)) is NotImplemented` as `True`, and the operator `a == (2, 5)` as `False`. The operator did more than call the method.

**In Python, line by line.**

<!-- run:060-13 -->
```python
class Counts:
    def __init__(self, values):
        self._values = tuple(values)

    def __repr__(self):
        return f"Counts({list(self._values)!r})"

    def __eq__(self, other):
        if type(other) is not Counts:
            return NotImplemented
        return self._values == other._values


a = Counts([2, 5])
b = Counts([2, 5])
c = Counts([5, 2])
print("a == b:", a == b, "| a != b:", a != b, "| a is b:", a is b)
print("a == c:", a == c, "| a != c:", a != c)
print("a.__eq__(b):", a.__eq__(b), "| a.__eq__((2, 5)) is NotImplemented:", a.__eq__((2, 5)) is NotImplemented)
print("a == (2, 5):", a == (2, 5), "| a != (2, 5):", a != (2, 5))
print("search in a list uses ==:", b in [a], "| position of c:", [a, c].index(Counts([5, 2])))

print("Counts.__hash__ is", Counts.__hash__)
try:
    hash(a)
except TypeError as error:
    print("hash(a):", type(error).__name__ + ":", error)
try:
    {a: "label"}
except TypeError as error:
    print("as a dictionary key:", type(error).__name__ + ":", error)
```
<!-- out:060-13 -->
```text
a == b: True | a != b: False | a is b: False
a == c: False | a != c: True
a.__eq__(b): True | a.__eq__((2, 5)) is NotImplemented: True
a == (2, 5): False | a != (2, 5): True
search in a list uses ==: True | position of c: 1
Counts.__hash__ is None
hash(a): TypeError: unhashable type: 'Counts'
as a dictionary key: TypeError: unhashable type: 'Counts'
```

1. `a` and `b` hold `(2, 5)`; `c` holds `(5, 2)`.
2. `a == b` is now `True` while `a is b` stays `False`: equal values, two objects. `a != b` is `False`, with no `__ne__` written: the default inverts `__eq__`.
3. `a == c` is `False`: the order of the counts matters for a tuple.
4. The direct call `a.__eq__(b)` returns `True`. The direct call with a tuple returns the `NotImplemented` object; the test is written with `is`.
5. `a == (2, 5)` is `False` and `a != (2, 5)` is `True`, by the four steps traced above.
6. `b in [a]` is `True` and `[a, c].index(Counts([5, 2]))` is 1: `in` and `index` on a list compare with `==`, so they now find equal objects, not only the identical one.
7. `Counts.__hash__` is `None`. `hash(a)` raises `unhashable type: 'Counts'`, and so does using `a` as a dictionary key. Step 1's `hash(a)` worked; defining `__eq__` removed it.

#### Step 4: add `__len__`

The rule, from the [Python 3.13 data model](https://docs.python.org/3.13/reference/datamodel.html#object.__len__): `object.__len__(self)` is "Called to implement the built-in function `len()`. Should return the length of the object, an integer `>=` 0. Also, an object that doesn’t define a `__bool__()` method and whose `__len__()` method returns zero is considered to be false in a Boolean context."

**Say it aloud.** Read `len(counts)` as "len of counts: ask the class for the length". Read `if not counts:` as "if counts is false", and remember what false now means: "if its length is zero".

**How to think about it.** `__len__` unlocks two things, and the second is easy to miss. `len(x)` works. And `if x:` changes meaning: before, every instance counted as true; now an instance of length zero counts as false. Ask of every `if x:` in code that handles your object: *is this testing "was anything given" or "is it empty"?* Those are different questions, and an empty object is still an object.

**In Python, line by line.**

<!-- run:060-14 -->
```python
class Counts:
    def __init__(self, values):
        self._values = tuple(values)

    def __repr__(self):
        return f"Counts({list(self._values)!r})"

    def __len__(self):
        return len(self._values)


full = Counts([2, 5])
empty = Counts([])
print("len:", len(full), len(empty))
print("bool:", bool(full), bool(empty))


def describe(counts=None):
    if not counts:
        return "no counts given"
    return f"{len(counts)} counts"


def describe_repaired(counts=None):
    if counts is None:
        return "no counts given"
    return f"{len(counts)} counts"


print("truth test:  ", describe(full), "|", describe(None), "|", describe(empty))
print("is None test:", describe_repaired(full), "|", describe_repaired(None), "|", describe_repaired(empty))


class BadLen:
    def __len__(self):
        return -1


try:
    len(BadLen())
except ValueError as error:
    print("a negative length:", type(error).__name__ + ":", error)
```
<!-- out:060-14 -->
```text
len: 2 0
bool: True False
truth test:   2 counts | no counts given | no counts given
is None test: 2 counts | no counts given | 0 counts
a negative length: ValueError: __len__() should return >= 0
```

1. `len(full)` is 2 and `len(empty)` is 0.
2. `bool(full)` is `True` and `bool(empty)` is `False`. The class has no `__bool__`, so truth comes from the length.
3. `describe` uses `if not counts:` to mean "no argument was given". For `full` it answers `2 counts`. For `None` it answers `no counts given`. For `empty`, a real object with zero counts, it also answers `no counts given`: wrong.
4. `describe_repaired` tests `if counts is None:`. The empty object is now described as `0 counts`.
5. `BadLen.__len__` returns `-1`. `len` refuses: `__len__() should return >= 0`.

#### Step 5: add `__getitem__`

The rule, from the [Python 3.13 data model](https://docs.python.org/3.13/reference/datamodel.html#object.__getitem__): `object.__getitem__(self, key)` is "Called to implement evaluation of `self[key]`. For sequence types, the accepted keys should be integers. Optionally, they may support slice objects as well." And its note: "`for` loops expect that an `IndexError` will be raised for illegal indexes to allow proper detection of the end of the sequence."

**Say it aloud.** Read `counts[0]` as "counts sub zero" or "counts at zero": call `__getitem__` with the key 0. Read `counts[0:2]` as "counts from zero up to two": call `__getitem__` with one key, a slice object.

**How to think about it.** Square brackets are a method call with one argument, the key. For `x[0]` the key is the integer 0. For `x[0:2]` the key is the object `slice(0, 2, None)`. Here the method hands the key to the stored tuple, so integers, negative indices and slices all work as they do for tuples. There is a bonus. The [documentation of `iter`](https://docs.python.org/3.13/library/functions.html#iter) says its argument must support the iterable protocol (the `__iter__()` method), "or it must support the sequence protocol (the `__getitem__()` method with integer arguments starting at 0)". So a class with `__getitem__` can already be used in a `for` statement: Python asks for index 0, 1, 2, … until `IndexError`.

**By hand, every step.** Trace `for value in counts:` for `counts = Counts([2, 5, 9])`.

1. The `for` statement calls `iter(counts)`. `Counts` has no `__iter__`, and it has `__getitem__`, so Python builds an iterator that will ask for indices in order. (Sequence protocol.)
2. Request 1: `counts.__getitem__(0)` returns 2. The body runs with `value = 2`.
3. Request 2: `counts.__getitem__(1)` returns 5. The body runs with `value = 5`.
4. Request 3: `counts.__getitem__(2)` returns 9. The body runs with `value = 9`.
5. Request 4: `counts.__getitem__(3)` raises `IndexError` (the tuple has no index 3). The iterator turns that into the end of the loop.

Check by a different route: lesson 059's count. Three items need four requests. The run shows four `__getitem__` lines under "a for statement".

**In Python, line by line.** The method prints its key each time it is called.

<!-- run:060-15 -->
```python
class Counts:
    def __init__(self, values):
        self._values = tuple(values)

    def __repr__(self):
        return f"Counts({list(self._values)!r})"

    def __len__(self):
        return len(self._values)

    def __getitem__(self, index):
        print(f"    __getitem__({index!r})")
        return self._values[index]


counts = Counts([2, 5, 9])
print("counts[0] ->", counts[0])
print("counts[-1] ->", counts[-1])
print("counts[0:2] ->", counts[0:2])

print("a for statement:")
for value in counts:
    print("  body sees", value)

print("5 in counts ->", 5 in counts)

try:
    counts[10]
except IndexError as error:
    print("counts[10]:", type(error).__name__ + ":", error)
print("is it its own iterator?", iter(counts) is counts, "| type of iter(counts):", type(iter(counts)).__name__)
```
<!-- out:060-15 -->
```text
    __getitem__(0)
counts[0] -> 2
    __getitem__(-1)
counts[-1] -> 9
    __getitem__(slice(0, 2, None))
counts[0:2] -> (2, 5)
a for statement:
    __getitem__(0)
  body sees 2
    __getitem__(1)
  body sees 5
    __getitem__(2)
  body sees 9
    __getitem__(3)
    __getitem__(0)
    __getitem__(1)
5 in counts -> True
    __getitem__(10)
counts[10]: IndexError: tuple index out of range
is it its own iterator? False | type of iter(counts): iterator
```

1. `counts[0]` calls `__getitem__(0)` and gives 2. `counts[-1]` calls `__getitem__(-1)` and gives 9.
2. `counts[0:2]` calls `__getitem__(slice(0, 2, None))`: one call, and the key is a slice object. The tuple returns `(2, 5)`.
3. The `for` statement produces four calls, with keys 0, 1, 2 and 3. Three give items. The fourth raises `IndexError` inside the method, and the loop ends without an error reaching the program.
4. `5 in counts` calls `__getitem__(0)` and `__getitem__(1)` and stops: membership testing walks the same way and stops at the first match.
5. `counts[10]` raises `IndexError: tuple index out of range`. The message says "tuple" because the stored tuple raised it. A class that wants its own message would catch and re-raise.
6. `iter(counts) is counts` is `False`: the object is an iterable, not an iterator. Each `for` statement over it starts again from index 0, so it can be read many times. The iterator's type name is `iterator`.

#### Step 6: add `__call__`

The rule, from the [Python 3.13 data model](https://docs.python.org/3.13/reference/datamodel.html#object.__call__): `object.__call__(self[, args...])` is "Called when the instance is “called” as a function; if this method is defined, `x(arg1, arg2, ...)` roughly translates to `type(x).__call__(x, arg1, ...)`."

**Say it aloud.** Read `double(5)` as "double of five", and say what it is: "call the instance double; Python runs Scale dot dunder call with double as self and five as x". An instance that can be called is a **callable object**.

**How to think about it.** An instance with `__call__` makes an operation's state explicit in attributes: `Scale(2)` and `Scale(3)` each remember their factor. Functions can also retain state, such as attributes or names from an enclosing function; being a function does not guarantee an absence of state. Ask: *does this operation need settings or learned values that outlive one call?* A callable instance gives those values a named home. A neural-network layer uses this pattern: an operation (`y = layer(x)`) that carries its weights.

**By hand, every step.** Evaluate `triple(5)` where `triple = Scale(3)`.

1. `triple(5)`: `triple` is an instance, not a function. Python looks for `__call__` on its class, `Scale`. (The rule above.)
2. It calls `Scale.__call__(triple, 5)`: `self` is `triple`, `x` is 5.
3. `self.factor` is 3. (Stored by `__init__`.)
4. `return self.factor * x` gives `3 × 5 = 15`.

Check by a different route: write step 2 out as code, `type(triple).__call__(triple, 5)`, and compare with `triple(5)`.

**In Python, line by line.**

<!-- run:060-16 -->
```python
class Scale:
    def __init__(self, factor):
        self.factor = factor

    def __repr__(self):
        return f"Scale({self.factor!r})"

    def __call__(self, x):
        return self.factor * x


double = Scale(2)
triple = Scale(3)
print("double(5):", double(5), "| triple(5):", triple(5))
print("the same call spelled out:", type(double).__call__(double, 5), "|", double.__call__(5))
print("callable(double):", callable(double), "| callable(5):", callable(5))


def apply_to_each(values, transform):
    out = []
    for value in values:
        out.append(transform(value))
    return out


print("passed as a callback:", apply_to_each([1, 2, 3], triple))

double.factor = 10
print("state changed, same object:", double, "-> double(5) =", double(5))


class NoCall:
    def __init__(self, factor):
        self.factor = factor


try:
    NoCall(2)(5)
except TypeError as error:
    print("without __call__:", type(error).__name__ + ":", error)
```
<!-- out:060-16 -->
```text
double(5): 10 | triple(5): 15
the same call spelled out: 10 | 10
callable(double): True | callable(5): False
passed as a callback: [3, 6, 9]
state changed, same object: Scale(10) -> double(5) = 50
without __call__: TypeError: 'NoCall' object is not callable
```

1. `double = Scale(2)` and `triple = Scale(3)` are two instances with different state.
2. `double(5)` is 10 and `triple(5)` is 15: the same method, two receivers.
3. `type(double).__call__(double, 5)` and `double.__call__(5)` both give 10: the call spelled out.
4. `callable(double)` is `True`. `callable(5)` is `False`.
5. `apply_to_each([1, 2, 3], triple)` passes the instance where lesson 059 passed a function. It works, because the only thing `apply_to_each` does with its callback is call it.
6. `double.factor = 10` changes the state. The same object now gives `double(5) = 50`, and its `repr` shows `Scale(10)`.
7. `NoCall` has `__init__` only. `NoCall(2)(5)` constructs an instance and then tries to call it: `'NoCall' object is not callable`.

**Common mistake.** Writing `return False` in `__eq__` for a foreign type. It looks harmless, since the result of `a == (2, 5)` is `False` either way. The difference shows when the other type knows how to compare itself with yours: returning `False` answers on its behalf and its method is never asked, while `NotImplemented` hands the question over. A second mistake belongs to step 4: using `if x:` to mean "x was provided" for an object that has a length. And a third: defining a special method on one instance (`obj.__len__ = ...`) and expecting `len(obj)` to use it. The lookup rule quoted at the top of this part says it will not.

**Why a researcher cares.** Array and tensor types use several of these special methods; ordinary arrays and tensors are not callable. `x[0, :, 1]` is `__getitem__` with a tuple key. For an array with at least one axis, `len(x)` is `__len__` and gives the size of the first axis only. `repr` is what a notebook shows. `==` is `__eq__`, and for arrays it returns an array of entry-by-entry results, not one Boolean: run here with NumPy 2.5, `if np.array([1, 2]) == np.array([1, 3]):` raises `ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()`. And `model(x)` is `__call__`: in [code/transformer.py](../../../code/transformer.py), line 123, `self.w_2(self.dropout(F.relu(self.w_1(x))))` calls three module instances (`nn.Linear` and `nn.Dropout`, imported from `torch.nn`) plus the function `F.relu`. The enclosing class `PositionwiseFeedForward` defines no `__call__`; it inherits that method from `nn.Module`. The next part builds a small version of that base class.

## Equality, hashing, and approximate agreement serve different purposes

A **hash** is an integer used by dictionaries and sets to organize candidate keys; it is not a unique object identifier or a proof that two objects are equal. Equal hashable objects must have equal hashes, but unequal objects can also share a hash. Keys whose value equality changes while they are stored create difficult consistency problems.

CountVector supports replacement and defines value equality. We do not make it a dictionary key. Python makes a class that defines __eq__ without defining __hash__ unhashable; hence hash(left) raises TypeError. This behavior is part of the [hash/equality data-model contract](https://docs.python.org/3.14/reference/datamodel.html#object.__hash__). Adding a convenient hash function without considering mutability would not repair the design.

Likewise, do not quietly redefine equality to mean “numerically close.” For an absolute tolerance of one, 0 is close to 0.75 and 0.75 is close to 1.5, while 0 is not close to 1.5. That relation is not transitive. Exact equality of our integer tuples is transitive: if a and b have the same entries, and b and c have the same entries, a and c do too. Numerical acceptance tests should state their tolerance and purpose separately from a container's ordinary equality semantics.

These choices prepare for numerical-array APIs. An array may define `==` to return an array of entrywise comparisons, rather than one Boolean. A dot may return metadata or a method. An in-place operation may share storage with another object. Familiar syntax alone cannot establish any of those contracts; the type's documented operations determine them.

### Step by step: hashing, closeness, and a module built from the pieces

This part shows the one rule a hash must obey and what breaks when a mutable object is given a hash, shows that "close to" is not an equality, and then uses everything in the lesson to build a small `Module` class with parameters and a `__call__`, so that the classes in `code/transformer.py` can be read line by line.

#### Idea 1: equal objects must have equal hashes, for as long as they are stored

The rules: "Hash values are integers. They are used to quickly compare dictionary keys during a dictionary lookup. Numeric values that compare equal have the same hash value (even if they are of different types, as is the case for 1 and 1.0)." ([`hash`, Python 3.13](https://docs.python.org/3.13/library/functions.html#hash)) From the [data model](https://docs.python.org/3.13/reference/datamodel.html#object.__hash__): "The only required property is that objects which compare equal have the same hash value", and "If a class defines mutable objects and implements an `__eq__()` method, it should not implement `__hash__()`, since the implementation of hashable collections requires that a key’s hash value is immutable (if the object’s hash value changes, it will be in the wrong hash bucket)." A "bucket" is one of the slots in which a dictionary files its keys.

**Say it aloud.** Read `hash(x)` as "hash of x": an integer computed from x that a dictionary uses to decide where to file x. Say the rule as "equal implies equal hash". Do not say it backwards: equal hashes do not imply equal objects.

**How to think about it.** A dictionary finds a key in two steps: it computes the key's hash to choose a bucket, then compares with `==` inside that bucket. So two things must hold for a key that is stored: an equal key must compute the same hash (or the search looks in the wrong bucket), and the stored key's hash must not change while it is stored (or the key sits in a bucket that no longer matches it). Ask of any class: *can the part of the state that decides equality change?* If yes, do not make it hashable. That is the decision the original `CountVector` makes, and Python makes it for you when you define `__eq__` alone.

The same section of the original text warns against redefining `==` as "numerically close". For finite inputs and finite nonnegative tolerances, `math.isclose(a, b, rel_tol=..., abs_tol=...)` tests `abs(a-b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)` ([Python 3.13 documentation of `math.isclose`](https://docs.python.org/3.13/library/math.html#math.isclose)). NaN is close to nothing, including itself. An infinity is close only to an infinity with the same sign. For finite inputs, `rel_tol=0.0` and `abs_tol=1.0` mean "differ by at most 1". Do not apply the displayed formula directly to infinities: with `a = b = float("inf")` it gives `False`, while `math.isclose(a, b)` gives `True`; with `a = float("inf")` and `b = 1.0`, those answers reverse.

**By hand, every step.** Check whether "differ by at most 1" is **transitive**: whenever `a` is related to `b` and `b` to `c`, `a` must be related to `c`. Take `a = 0`, `b = 0.75`, `c = 1.5`.

1. `|a − b| = |0 − 0.75| = 0.75`, and `0.75 ≤ 1`. So `a` is close to `b`. (Definition.)
2. `|b − c| = |0.75 − 1.5| = 0.75`, and `0.75 ≤ 1`. So `b` is close to `c`.
3. `|a − c| = |0 − 1.5| = 1.5`, and `1.5 ≤ 1` is false. So `a` is not close to `c`.
4. Steps 1 and 2 hold and step 3 fails. The relation is not transitive. One counterexample is enough.

Check by a different route: exact equality of tuples is transitive, because "the same entries in the same order" passes from `a` to `b` to `c`. So closeness cannot serve as the `==` of a container without breaking what `==` is relied on for (searching, deduplicating, hashing).

**In Python, line by line.**

<!-- run:060-17 -->
```python
import math

print("1 == 1.0 == True:", 1 == 1.0 == True, "| equal hashes:", hash(1) == hash(1.0) == hash(True))
print("a set of 1, 1.0 and True has", len({1, 1.0, True}), "member")


def close(x, y):
    return math.isclose(x, y, rel_tol=0.0, abs_tol=1.0)


print("close(0, 0.75):", close(0.0, 0.75), "| close(0.75, 1.5):", close(0.75, 1.5), "| close(0, 1.5):", close(0.0, 1.5))


class HashedCounts:
    def __init__(self, values):
        self._values = tuple(values)

    def replace(self, values):
        self._values = tuple(values)

    def __repr__(self):
        return f"HashedCounts({list(self._values)!r})"

    def __eq__(self, other):
        if type(other) is not HashedCounts:
            return NotImplemented
        return self._values == other._values

    def __hash__(self):
        return hash(self._values)


key = HashedCounts([2, 5])
table = {key: "run A"}
print("before the change: key in table ->", key in table)
key.replace([7])
print("after key.replace([7]): key in table ->", key in table)
print("yet the table still holds it:", list(table))
print("and an equal new object is not found either:", HashedCounts([7]) in table, HashedCounts([2, 5]) in table)
```
<!-- out:060-17 -->
```text
1 == 1.0 == True: True | equal hashes: True
a set of 1, 1.0 and True has 1 member
close(0, 0.75): True | close(0.75, 1.5): True | close(0, 1.5): False
before the change: key in table -> True
after key.replace([7]): key in table -> False
yet the table still holds it: [HashedCounts([7])]
and an equal new object is not found either: False False
```

1. `1 == 1.0 == True` is `True`, and the three hashes are equal: the rule "equal implies equal hash" holds across types. A set of the three has 1 member.
2. `close` wraps `math.isclose` with an absolute tolerance of 1. The three results are `True`, `True`, `False`, as computed by hand.
3. `HashedCounts` is a mutable class (`replace`) that defines `__eq__` and also a `__hash__` computed from its values. The data model advises against exactly this.
4. `key` is stored in the dictionary `table` while it holds `(2, 5)`. `key in table` is `True`.
5. `key.replace([7])` changes the values, and with them the hash. `key in table` is now `False`: the dictionary looks in the bucket for the new hash, and the entry sits in the bucket of the old one.
6. `list(table)` shows the key is still inside the dictionary: `[HashedCounts([7])]`.
7. A new equal object, `HashedCounts([7])`, is not found, and neither is `HashedCounts([2, 5])`. Neither of these tested keys finds the entry; this does not prove that every possible lookup fails. No error was raised at any point.

**Common mistake.** Adding `__hash__` to a mutable class "so it can go in a set", as in step 3. How to notice: an object that you can see inside a set or dictionary reports `False` for `in`. The repair is one of two decisions: make the object immutable (no `replace`; build a new object for a new value), or keep it mutable and unhashable, and use an immutable summary as the key, such as `tuple(obj.values())`.

#### Idea 2: a tiny `Module`, built from this lesson's pieces

PyTorch describes `torch.nn.Module` as the "Base class for all neural network modules. Your models should also subclass this class. Modules can also contain other Modules, allowing them to be nested in a tree structure. You can assign the submodules as regular attributes" ([torch.nn.Module, PyTorch 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)). Every class in `code/transformer.py` except the configuration is written as `class Name(nn.Module):`. This idea builds a small class with the same three duties: hold parameters, hold other modules, and be callable.

One piece of syntax is new, and the original text does not assume it, so here is all of it that is needed. `class Affine(Module):` defines a class **derived from** `Module`. `Module` is its **base class**. The rule, from the [Python 3.13 tutorial, "Inheritance"](https://docs.python.org/3.13/tutorial/classes.html#inheritance): "if a requested attribute is not found in the class, the search proceeds to look in the base class." So the lookup order of this lesson gains one stop: the instance, then its class, then the base class. A method defined once on `Module` is found for every instance of every derived class. Inside a derived class's `__init__`, the line `super().__init__()` calls the base class's `__init__` on the same instance; the data model says a derived `__init__` "must explicitly call it to ensure proper initialization of the base class part of the instance".

**Say it aloud.** Read `class Affine(Module):` as "class Affine, derived from Module" or "Affine is a kind of Module". Read `super().__init__()` as "run the base class's init on this instance first". Read `model(x)` as "call the model on x", and say what happens: "Module's dunder call runs, then looks up and calls forward on this instance". Do not say "model(x) calls forward directly": the base class's `__call__` stands in between, and that is where a library can add work before and after.

**How to think about it.**

1. *What is the state of a module?* Its parameters (numbers that training changes) and its sub-modules (other modules stored as attributes).
2. *What are its operations?* `forward(x)`: compute the output. `parameters()`: hand out every parameter it holds, including those of its sub-modules. And being called.
3. *What does the base class provide, once, for every module?* `__call__` and `parameters`. *What does each derived class provide?* `__init__` (which parameters and sub-modules exist) and `forward` (what to compute).
4. *How does `parameters()` find everything?* By walking the instance's own state, `vars(self)`: each value that is a `Parameter` is yielded, and each value that is a `Module` is asked for its parameters in turn. That is a generator with `yield from`, as in lesson 059.
5. *Who owns the parameters?* The module. An optimizer receives references to the same `Parameter` objects, so an update made by the optimizer is seen by the module. This is the sharing of the ownership section, used on purpose.

The smallest layer is `y = w·x + b` with one weight `w` and one bias `b`, on plain numbers. Real layers do the same with arrays.

**By hand, every step.** Evaluate `model(2.0)` for a model whose parts are `first = Affine(2.0, -1.0)`, `act = ReLU()` and `second = Affine(-3.0, 0.5)`, and whose `forward` is `self.second(self.act(self.first(x)))`. `ReLU` returns its input when the input is positive and 0 otherwise.

1. `model(2.0)`: `model` is an instance. Implicit special-method lookup skips its instance attributes and searches its type: `__call__` is not on `TwoStep`, so Python finds it on the base class `Module`. It runs `Module.__call__(model, 2.0)`.
2. `Module.__call__` runs `self.forward(x)`. This explicit attribute lookup uses the ordinary rule for these methods: instance, then `TwoStep`, then its base class. The instance has no `forward` attribute of its own, so Python finds and binds `TwoStep.forward` to it. Assigning `model.forward = lambda x: 42.0` would instead make `model(2.0)` return `42.0`: the instance attribute takes priority.
3. Innermost call first: `self.first(2.0)`. The same route leads to `Affine.forward`: `2.0 × 2.0 + (−1.0) = 4.0 − 1.0 = 3.0`. (Weight times input, plus bias.)
4. `self.act(3.0)`: `ReLU.forward` returns 3.0, because `3.0 > 0`.
5. `self.second(3.0)`: `Affine.forward`: `−3.0 × 3.0 + 0.5 = −9.0 + 0.5 = −8.5`.
6. `model(2.0)` returns `−8.5`.

Now `list(model.parameters())`:

1. `vars(model)` holds three values, in the order they were assigned: `first`, `act`, `second`. (Dictionaries keep insertion order, lesson 033.)
2. `first` is a `Module`: ask it. Its `vars` holds `weight` then `bias`, both `Parameter`: yield `Parameter(2.0)`, then `Parameter(-1.0)`.
3. `act` is a `Module` with empty state: it yields nothing.
4. `second` is a `Module`: yield `Parameter(-3.0)`, then `Parameter(0.5)`.
5. Four parameters, in that order.

Check by a different route: `model(0.0)`. `first` gives `2.0 × 0.0 − 1.0 = −1.0`. `act` gives 0.0, because `−1.0` is not positive. `second` gives `−3.0 × 0.0 + 0.5 = 0.5`. The run must print 0.5.

**In Python, line by line.** First the base class and one layer.

`isinstance(obj, Class)` tests membership in a class or any of its subclasses. Thus an `Affine` instance is also a `Module`, although `type(layer) is Module` is false. By contrast, `type(obj) is Class` permits only that exact class. In these first two snippets `Module` has no initializer of its own and needs no setup. The derived initializers therefore omit `super().__init__()`. Snippet 060-20 adds registry setup in `Module.__init__`; from that point, the derived initializers must call it first.

<!-- run:060-18 -->
```python
class Parameter:
    def __init__(self, value):
        self.value = float(value)
        self.grad = 0.0

    def __repr__(self):
        return f"Parameter({self.value})"


class Module:
    def forward(self, x):
        raise NotImplementedError("a Module subclass must define forward")

    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        for value in vars(self).values():
            if isinstance(value, Parameter):
                yield value
            elif isinstance(value, Module):
                yield from value.parameters()


class Affine(Module):
    def __init__(self, weight, bias):
        self.weight = Parameter(weight)
        self.bias = Parameter(bias)

    def forward(self, x):
        return self.weight.value * x + self.bias.value


layer = Affine(2.0, 1.0)
print("layer(3.0):", layer(3.0), "| layer.forward(3.0):", layer.forward(3.0))
print("names defined in Affine:", [name for name in vars(Affine) if not name.startswith("__") or name == "__init__"])
print("__call__ comes from Module:", type(layer).__call__ is Module.__call__)
print("isinstance(layer, Affine):", isinstance(layer, Affine), "| isinstance(layer, Module):", isinstance(layer, Module))
print("state of layer:", vars(layer))
print("parameters:", list(layer.parameters()))

try:
    Module()(1.0)
except NotImplementedError as error:
    print("the base class alone:", type(error).__name__ + ":", error)
```
<!-- out:060-18 -->
```text
layer(3.0): 7.0 | layer.forward(3.0): 7.0
names defined in Affine: ['__init__', 'forward']
__call__ comes from Module: True
isinstance(layer, Affine): True | isinstance(layer, Module): True
state of layer: {'weight': Parameter(2.0), 'bias': Parameter(1.0)}
parameters: [Parameter(2.0), Parameter(1.0)]
the base class alone: NotImplementedError: a Module subclass must define forward
```

1. `Parameter` is a small class with two attributes, `value` and `grad`, and a `__repr__`. `grad` will hold the derivative of the loss with respect to this parameter.
2. `Module.forward` raises `NotImplementedError`: the base class has no computation of its own, and a derived class must supply one. (This is the exception, the correct tool for "this method must be overridden", not the constant `NotImplemented`.)
3. `Module.__call__` is one line: `return self.forward(x)`.
4. `Module.parameters` is a generator. It loops over `vars(self).values()`, yields each `Parameter` and uses `yield from` for each `Module`.
5. `class Affine(Module):` derives a layer. Its `__init__` stores two parameters as ordinary attributes. Its `forward` computes `weight × x + bias`.
6. `layer(3.0)` gives `2.0 × 3.0 + 1.0 = 7.0`, the same as `layer.forward(3.0)`.
7. The names defined in `Affine` are `__init__` and `forward` only. `type(layer).__call__ is Module.__call__` is `True`: the call ability comes from the base class.
8. `isinstance(layer, Affine)` and `isinstance(layer, Module)` are both `True`: an instance of a derived class is also an instance of the base class.
9. `vars(layer)` shows the state: two `Parameter` objects, by name. `list(layer.parameters())` hands out the same two objects.
10. `Module()(1.0)` constructs a bare base-class instance and calls it. `__call__` runs, calls `forward`, and the base `forward` raises `NotImplementedError` with its message.

Then composition, and a training loop that reaches the parameters only through `parameters()`.

<!-- run:060-19 -->
```python
class Parameter:
    def __init__(self, value):
        self.value = float(value)
        self.grad = 0.0

    def __repr__(self):
        return f"Parameter({self.value})"


class Module:
    def __call__(self, x):
        return self.forward(x)

    def parameters(self):
        for value in vars(self).values():
            if isinstance(value, Parameter):
                yield value
            elif isinstance(value, Module):
                yield from value.parameters()


class Affine(Module):
    def __init__(self, weight, bias):
        self.weight = Parameter(weight)
        self.bias = Parameter(bias)

    def forward(self, x):
        return self.weight.value * x + self.bias.value


class ReLU(Module):
    def forward(self, x):
        return x if x > 0 else 0.0


class TwoStep(Module):
    def __init__(self):
        self.first = Affine(2.0, -1.0)
        self.act = ReLU()
        self.second = Affine(-3.0, 0.5)

    def forward(self, x):
        return self.second(self.act(self.first(x)))


model = TwoStep()
print("first(2.0):", model.first(2.0), "| act(3.0):", model.act(3.0), "| second(3.0):", model.second(3.0))
print("model(2.0):", model(2.0), "| model(0.0):", model(0.0))
print("parameters:", list(model.parameters()))
print("number of parameters:", sum(1 for _ in model.parameters()))

line = Affine(0.0, 0.0)
data = [(1.0, 4.0), (2.0, 7.0), (3.0, 10.0)]
for step in range(301):
    for p in line.parameters():
        p.grad = 0.0
    loss = 0.0
    for x, target in data:
        error = line(x) - target
        loss += error * error / len(data)
        line.weight.grad += 2 * error * x / len(data)
        line.bias.grad += 2 * error / len(data)
    if step % 100 == 0:
        print(f"step {step:>3}: loss {loss:.6f}  weight {line.weight.value:.4f}  bias {line.bias.value:.4f}")
    for p in line.parameters():
        p.value -= 0.1 * p.grad
    if step == 0:
        print(f"first update: gradients {line.weight.grad:.1f}, {line.bias.grad:.1f}  "
              f"weight {line.weight.value:.4f}  bias {line.bias.value:.4f}")
```
<!-- out:060-19 -->
```text
first(2.0): 3.0 | act(3.0): 3.0 | second(3.0): -8.5
model(2.0): -8.5 | model(0.0): 0.5
parameters: [Parameter(2.0), Parameter(-1.0), Parameter(-3.0), Parameter(0.5)]
number of parameters: 4
step   0: loss 55.000000  weight 0.0000  bias 0.0000
first update: gradients -32.0, -14.0  weight 3.2000  bias 1.4000
step 100: loss 0.000079  weight 2.9897  bias 1.0235
step 200: loss 0.000001  weight 2.9991  bias 1.0021
step 300: loss 0.000000  weight 2.9999  bias 1.0002

```

1. `ReLU` is a module with no `__init__` and no parameters. `TwoStep.__init__` stores three sub-modules as attributes. `TwoStep.forward` calls them in order.
2. The first printed line shows each part alone: `first(2.0)` is 3.0, `act(3.0)` is 3.0, `second(3.0)` is −8.5.
3. `model(2.0)` is −8.5 and `model(0.0)` is 0.5, as traced by hand.
4. `list(model.parameters())` gives the four parameters in the order found by the walk, and the count is 4. As in lesson 059, `sum(1 for _ in model.parameters())` adds one per yielded item. `_` is an ordinary variable name used for an item we do not need. `parameters()` returns a generator, which has no `len`; counting consumes it, so later uses make a fresh call.
5. `line = Affine(0.0, 0.0)` is a model to train on three points of `y = 3x + 1`.
6. Each step begins by setting every `p.grad` to 0.0 for `p in line.parameters()`: a new call to `parameters()`, because a generator can be read once (lesson 059). Resetting discards the previous step's derivative. Without it, `+=` would add the new derivative to an old one evaluated at different weights.
7. The inner loop computes `error = line(x) - target` and adds `error * error / len(data)` to the loss, forming the mean squared error. At step 0 the squared errors are 16, 49 and 100: their sum is 165, and their mean is `165 / 3 = 55`. Write `eᵢ = w·xᵢ + b − targetᵢ` and `L = (1/n) Σᵢ eᵢ²`. The chain rule gives `∂eᵢ/∂w = xᵢ`, then `∂(eᵢ²)/∂w = 2eᵢxᵢ`, then `∂L/∂w = (1/n) Σᵢ 2eᵢxᵢ`. For the bias, `∂eᵢ/∂b = 1`, so `∂L/∂b = (1/n) Σᵢ 2eᵢ`. Read the last two formulas as "average each point's derivative contribution". Those are exactly the two `+=` lines (lesson 040).
8. The update is `p.value -= 0.1 * p.grad` for every parameter handed out by `parameters()`. The update code does not know the model's structure. It needs only the parameters.
9. The printed rows show the loss falling from 55.0 to 0.000000 and the parameters approaching weight 3 and bias 1. The model object's state was changed by code outside it, through shared `Parameter` objects.

**By hand, every step.** Trace the first update with exact arithmetic. Both parameters start at zero, so the predictions are zero.

1. Subtract each target from its prediction: `0 − 4 = −4`, `0 − 7 = −7`, `0 − 10 = −10`. These are the errors.
2. Multiply each error by its input: `(−4) × 1 = −4`, `(−7) × 2 = −14`, `(−10) × 3 = −30`.
3. For the weight gradient, add these products: `−4 − 14 = −18`, then `−18 − 30 = −48`. Multiply by 2 to get `−96`. Divide by the three examples to get `∂L/∂w = −32`.
4. For the bias gradient, add the errors: `−4 − 7 = −11`, then `−11 − 10 = −21`. Multiply by 2 to get `−42`. Divide by 3 to get `∂L/∂b = −14`.
5. Multiply the weight gradient by the rate: `0.1 × (−32) = −3.2`. Subtract that change from the old weight: `0 − (−3.2) = 3.2`.
6. Multiply the bias gradient by the rate: `0.1 × (−14) = −1.4`. Subtract it from the old bias: `0 − (−1.4) = 1.4`. Subtracting a negative gradient increases each parameter.

The exact new values are `16/5` and `7/5`. The snippet's new `first update` line checks this calculation through the actual training loop and displays four decimal places. Floating-point storage can round: the bias is stored as `1.4000000000000001`, displayed as `1.4000`. The `step 0` row is printed before this update; the `first update` row is printed after it.

**Picture.** Look first at the top box: the model, one `Module` that holds three others as attributes, shown by the arrows down to `model.first`, `model.act` and `model.second`. The two `Affine` boxes each hold two parameters, drawn as dotted orange boxes; `ReLU` holds none. The red numbers 1 to 4 are the order in which `model.parameters()` yields them. Then follow the green path along the bottom: the input 2.0 becomes 3.0 after `first`, stays 3.0 after `act`, and becomes −8.5 after `second`. Conclude: a model is a tree of objects; calling it walks the tree along `forward`, and `parameters()` walks the same tree to collect what training must change.

![A tree with a TwoStep module above two Affine modules and one ReLU module, the four parameters numbered in the order parameters() yields them, and the values 2.0, 3.0, 3.0 and -8.5 along the path of a call](../../figures/060_module_tree.png)

Last, the two details that explain what you see in real model code: why `super().__init__()` must come first, and how names such as `first.weight` arise. PyTorch does not scan `vars(self)` at every request. It keeps registries, dictionaries filled at the moment an attribute is assigned. The hook for that is one more special method: `object.__setattr__(self, name, value)` is "Called when an attribute assignment is attempted" ([Python 3.13 data model](https://docs.python.org/3.13/reference/datamodel.html#object.__setattr__)).

This toy registry supports initial registration and replacement by the same registered kind only. Reassigning a registered name to an ordinary value or the other kind, or deleting that attribute, needs registry maintenance that this example does not implement. For example, after `model.first = None`, the toy's `_modules["first"]` still holds the old layer, so `named_parameters()` still yields `first.weight` and `first.bias`. Its walk also assumes there are no cycles or shared parameters; the investigation below adds an identity filter to a separate attribute-scanning design. These are limits of the toy, not promises about PyTorch.

<!-- run:060-20 -->
```python
class Parameter:
    def __init__(self, value):
        self.value = float(value)
        self.grad = 0.0

    def __repr__(self):
        return f"Parameter({self.value})"


class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}

    def __setattr__(self, name, value):
        if isinstance(value, (Parameter, Module)):
            if "_parameters" not in vars(self):
                raise AttributeError("cannot assign a parameter or module before Module.__init__() call")
            if isinstance(value, Parameter):
                self._parameters[name] = value
            else:
                self._modules[name] = value
        object.__setattr__(self, name, value)

    def __call__(self, x):
        return self.forward(x)

    def named_parameters(self, prefix=""):
        for name, parameter in self._parameters.items():
            yield prefix + name, parameter
        for name, module in self._modules.items():
            yield from module.named_parameters(prefix + name + ".")


class Affine(Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.weight = Parameter(weight)
        self.bias = Parameter(bias)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.weight.value * x + self.bias.value


class TwoStep(Module):
    def __init__(self):
        super().__init__()
        self.first = Affine(2.0, -1.0)
        self.second = Affine(-3.0, 0.5)

    def forward(self, x):
        return self.second(self.first(x))


model = TwoStep()
print("model(2.0):", model(2.0))
print("registered modules of model:", list(model._modules))
print("registered parameters of model.first:", list(model.first._parameters))
print("an ordinary attribute is not registered:", model.first.calls, "calls;", "calls" in model.first._parameters)
for name, parameter in model.named_parameters():
    print(f"  {name:<14} {parameter}")


class NoSuper(Module):
    def __init__(self):
        self.weight = Parameter(1.0)


try:
    NoSuper()
except AttributeError as error:
    print("without super().__init__():", type(error).__name__ + ":", error)
```
<!-- out:060-20 -->
```text
model(2.0): -8.5
registered modules of model: ['first', 'second']
registered parameters of model.first: ['weight', 'bias']
an ordinary attribute is not registered: 1 calls; False
  first.weight   Parameter(2.0)
  first.bias     Parameter(-1.0)
  second.weight  Parameter(-3.0)
  second.bias    Parameter(0.5)
without super().__init__(): AttributeError: cannot assign a parameter or module before Module.__init__() call
```

1. `Module.__init__` creates two dictionaries on the instance: `_parameters` and `_modules`. They are per-instance state, created in `__init__` for the reason given in the class-attribute section.
2. `Module.__setattr__` runs for every `self.name = value` on a module. `isinstance(value, (Parameter, Module))` accepts either listed class or a subclass of either; the tuple means "any of these types". Such a value is recorded in the matching registry. If the registries do not exist yet, it raises. Then `object.__setattr__(self, name, value)` performs the ordinary assignment directly. Writing `self.name = value` inside this hook would invoke the same hook again, repeatedly, until `RecursionError`. Calling the base implementation avoids that recursion.
3. `named_parameters` yields `(name, parameter)` pairs from the registries, and adds a prefix for sub-modules: the attribute name and a dot.
4. `Affine.__init__` and `TwoStep.__init__` now start with `super().__init__()`, so the registries exist before the first parameter or sub-module is assigned.
5. `model(2.0)` is `first`: `2.0 × 2.0 − 1.0 = 3.0`, then `second`: `−3.0 × 3.0 + 0.5 = −8.5` (this `TwoStep` has no `ReLU`).
6. The registries show what was recorded: the model's sub-modules `first` and `second`, and the parameters `weight` and `bias` of `model.first`.
7. `self.calls = 0` is an ordinary attribute, an integer. It is stored, `forward` updates it (one call so far), and it is not registered as a parameter.
8. The four dotted names, `first.weight` to `second.bias`, are the path from the model to each parameter. PyTorch's names have the same form.
9. `NoSuper.__init__` assigns a parameter without calling `super().__init__()`. The assignment reaches `__setattr__`, the registries are missing, and the error names the cause.

Run here with torch 2.15.0, the real library gives the matching results. A class derived from `nn.Module` whose `__init__` assigns `self.layer = nn.Linear(2, 1)` without `super().__init__()` raises `AttributeError: cannot assign module before Module.__init__() call`. For a model that defines only `__init__` and `forward`, `type(model).__call__ is nn.Module.__call__` is `True`. The PyTorch documentation says of `forward`: "one should call the `Module` instance afterwards instead of this since the former takes care of running the registered hooks while the latter silently ignores them."

**Why a researcher cares.** Open [code/transformer.py](../../../code/transformer.py) and read `PositionwiseFeedForward`, lines 113 to 123, against the tiny version above.

- Line 113, `class PositionwiseFeedForward(nn.Module):`, is "derived from the base class".
- Line 117, `super().__init__()`, creates the registries on this instance.
- Lines 118 to 120 assign three sub-modules as attributes (`self.w_1`, `self.w_2`, `self.dropout`); the base class's `__setattr__` records each one.
- Line 122, `def forward(self, x):`, is the computation. There is no `__call__` in the class.
- Line 123 calls `self.w_1(x)`: an instance called like a function, which runs the base class's `__call__`, which runs that layer's `forward`.

The same pattern repeats in all the other classes: `MultiHeadAttention` (lines 75 to 107), `EncoderLayer` (lines 149 to 159) and `Transformer` (lines 268 to 312). Line 293, `for name, p in self.named_parameters():`, walks the tree with dotted names, and line 295 tests `"lut" in name` to treat embedding tables differently. Line 240, `self.register_buffer("pe", pe.unsqueeze(0))`, registers state that is saved with the model and is not a parameter. The main tutorial has its own from-scratch base class with a related parameter-walking contract in NumPy: `class Module` in [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 32 to 62, built in [Chapter 15](../../../tutorial/15_backprop_by_hand.md). That version registers arrays through `add_param`, not attribute assignment. It defines no `__call__`, so its callers use `forward` directly. What goes wrong without this knowledge: calling `model.forward(x)` and skipping whatever the library does around the call; storing layers in a plain Python list, where a registry never sees them, so they are missing from `parameters()` and are never trained; forgetting `super().__init__()`; and comparing two models or tensors with `==` and expecting one Boolean.

## Mental model

Draw a class object containing shared definitions, then separate instance objects containing their own state. Draw names and bound methods pointing to those instances. Use a candidate box for proposed updates and an arrow marking the final commit. This explains ownership and receiver binding; it does not imply absolute privacy, automatic copying, or that a valid object accurately models a real measurement process.

## Speaking the language

Say “construct an instance,” “initialize its attributes,” “call a method bound to this receiver,” and “shadow a class attribute on one instance.” Read `self._values = candidate` as “replace this instance's stored reference with the validated tuple.” Read `left == right` as “ask these types' comparison protocol whether the values are equal,” and `left is right` as “test whether these names identify the same object.”

## Translation practice

Translate “a valid count vector has n entries, each a nonnegative integer” into `c=(c₀,…,cₙ₋₁)` with `cᵢ∈{0,1,2,…}`, then the tuple invariant and exact-int checks. The total is `Σ_i cᵢ`; total() computes that quantity, including zero for the empty tuple. The code additionally excludes Python booleans, a representation decision that must be stated beside the mathematical domain.

Repair “__init__ returns the new object”: the ordinary class call returns the instance, while __init__ initializes it and returns None. Repair “an underscore makes state private”: it marks a non-public convention. Repair “returning a tuple always deep-copies my data”: a tuple can still hold shared mutable objects; the CountVector snapshot is safe because its admitted elements are immutable integers.

## Exercises

1. Identify the class object, instance, attribute, and bound method in `record = Recorder("C")`, `record.name`, and `record.add`. Which expressions actually call something?
2. Why must `__init__` not return self? What happens conceptually if validation raises before a class call finishes? Does that imply rollback of all possible effects?
3. Rewrite `record.add(6)` as the explicit class-function call used in the example. If `saved = record.add`, does saved refer to a copy of record?
4. Two SharedRecorder instances initially read the class list. One appends eight, then the other assigns its own values attribute to a new empty list. Explain both instances' lists and the class list afterward.
5. In Recorder, first.kind is shadowed. If Recorder.kind later changes to `"new default"`, which label does first read, and which does a second instance without a shadow read?
6. Trace constructing CountVector from `[1,4]`, changing that source list's first item to99, and retaining values(). What is stored? Why would nested-list elements require different reasoning?
7. CountVector currently stores `(2,5)`. Explain why replace([3,True]) preserves it, and why accepting True based only on `value>=0` would violate the contract.
8. Distinct instances contain `(1,2)` and `(1,2)`. Give == and is results. After replacing the first with `[2,1]`, are the instances equal even though their totals agree?
9. Distinguish returning NotImplemented, returning False, and raising NotImplementedError in __eq__. What does the direct call `left.__eq__((2,5))` return in the example?
10. Why is CountVector intentionally unhashable? Does it becoming unhashable mean its equality method cannot be used in an ordinary if statement?
11. A replacement method empties its old list, then validates and appends new values one at a time. Give a failing input that leaves a valid object partially changed, and describe a repair matching this lesson's contract.
12. Design tests covering construction ownership, rejected updates, saved bound methods, representation, and an unsupported comparison. Explain why defining a class named CountVector would not by itself establish these behaviors.

## Worked solutions

1. Recorder names the class object. Calling Recorder("C") constructs an instance and binds record to it. record.name reads its name attribute; record.add obtains a bound method without calling it. Parentheses on the class call request execution; the other two expressions merely retrieve attributes.
2. The initializer's return contract is None; returning the instance violates it. If validation raises, the class call does not supply a successfully initialized instance to the assignment. Earlier effects, such as writing to a separate list, would remain unless explicitly repaired, so the example validates before storing meaningful state or causing external effects.
3. `Recorder.add(record,6)` passes the receiver explicitly. Saved is bound to the original instance, not to a copy; calls can mutate that object's observations. Rebinding the variable record afterward does not redirect an already saved bound method.
4. Initially both read the same class list. After the append it contains eight. Assigning `second.values=[]` creates a separate instance attribute for second. First still reads `[8]`, second reads `[]`, and SharedRecorder.values remains `[8]`. Assignment shadows; append had mutated the shared list.
5. First continues to read its instance label `"local label"`. Second falls back to the updated class attribute and reads `"new default"`. Changing the class does not overwrite an existing ordinary instance attribute of the same name.
6. The stored tuple and retained snapshot are `(1,4)`. Replacing a source-list element does not edit that tuple, and the integer objects cannot be mutated. If elements were lists, a tuple conversion would preserve references to those inner lists; editing an inner list could affect the apparent snapshot. This class rejects that broader domain.
7. The tuple candidate is constructed and checked before self._values is assigned. True fails the exact-int type test, so assignment is never reached. True is nonnegative and numerically equals one in Python, demonstrating why a range condition alone does not enforce this representation contract.
8. Initially == is True and is is False. After replacement, == is False because ordered entries differ. Both totals happen to be three, but equality of a derived summary is weaker than equality of the represented vectors.
9. NotImplemented declines this implementation's comparison so the protocol can continue. False answers a comparison negatively. NotImplementedError interrupts execution with an exception. The direct method call returns the NotImplemented singleton; the ordinary equality expression against that tuple ultimately produces False.
10. Value equality can change after replacement, so storing it as a hash key would require additional design. Defining equality without a hash disables hashing automatically for this class. Equality still returns a Boolean for supported comparisons and can be used in an if condition; hashing is a separate operation.
11. Starting with `[2,5]`, replacement by `[7,-1]` could clear the old state, append seven, then reject −1, leaving `[7]`. Construct and validate a complete local candidate first, then replace the stored reference only after all checks succeed. Test the entire preexisting state after rejection, not just the exception type.
12. Mutate an admitted source list after construction and expect the original stored tuple; derive that expectation from ownership. Reject a negative or Boolean update and compare state before and after. Save a method, rebind the caller's variable, and verify the method still targets its original instance. Predict repr from the exact stored tuple, and check unsupported __eq__ returns NotImplemented. A class name identifies a type; it does not itself select ownership, validation, mutability, or comparison policies. Those policies need definitions, an implementation, and evidence.

## Checkpoint

Explain both example classes without saying “Python magic.” Trace construction, receiver insertion, attribute lookup, state ownership, candidate validation, equality, and hashing as separate operations. Design a small new object whose invariant has a mathematical meaning, then test one valid update, one rejected update, one alias, and one independent instance. State which operations may change it and whether returned data shares mutable storage.

This lesson supplies ordinary class and object semantics needed to read numerical-library APIs. General inheritance design, properties and descriptors, custom allocation, dataclasses in depth, operator-overloading design, and numerical arrays remain separate topics. The mathematical course and its remaining probability, inference, and research obligations continue alongside this implementation sequence.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever you read a class, use an object from a library, or design a class of your own.

1. **Class or instance?** Which name is the description, and which names are the objects made from it?
2. **What is the state?** Print `vars(obj)`. Which attributes are on the instance, and which are found on the class?
3. **What is the invariant?** One sentence that must be true of the state after construction and after every supported operation.
4. **Which operations change the state?** For each method: does it mutate, or return something new? What does it return?
5. **Who else holds references to the mutable parts?** Check the way in (constructor arguments) and the way out (return values). Is sharing intended?
6. **What does a failed operation leave behind?** Is the last line that can raise above the first line that modifies stored state?
7. **What do `==`, `repr`, `len`, `[]` and `()` mean for this type?** Each is a method someone chose to define. Read which, and what it returns.
8. **Is it hashable, and should it be?** Can the part of the state that decides equality change?
9. **For a model class:** which attributes are parameters, which are sub-modules, which are plain state? Does `__init__` call `super().__init__()` first? Is the object called (`model(x)`), not its `forward`?

### Where this lives in real systems

Each pointer below was checked by opening the file on 2026-12-08.

- **Derived classes that define `__init__` and `forward`, sometimes with helper methods, but no `__call__`.** [code/transformer.py](../../../code/transformer.py): `PositionwiseFeedForward`, lines 113 to 123; `MultiHeadAttention`, lines 75 to 107; `Transformer`, lines 268 to 312. No class in the file defines `__call__`; `nn.Module` supplies it.
- **`super().__init__()` first.** The same file, lines 84, 117, 135, 151, 164, 181, 200, 216, 230 and 270: the first statement of every `__init__`.
- **State that is not a parameter.** Line 93, `self.attn = None`, and line 104, where `forward` stores the latest attention weights in it: a method that changes the object's state as a side effect. Line 240, `self.register_buffer("pe", pe.unsqueeze(0))`.
- **Two attributes, one object, on purpose.** Lines 286 and 287 tie the embedding and output weights. [Chapter 7](../../../tutorial/07_transformer_architecture.md) explains why the paper shares that matrix.
- **Walking the parameter tree by name.** Line 293, `for name, p in self.named_parameters():`.
- **A class with generated special methods.** Lines 26 and 27: `@dataclass` above `class TransformerConfig:`. A dataclass is a class whose `__init__`, `__repr__` and `__eq__` are written for it from the list of fields; the Python documentation describes the module as "automatically adding generated special methods such as `__init__()` and `__repr__()` to user-defined classes". The original text leaves dataclasses for later; knowing this lesson, you know what is being generated.
- **A base class written from scratch.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 32 to 62: `class Module` with `self.params`, `self.grads`, `add_param`, `named_parameters` (which scans `self.__dict__`, the dictionary that `vars(self)` returns) and `zero_grad`, plus `n_params`. It has no `__call__` or assignment hook; `add_param` registers arrays explicitly and callers invoke `forward`. [Chapter 15](../../../tutorial/15_backprop_by_hand.md) builds it.
- **The model classes read line by line.** [Transformer line by line, part 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md) and [part 4](../../../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md).
- **Counting parameters through the iterator.** [code/00_foundations.py](../../../code/00_foundations.py), line 484: `n_params = sum(p.numel() for p in model.parameters())`.

### A small investigation

**Question.** If two layers of a model hold the same `Parameter` object (tied weights, as on lines 286 and 287 of `code/transformer.py`), what does a parameter walk report, and what does an optimizer step do?

**Prediction, written before running.** A walk that scans attributes and yields every `Parameter` it meets will yield the tied parameter twice, once per attribute that refers to it. So (a) it will count 4 parameters where there are 3 distinct objects, and (b) an update loop over that walk will apply the step to the tied weight twice: with gradient 1.0 and rate 0.1, the tied weight will move from 2.0 to 1.8 where one step would give 1.9. A walk that skips objects it has already yielded (compared by identity, with `id`) will count 3 and move the weight to 1.9. With no tying, both walks will agree: count 4 and weight 1.9.

**Method.** A model with two `Affine` layers, each with weight 2.0 and bias 0.0. Four runs: untied or tied, crossed with the naive walk or the walk that removes repeats. In each run set every gradient to 1.0, apply one update of rate 0.1 through the chosen walk, and print the count and the two weights. `id(obj)` returns an integer that identifies an object for as long as it exists; two names refer to one object exactly when their `id` values are equal.

`getattr(obj, name)` retrieves the attribute named by the string `name`. Thus `getattr(model, "parameters")` retrieves the same bound method as `model.parameters`. Here `walk_name` selects a walk without calling it; `walk()` then creates a fresh generator. `sum(1 for _ in walk())` counts its items, as in snippet 060-19. This simplified `Module` again has no initializer or registries to set up.

**Criterion, decided before running.** The prediction is confirmed if the four rows are: untied, naive: count 4, weights 1.9 and 1.9; untied, repeats removed: count 4, weights 1.9 and 1.9; tied, naive: count 4, weights 1.8 and 1.8; tied, repeats removed: count 3, weights 1.9 and 1.9. Any other number refutes it.

<!-- run:060-21 -->
```python
class Parameter:
    def __init__(self, value):
        self.value = float(value)
        self.grad = 0.0


class Module:
    def __call__(self, x):
        return self.forward(x)

    def parameters_naive(self):
        for value in vars(self).values():
            if isinstance(value, Parameter):
                yield value
            elif isinstance(value, Module):
                yield from value.parameters_naive()

    def parameters(self):
        seen = set()
        for parameter in self.parameters_naive():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                yield parameter


class Affine(Module):
    def __init__(self, weight, bias):
        self.weight = Parameter(weight)
        self.bias = Parameter(bias)

    def forward(self, x):
        return self.weight.value * x + self.bias.value


class TwoStep(Module):
    def __init__(self):
        self.first = Affine(2.0, 0.0)
        self.second = Affine(2.0, 0.0)

    def forward(self, x):
        return self.second(self.first(x))


def sgd_step(parameters, rate):
    for p in parameters:
        p.value -= rate * p.grad


for tied in (False, True):
    for walk_name in ("parameters_naive", "parameters"):
        model = TwoStep()
        if tied:
            model.second.weight = model.first.weight
        walk = getattr(model, walk_name)
        count = sum(1 for _ in walk())
        for p in model.parameters():
            p.grad = 1.0
        sgd_step(walk(), 0.1)
        print(f"tied={tied!s:<5} walk={walk_name:<16} count={count}  "
              f"first.weight={model.first.weight.value:.1f}  second.weight={model.second.weight.value:.1f}  "
              f"same object={model.first.weight is model.second.weight}")
```
<!-- out:060-21 -->
```text
tied=False walk=parameters_naive count=4  first.weight=1.9  second.weight=1.9  same object=False
tied=False walk=parameters       count=4  first.weight=1.9  second.weight=1.9  same object=False
tied=True  walk=parameters_naive count=4  first.weight=1.8  second.weight=1.8  same object=True
tied=True  walk=parameters       count=3  first.weight=1.9  second.weight=1.9  same object=True
```

**Result.** All four rows match. Untied, the two walks agree. Tied, the naive walk counts 4 and moves the shared weight by two steps, to 1.8; both attributes show 1.8 because they are one object (`same object=True`). The walk that removes repeats counts 3 and moves it by one step, to 1.9.

The real library removes repeats. Run here with torch 2.15.0: a module with two bias-free 2-by-2 linear layers reports 2 parameters holding 8 numbers; after `m.b.weight = m.a.weight` it reports 1 parameter holding 4 numbers, and `named_parameters()` lists only `a.weight`. The PyTorch signature shows the switch: `named_parameters(prefix='', recurse=True, remove_duplicate=True)`.

**What would have changed my mind.** If the tied, naive row had shown 1.9, the walk would not have visited the shared object twice, and my model of "one yield per attribute" would have been wrong. If the untied rows had differed from each other, removing repeats would have been dropping distinct parameters, which would mean it compared by value and not by identity: two different parameters that both hold 2.0 must both be kept. What this investigation does not show: whether tying is a good idea for a given model. It shows only what the bookkeeping must do when tying is used. It also explains a number seen in practice: the parameter count of a model with tied embeddings is smaller than the sum over its layers.

### Say it in one minute

"A class describes a kind of object; calling the class makes an instance. Construction is two steps: Python creates an empty instance, then calls init with that instance as self to fill in its state. A method is a function stored on the class, and record dot add of four is the same as Recorder dot add of record and four: the object in front of the dot becomes self. For ordinary data attributes, reading looks on the instance, then its class, then its base classes. Assignment stores on the instance unless the class customizes it, for example with a property or dunder setattr. So a list written in the class body is one list shared by every instance, and per-instance containers must be created in init. An object's contract is an invariant about its state: I protect it at the way in and the way out by storing immutable snapshots, and in an update by building and checking a complete candidate before the one assignment that commits it. Syntax such as repr, double equals, len, square brackets and a call reaches special methods that I choose to define; defining equality without a hash method disables hashing, which is right for a mutable value object. A neural-network module is all of this at once: a base class supplies the call and the walk over parameters, each derived class supplies init and forward, and that is why model code says super dot init first and calls the model, not its forward."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Predict the seven printed lines.

```text
class Meter:
    unit = "tokens"
    readings = []

    def __init__(self, label):
        self.label = label

m1 = Meter("train")
m2 = Meter("eval")
m1.unit = "bytes"
m1.readings.append(10)
m2.readings = [99]
Meter.unit = "words"

print("1:", m1.unit)
print("2:", m2.unit)
print("3:", m1.readings)
print("4:", m2.readings)
print("5:", Meter.readings)
print("6:", vars(m1))
print("7:", vars(m2))
```

**Worked solution.** Classify each statement as an assignment (stores on the object in front of the dot) or a read followed by a mutation (searches instance, then class).

1. After the two constructions: `vars(m1) = {'label': 'train'}`, `vars(m2) = {'label': 'eval'}`. The class holds `unit = "tokens"` and one list, `readings = []`.
2. `m1.unit = "bytes"` is an assignment: stored on `m1`. `vars(m1) = {'label': 'train', 'unit': 'bytes'}`.
3. `m1.readings.append(10)` is a read, then a mutation. `readings` is not on `m1`, so it is found on the class. The class's list becomes `[10]`. `vars(m1)` is unchanged.
4. `m2.readings = [99]` is an assignment: a new list stored on `m2`. `vars(m2) = {'label': 'eval', 'readings': [99]}`. The class's list is still `[10]`.
5. `Meter.unit = "words"` is an assignment on the class.
6. Line 1: `m1.unit` finds the instance's own value: `bytes`.
7. Line 2: `m2.unit` is not on `m2`; the class gives `words`.
8. Line 3: `m1.readings` is not on `m1`; the class gives `[10]`.
9. Line 4: `m2.readings` is on `m2`: `[99]`.
10. Line 5: `Meter.readings` is `[10]`.
11. Lines 6 and 7: the two states from steps 2 and 4.

<!-- run:060-22 -->
```python
class Meter:
    unit = "tokens"
    readings = []

    def __init__(self, label):
        self.label = label


m1 = Meter("train")
m2 = Meter("eval")
m1.unit = "bytes"
m1.readings.append(10)
m2.readings = [99]
Meter.unit = "words"

print("1:", m1.unit)
print("2:", m2.unit)
print("3:", m1.readings)
print("4:", m2.readings)
print("5:", Meter.readings)
print("6:", vars(m1))
print("7:", vars(m2))
```
<!-- out:060-22 -->
```text
1: bytes
2: words
3: [10]
4: [99]
5: [10]
6: {'label': 'train', 'unit': 'bytes'}
7: {'label': 'eval', 'readings': [99]}
```

### Problem 2 (by hand, a state table)

For the class `Tally` in the snippet below, write the state `vars(...)` of the first object after each of these statements, and the value each call returns: `t = Tally(10)`; `u = t`; `r1 = t.bump(5)`; `r2 = Tally.bump(u, -3)`; `saved = t.bump`; `t = Tally(0)`; `r3 = saved(1)`.

**Worked solution.** Call the first object A and the object made by `Tally(0)` B.

| Step | Statement | Receiver (`self`) | State of A after | Returned |
|---|---|---|---|---|
| 1 | `t = Tally(10)` | A (new) | `count=10`, `history=[10]` | instance A |
| 2 | `u = t` | — | unchanged; `u` is a second name for A | — |
| 3 | `r1 = t.bump(5)` | A | `count=15`, `history=[10, 15]` | 15 |
| 4 | `r2 = Tally.bump(u, -3)` | A (passed by hand; `u` is A) | `count=12`, `history=[10, 15, 12]` | 12 |
| 5 | `saved = t.bump` | — | unchanged; `saved` is bound to A | — |
| 6 | `t = Tally(0)` | B (new) | unchanged; `t` now names B | instance B |
| 7 | `r3 = saved(1)` | A (the bound method kept it) | `count=13`, `history=[10, 15, 12, 13]` | 13 |

The Returned column records each call expression's result. `Tally(10)` returns A and `Tally(0)` returns B; each `__init__` returns `None` internally. Assignment then binds `t` to the class call's result. Rows with no call keep the dash. B is untouched by step 7: `count=0`, `history=[0]`.

Check: A's history must list its count after construction and after each bump, in order: 10, then `10 + 5 = 15`, then `15 − 3 = 12`, then `12 + 1 = 13`.

<!-- run:060-23 -->
```python
class Tally:
    def __init__(self, start):
        self.count = start
        self.history = [start]

    def bump(self, amount):
        self.count = self.count + amount
        self.history.append(self.count)
        return self.count


t = Tally(10)
print("after Tally(10):  ", vars(t))
u = t
r1 = t.bump(5)
print("after t.bump(5):  ", vars(t), "| returned", r1)
r2 = Tally.bump(u, -3)
print("after Tally.bump(u, -3):", vars(t), "| returned", r2)
saved = t.bump
t = Tally(0)
r3 = saved(1)
print("after saved(1):   ", vars(u), "| returned", r3)
print("the new t:        ", vars(t))
```
<!-- out:060-23 -->
```text
after Tally(10):   {'count': 10, 'history': [10]}
after t.bump(5):   {'count': 15, 'history': [10, 15]} | returned 15
after Tally.bump(u, -3): {'count': 12, 'history': [10, 15, 12]} | returned 12
after saved(1):    {'count': 13, 'history': [10, 15, 12, 13]} | returned 13
the new t:         {'count': 0, 'history': [0]}
```

### Problem 3 (find and repair the error)

Two experiments are logged with the class below, and each shows the other's losses. Find the cause and repair it. Then make sure the repair also protects a list that the caller passes in.

```text
class Experiment:
    def __init__(self, name, losses=[]):
        self.name = name
        self.losses = losses
```

**Worked solution.**

1. The default value `[]` is created once, when the `def` statement runs (lesson 034: defaults are created at definition time). Call that list D.
2. `first = Experiment("lr=0.1")` passes no `losses`, so the parameter refers to D, and `self.losses = losses` stores D on `first`.
3. `second = Experiment("lr=0.01")` does the same. `second.losses` is D too.
4. Every `log` appends to D. Both objects show every loss. This is the shared-list bug of the lesson, reached through a default argument and not through a class attribute. `vars(first)` does contain `losses` here, so the `vars` check alone does not reveal it; `first.losses is second.losses` does.
5. Repair: use `None` as the default and build the list inside `__init__`: `self.losses = [] if losses is None else list(losses)`. The expression `a if condition else b` is the conditional expression of lesson 059.
6. `list(losses)` copies a list that the caller passes, so the object owns its storage: the way-in boundary of the ownership section.

<!-- run:060-24 -->
```python
class Experiment:
    def __init__(self, name, losses=[]):
        self.name = name
        self.losses = losses

    def log(self, loss):
        self.losses.append(loss)


first = Experiment("lr=0.1")
second = Experiment("lr=0.01")
first.log(0.9)
second.log(5.0)
print("broken:  ", first.losses, second.losses, "| one list:", first.losses is second.losses)


class ExperimentRepaired:
    def __init__(self, name, losses=None):
        self.name = name
        self.losses = [] if losses is None else list(losses)

    def log(self, loss):
        self.losses.append(loss)


first = ExperimentRepaired("lr=0.1")
second = ExperimentRepaired("lr=0.01")
first.log(0.9)
second.log(5.0)
print("repaired:", first.losses, second.losses, "| one list:", first.losses is second.losses)

given = [1.0, 2.0]
third = ExperimentRepaired("resumed", given)
third.log(3.0)
print("the caller's list is untouched:", given, "| the object's list:", third.losses)
```
<!-- out:060-24 -->
```text
broken:   [0.9, 5.0] [0.9, 5.0] | one list: True
repaired: [0.9] [5.0] | one list: False
the caller's list is untouched: [1.0, 2.0] | the object's list: [1.0, 2.0, 3.0]
```

### Problem 4 (explain aloud)

A colleague new to Python asks: "What is `self`, and why do I write it in the `def` and not in the call?" Without writing, answer in about thirty seconds. Then compare with the model answer.

**Model answer.** "A method is an ordinary function stored on the class. Its first parameter receives the object the method is being called on. When I write record dot add of four, Python takes the object in front of the dot, record, and passes it as that first argument, so the function runs as add of record and four. That is why the def has two parameters and the call shows one argument: the other one is in front of the dot. The name self is a convention, not a keyword; any name would work, and everybody uses self. Inside the method, self dot values means this particular object's values, which is how one function can serve every instance. If I forget self in the def, the call fails and says it was given one more argument than the function takes. If I write values equals an empty list without self dot, I bind a local name in this example. If I write values dot append without self dot, I look up a bare name by the scope rules: I may find an outer name or get a NameError."

Check your spoken answer against four points: it said the receiver is passed as the first argument; it explained the count of arguments; it said `self` is a convention; it named one error that a missing `self` produces.

### Problem 5 (coding)

Write a class `RunningMean` with this contract. State: a count and a total of finite numbers. `add(value)` accepts an exact `int` or `float` type (not a `bool`) only if conversion gives a finite float and the proposed total stays finite. Reject unrepresentable integers and overflowing totals with `ValueError`. `extend(values)` accepts a list or tuple and is all-or-nothing: if any value is bad or the proposed total is nonfinite, the object is unchanged. `mean()` raises `ValueError` when no value has been added. `len(obj)` is the count. `repr` shows the state. Two `RunningMean` objects are equal when their counts and totals are equal; comparison with another type is declined. Show a rejected `extend` leaving the state unchanged.

**Worked solution.**

<!-- run:060-25 -->
```python
import math


class RunningMean:
    def __init__(self):
        self._total = 0.0
        self._count = 0

    def _checked(self, value):
        if type(value) not in (int, float):
            raise ValueError(f"value must be a finite number, got {value!r}")
        try:
            converted = float(value)
        except OverflowError:
            raise ValueError("value must fit in a finite float") from None
        if not math.isfinite(converted):
            raise ValueError(f"value must be a finite number, got {value!r}")
        return converted

    def add(self, value):
        value = self._checked(value)
        new_total = self._total + value
        if not math.isfinite(new_total):
            raise ValueError("total must remain finite")
        self._total = new_total
        self._count += 1

    def extend(self, values):
        if type(values) not in (list, tuple):
            raise ValueError("values must be a list or tuple")
        candidate = [self._checked(value) for value in values]
        new_total = self._total + sum(candidate)
        if not math.isfinite(new_total):
            raise ValueError("total must remain finite")
        self._total = new_total
        self._count += len(candidate)

    def mean(self):
        if self._count == 0:
            raise ValueError("the mean of no values is undefined")
        return self._total / self._count

    def __len__(self):
        return self._count

    def __repr__(self):
        return f"RunningMean(count={self._count}, total={self._total})"

    def __eq__(self, other):
        if type(other) is not RunningMean:
            return NotImplemented
        return (self._count, self._total) == (other._count, other._total)


m = RunningMean()
print(m, "| len", len(m), "| bool", bool(m))
try:
    m.mean()
except ValueError as error:
    print("mean of nothing:", error)

m.add(2)
m.extend([4, 9])
print(m, "| len", len(m), "| mean", m.mean())

before = repr(m)
for bad in ([1, float("nan")], [1, "2"], iter([1, 2])):
    try:
        m.extend(bad)
    except ValueError as error:
        print("rejected:", error)
print("unchanged after three rejections:", repr(m) == before)

other = RunningMean()
other.extend([9, 4, 2])
print("m == other:", m == other, "| m is other:", m is other, "| m == 15.0:", m == 15.0)

for mode in ("add overflow", "extend overflow", "huge int"):
    probe = RunningMean()
    probe.add(1e308)
    before = vars(probe).copy()
    try:
        if mode == "add overflow":
            probe.add(1e308)
        elif mode == "extend overflow":
            probe.extend([1e308, 1e308])
        else:
            probe.add(10**400)
    except ValueError as error:
        print(mode + ":", error, "| unchanged:", vars(probe) == before)
```
<!-- out:060-25 -->
```text
RunningMean(count=0, total=0.0) | len 0 | bool False
mean of nothing: the mean of no values is undefined
RunningMean(count=3, total=15.0) | len 3 | mean 5.0
rejected: value must be a finite number, got nan
rejected: value must be a finite number, got '2'
rejected: values must be a list or tuple
unchanged after three rejections: True
m == other: True | m is other: False | m == 15.0: False
add overflow: total must remain finite | unchanged: True
extend overflow: total must remain finite | unchanged: True
huge int: value must fit in a finite float | unchanged: True

```

Step by step:

1. `__init__` creates the two attributes of the state. The invariant: `_count` is a nonnegative integer, `_total` is a finite float, and `_total` is the floating-point accumulated sum of the `_count` accepted values. It can include rounding error.
2. `_checked` is a helper with a leading underscore (not part of the public contract). The exact-type test `type(value) not in (int, float)` rejects `True`, text and everything else. `float(value)` converts the admitted input first; an integer too large for a float raises `OverflowError`, which this helper translates to `ValueError`. `math.isfinite` checks the converted value for `nan` and infinities.
3. `add` computes `new_total` locally, then checks it before assigning either stored field. Finite operands can overflow: `1e308 + 1e308` is `inf`. Validating each input alone does not protect the total.
4. `extend` converts every candidate value, computes the proposed total, and rejects a nonfinite result before committing the total and count. These checks cover validation failures, not arbitrary external interruption between assignments.
5. `mean` refuses to divide by zero and says why.
6. `__len__` returns the count, so an empty `RunningMean` is false in a truth test: the first printed line shows `bool False`.
7. The three bad inputs (a `nan`, a text value, an iterator) are each rejected, and `repr(m) == before` confirms the state is exactly as it was.
8. `m == other` is `True` for two objects with count 3 and total 15.0, although they are different objects and received the values in a different grouping. `m == 15.0` is `False`: `__eq__` declined, the float declined, and `==` fell back to identity.

9. The final probes reject overflow in `add`, overflow in `extend`, and an unrepresentable integer. Each compares both stored fields with their pre-call values.

A design note for honesty: equality of float totals is exact equality. Two objects that received the same numbers in a different order could differ in the last bit of `_total` and compare unequal. For these small whole numbers the sums are exact. Lesson 063 treats rounding.

### Problem 6 (connects to machine learning)

Using the `Module` and `Affine` of the investigation, write `Sequential(Module)`: it takes any number of modules, applies them in order when called, and supports `len(net)`, `net[i]` and `repr`. Its `parameters()` must find the parameters of the layers, which are stored in a tuple, and yield each distinct parameter once even if a layer is repeated. Use a finite structure with no cycles. Build `Sequential(Affine(2.0, -1.0), ReLU(), Affine(-3.0, 0.5))`, show each layer's input and output for `x = 2.0`, and show the parameters. Then check that one update loop changes each parameter of `Sequential(shared, shared)` only once.

**Worked solution.**

<!-- run:060-26 -->
```python
class Parameter:
    def __init__(self, value):
        self.value = float(value)
        self.grad = 0.0

    def __repr__(self):
        return f"Parameter({self.value})"


class Module:
    def __call__(self, x):
        return self.forward(x)

    def parameters_naive(self):
        for value in vars(self).values():
            if isinstance(value, Parameter):
                yield value
            elif isinstance(value, Module):
                yield from value.parameters_naive()
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Module):
                        yield from item.parameters_naive()

    def parameters(self):
        seen = set()
        for parameter in self.parameters_naive():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                yield parameter


class Affine(Module):
    def __init__(self, weight, bias):
        self.weight = Parameter(weight)
        self.bias = Parameter(bias)

    def __repr__(self):
        return f"Affine({self.weight.value}, {self.bias.value})"

    def forward(self, x):
        return self.weight.value * x + self.bias.value


class ReLU(Module):
    def __repr__(self):
        return "ReLU()"

    def forward(self, x):
        return x if x > 0 else 0.0


class Sequential(Module):
    def __init__(self, *layers):
        for layer in layers:
            if not isinstance(layer, Module):
                raise TypeError(f"every layer must be a Module, got {type(layer).__name__}")
        self.layers = tuple(layers)

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, index):
        return self.layers[index]

    def __repr__(self):
        return f"Sequential{self.layers!r}"

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


net = Sequential(Affine(2.0, -1.0), ReLU(), Affine(-3.0, 0.5))
print(net)
print("len(net):", len(net), "| net[0]:", net[0], "| net[-1]:", net[-1])
x = 2.0
for layer in net:
    y = layer(x)
    print(f"  {layer!r:<18} {x} -> {y}")
    x = y
print("net(2.0):", net(2.0))
print("parameters:", list(net.parameters()))
try:
    Sequential(Affine(1.0, 0.0), abs)
except TypeError as error:
    print(type(error).__name__ + ":", error)

shared = Affine(2.0, 1.0)
repeated = Sequential(shared, shared)
print("repeated layer: naive count", sum(1 for _ in repeated.parameters_naive()),
      "| distinct count", sum(1 for _ in repeated.parameters()))
for p in repeated.parameters():
    p.grad = 1.0
for p in repeated.parameters():
    p.value -= 0.1 * p.grad
print(f"after one update: weight {shared.weight.value:.1f}  bias {shared.bias.value:.1f}")
```
<!-- out:060-26 -->
```text
Sequential(Affine(2.0, -1.0), ReLU(), Affine(-3.0, 0.5))
len(net): 3 | net[0]: Affine(2.0, -1.0) | net[-1]: Affine(-3.0, 0.5)
  Affine(2.0, -1.0)  2.0 -> 3.0
  ReLU()             3.0 -> 3.0
  Affine(-3.0, 0.5)  3.0 -> -8.5
net(2.0): -8.5
parameters: [Parameter(2.0), Parameter(-1.0), Parameter(-3.0), Parameter(0.5)]
TypeError: every layer must be a Module, got builtin_function_or_method
repeated layer: naive count 4 | distinct count 2
after one update: weight 1.9  bias 0.9

```

Step by step:

1. `def __init__(self, *layers):` uses a star in the parameter list: `layers` receives all the positional arguments as one tuple, however many there are.
2. Each layer is checked with `isinstance(layer, Module)` before anything is stored: validation first. The last lines of the output show `abs`, a built-in function, refused with its type name.
3. `self.layers = tuple(layers)` stores an immutable sequence of the modules.
4. `__len__` and `__getitem__` hand the questions to that tuple. With `__getitem__` defined, `for layer in net:` works through the sequence protocol, as in step 5 of the special-methods part.
5. `forward` threads `x` through the layers: each output is the next input.
6. `Module.parameters_naive` adds a branch to the investigation's walk: `isinstance(value, (list, tuple))` accepts either container type (including subclasses), then looks inside for modules. Both recursive branches call `parameters_naive`. The outer `parameters` wrapper keeps one `seen` set for the whole traversal and filters repeats by identity, including repeats reached through different sub-modules. Without the container branch, the tuple of layers would yield nothing; without the wrapper, a repeated layer would yield its parameters twice. This walk handles module attributes and modules inside a list or tuple; it does not scan dictionaries or nested containers.
7. The table of the forward pass matches the hand trace in the lesson: 2.0 → 3.0 → 3.0 → −8.5.
8. `shared` has two parameter objects: weight and bias. The naive walk through `Sequential(shared, shared)` visits weight, bias, weight, bias: four yields. The wrapper yields two objects. With gradient 1.0 and rate 0.1, one update loop gives weight 1.9 and bias 0.9, displayed to one decimal place. The repeated forward calls remain: we remove duplicate parameters from the update walk, not layers from the computation.

That sixth step is a real hazard in PyTorch, where registration happens at attribute assignment: a plain Python list of layers is not registered, and the library provides `nn.ModuleList` and `nn.Sequential` so that layers held in a sequence are seen. The file [code/transformer.py](../../../code/transformer.py) uses `nn.ModuleList` for its stacks of layers (line 165).

### Problem 7 (hard: an equality that does not return a Boolean)

A vector class defines `__eq__` to return a list of entry-by-entry comparisons, as array libraries do. Predict what `if v == w:` does for `v = Vec([1, 2, 3])` and `w = Vec([9, 9, 9])`. Explain the result, give two correct ways to ask "are these vectors equal", and say what happens for two empty vectors.

**Worked solution.**

1. `v == w` calls `Vec.__eq__(v, w)`, which returns `[1 == 9, 2 == 9, 3 == 9]`, the list `[False, False, False]`. The data model allows this: comparison methods "can return any value, so if the comparison operator is used in a Boolean context (e.g., in the condition of an `if` statement), Python will call `bool()` on the value to determine if the result is true or false."
2. `if v == w:` therefore tests `bool([False, False, False])`. A list is true when it is not empty. This list has three items. The condition is true, and the branch runs, although no entry is equal.
3. Correct question 1, for two `Vec` instances of the same length: `all(v == w)`, "every entry is equal". Here `all([False, False, False])` is `False`. Unequal lengths raise `ValueError`. With an unrelated type such as an integer, both sides decline equality and `v == 5` is `False`; `all(False)` raises `TypeError` because a Boolean is not iterable. Use `same_as` when those inputs should return false.
4. Correct question 2: a method that returns one Boolean, `v.same_as(w)`, which compares the stored tuples.
5. For two empty vectors, `Vec([]) == Vec([])` is `[]`. `bool([])` is `False`, so `if v == w:` says "not equal" for two equal vectors. `all([])` is `True` (a statement about every entry of an empty list is true, because there is no entry for which it fails). So the bare `if` is wrong in both directions: true for unequal vectors, false for equal empty ones.

<!-- run:060-27 -->
```python
class Vec:
    def __init__(self, values):
        self._values = tuple(values)

    def __repr__(self):
        return f"Vec({list(self._values)!r})"

    def __eq__(self, other):
        if type(other) is not Vec:
            return NotImplemented
        if len(self._values) != len(other._values):
            raise ValueError("lengths differ")
        return [a == b for a, b in zip(self._values, other._values)]

    def same_as(self, other):
        if type(other) is not Vec:
            return False
        return self._values == other._values


v = Vec([1, 2, 3])
w = Vec([9, 9, 9])
print("v == w returns:", v == w)
if v == w:
    print("the if statement took the branch, although no entry is equal")
print("bool of that list:", bool(v == w), "| all:", all(v == w), "| any:", any(v == w))
print("v.same_as(w):", v.same_as(w), "| v.same_as(Vec([1, 2, 3])):", v.same_as(Vec([1, 2, 3])))
print("empty vectors:", Vec([]) == Vec([]), "| bool:", bool(Vec([]) == Vec([])), "| all:", all(Vec([]) == Vec([])))
```
<!-- out:060-27 -->
```text
v == w returns: [False, False, False]
the if statement took the branch, although no entry is equal
bool of that list: True | all: False | any: False
v.same_as(w): False | v.same_as(Vec([1, 2, 3])): True
empty vectors: [] | bool: False | all: True
```

NumPy avoids the silent wrong answer by refusing the truth test: the `ValueError` quoted in the lesson ("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()") exists because of this problem. Lesson 061 begins the study of arrays. The habit to take there: `==` on arrays answers "which entries are equal", and "are they equal" needs `all`, or a comparison function with a stated tolerance.

## Notebook

The companion notebook is [pq060_classes_methods_and_object_contracts.ipynb](../../../notebooks/prereq_steps/pq060_classes_methods_and_object_contracts.ipynb). It follows this lesson in order: class and instance with `vars`, the two steps of construction done by hand, `self` traced through three spellings of one call, the shared-list bug and its repair, ownership at the way in and the way out, a rejected update under both designs, the special methods and the syntax each one unlocks, a callable object, hashing and closeness, and the tiny `Module` trained on three points. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the observations a recorder receives, the values of a rejected replacement, the weights of the layers, the input to the model, and the learning rate and number of steps of the training loop. The notebook draws this lesson's four figures live from your numbers, adds a plot of the training loss that you can change, and ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq060_classes_methods_and_object_contracts.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The Python pages are the 3.13 documentation, which matches the Python installed for this layer (3.13.5). The addresses under `library/` for built-in functions, constants and exceptions now redirect to the same pages under `builtins/`; the text quoted is from the page reached.

**Primary sources**

1. Python Software Foundation, "Classes", *The Python Tutorial*, chapter 9, Python 3.13 documentation, <https://docs.python.org/3.13/tutorial/classes.html>, accessed 2026-12-08. Sections "Class Objects" (instantiation "creates an empty object"; `__init__` is invoked automatically), "Method Objects" ("the call `x.f()` is exactly equivalent to `MyClass.f(x)`"), "Class and Instance Variables" (the shared *tricks* list), "Random Remarks" (lookup "prioritizes the instance"; `self` is a convention), "Inheritance" (the search "proceeds to look in the base class") and "Private Variables" (the underscore convention). Used in the first, second, third, fourth, fifth and eighth step-by-step parts.
2. Python Software Foundation, "Data model", *The Python Language Reference*, Python 3.13, <https://docs.python.org/3.13/reference/datamodel.html>, accessed 2026-12-08. Entries `object.__new__`, `object.__init__` (called after creation; must not return a non-`None` value; a derived `__init__` must call the base one), `object.__repr__`, `object.__eq__` and the paragraphs on `NotImplemented` and the defaults, `object.__hash__` (the required property; mutable objects with `__eq__` should not define it; `__hash__` set to `None`), `object.__bool__`, `object.__len__`, `object.__getitem__`, `object.__call__`, `object.__setattr__` and "Special method lookup". Used in the second, seventh and eighth parts and in problem 7.
3. Python Software Foundation, "Built-in Functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/functions.html>, accessed 2026-12-08. Entries `vars` ("Return the `__dict__` attribute"), `repr` (the angle-bracket default), `hash` ("Numeric values that compare equal have the same hash value"), `iter` (the sequence protocol), `isinstance` (including a tuple of types), `getattr` (attribute lookup by string), `float` (conversion), `callable` and `super`. Used throughout.
4. Python Software Foundation, "Built-in Constants", Python 3.13 documentation, <https://docs.python.org/3.13/library/constants.html#NotImplemented>, accessed 2026-12-08. Defines `NotImplemented` as the value binary special methods return "to indicate that the operation is not implemented with respect to the other type". Used in step 3 of the seventh part.
5. Python Software Foundation, "Built-in Exceptions", Python 3.13 documentation, <https://docs.python.org/3.13/library/exceptions.html#NotImplementedError>, accessed 2026-12-08. States that "`NotImplementedError` and `NotImplemented` are not interchangeable" and that abstract methods in base classes should raise `NotImplementedError`. Used in step 3 of the seventh part and in snippet 060-18.
6. Python Software Foundation, "Glossary", Python 3.13 documentation, <https://docs.python.org/3.13/glossary.html>, accessed 2026-12-08. Entries *attribute*, *method* and *hashable*. Used in the first and eighth parts.
7. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html#math.isclose>, accessed 2026-12-08. Gives the finite-input closeness formula and separate rules for NaN and infinities. Used in snippet 060-17; the same page's `isfinite` entry supports the finite-total checks in 060-25.
8. Python Software Foundation, "`dataclasses` — Data Classes", Python 3.13 documentation, <https://docs.python.org/3.13/library/dataclasses.html>, accessed 2026-12-08. Describes the module as "automatically adding generated special methods such as `__init__()` and `__repr__()` to user-defined classes". Used in "Where this lives in real systems".
9. PyTorch Contributors, "Module", PyTorch 2.15 documentation, <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html>, accessed 2026-12-08. States "Base class for all neural network modules. Your models should also subclass this class", that sub-modules can be assigned "as regular attributes", that "an `__init__()` call to the parent class must be made before assignment on the child", the advice to call the instance and not `forward`, `register_buffer`, and the signature of `named_parameters` with `remove_duplicate=True`. Used in the eighth part and the investigation; the error message and the counts quoted there were produced by runs here with torch 2.15.0.

10. Python Software Foundation, "Execution model", *The Python Language Reference*, Python 3.13, <https://docs.python.org/3.13/reference/executionmodel.html#resolution-of-names>, accessed 2026-12-08. Distinguishes local name binding from lookup through enclosing scopes and explains `NameError`. Used in the missing-`self.` example and problem 4.

**Secondary sources to expand with**

- Raymond Hettinger, "Descriptor Guide", Python 3.13 documentation, <https://docs.python.org/3.13/howto/descriptor.html>: how attribute lookup really works beyond this lesson's simple rule, and how a function stored on a class becomes a bound method.
- Jeremy Howard, "What is `torch.nn` really?", PyTorch Tutorials, <https://docs.pytorch.org/tutorials/beginner/nn_tutorial.html>: builds a small network without `nn.Module` and then introduces `nn.Module`, `nn.Parameter` and the optimizer one at a time, which is the eighth part of this lesson in real PyTorch.
- PyTorch Contributors, "Modules", PyTorch 2.15 notes, <https://docs.pytorch.org/docs/2.15/notes/modules.html>: a guided tour of modules as building blocks, starting from "A Simple Custom Module".
- Python Software Foundation, *The Python Tutorial*, chapter 9, sections 9.5 "Inheritance" and 9.8 "Iterators", <https://docs.python.org/3.13/tutorial/classes.html#inheritance>: the next steps after this lesson, including a class that implements the iterator protocol of lesson 059 with `__iter__` and `__next__`.

**Unverified**

- Nothing in this lesson's added text rests on an unopened source. The original text links the 3.14 documentation; the Python installed for this layer is 3.13.5. Both original code blocks were run on 3.13.5 on 2026-12-08 and printed exactly the expected output shown under them, so the text was left as it is. The statement that PyTorch keeps its registries per instance and fills them in `__setattr__` rests on the PyTorch documentation quoted above and on runs here with torch 2.15.0 (the registries appear in `vars(model)`, and assigning a module before `Module.__init__` raises the error quoted); the PyTorch source code itself was not read for this lesson.

[Previous lesson](059_iterators_generators_and_batching.md) · [Next lesson](061_array_storage_shapes_strides_and_indexing.md) · [Course map](../../COURSE_MAP.md)
