> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/getting-started

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 1.1 Getting Started

Computer science is a broad academic discipline. The areas of globally distributed systems, theory, robotics, graphics, security, computer architecture, and dozens of emerging sub-fields all expand with new techniques and discoveries every year. The rapid progress of computer science has left few aspects of human life unaffected, and advances in artificial intelligence are increasing the rate of change. Commerce, communication, science, art, leisure, and politics have all become computational domains.

The vast impact of computer science is due in large part to an elegant and powerful set of fundamental ideas: all computing begins with representing information, specifying problem-solving logic to process it, and creating abstractions that manage the complexity of that logic. A programming language, which is one of humanity’s most clever and flexible inventions, is the medium by which these ideas are expressed. Understanding how computer programs are written and organized, as well as how computers run programs to carry out computational processes, provides the background needed to create new programs and expand the impact of computer science even further.

These fundamental ideas have long been taught using the classic textbook *Structure and Interpretation of Computer Programs* ([SICP](https://mitpress.mit.edu/sicp)) by Harold Abelson and Gerald Jay Sussman with Julie Sussman, first published in 1984. This text borrows heavily from that textbook, which the original authors have kindly licensed for adaptation and reuse.

This third edition of Composing Programs focuses on how to use artificial intelligence (AI) tools to write, extend, and understand computer programs. It requires no human skill at all to tell AI to write programs that have already been fully and precisely described. However, creating novel and useful programs requires someone to invent and describe them, which currently often requires the same thorough understanding of representation, logic, abstraction, and programming languages that are needed to write programs from scratch. Creating programs can be vastly more efficient now, since AI can generate or edit a large program based on only a short description, but the human expertise required to envisage a program’s design, describe it accurately, and improve upon the output of AI tools remains central to the process of creating programs. The right time to learn about effectively using AI to develop programs is just after developing that core understanding, which is why the topic comes at the end of this book.

<a id="programming-in-python"></a>
## Programming in Python[¶](3ed_getting-started.md#programming-in-python)

A language isn’t something you learn so much as something you join.

[Arika Okrent](https://arikaokrent.com/)

In this text, we will work primarily with the [Python](https://docs.python.org/3/) language.

Python is a widely used programming language that has recruited enthusiasts from many professions: web programmers, game engineers, scientists, academics, and even designers of new programming languages. When you learn Python, you join a million-person-strong community of developers. Developer communities are tremendously important institutions: members help each other solve problems, share their projects and experiences, and collectively develop software and tools. Dedicated members often achieve celebrity and widespread esteem for their contributions.

The Python language itself is the product of a [large volunteer community](https://www.python.org/psf/members/) that prides itself on the [diversity](https://python.org/community/diversity/) of its contributors. The language was conceived and first implemented by [Guido van Rossum](https://en.wikipedia.org/wiki/Guido_van_Rossum) in the late 1980’s. The first chapter of his [Python 3 Tutorial](https://docs.python.org/3/tutorial/appetite.html) explains why Python is so popular, among the many languages available today.

Python excels as an instructional language because, throughout its history, Python’s developers have emphasized the human interpretability of Python code, reinforced by the [Zen of Python](https://www.python.org/dev/peps/pep-0020/) guiding principles of beauty, simplicity, and readability. Python is particularly appropriate for this text because its broad set of features support a variety of different programming styles, which we will explore.

The best way to get started programming in Python is to interact with the interpreter directly. This section describes how to install Python 3 and the Visual Studio Code editor, then initiate an interactive session with the interpreter and start programming. All of this software is free and used regularly by millions of programmers.

<a id="installing-python-3"></a>
## Installing Python 3[¶](3ed_getting-started.md#installing-python-3)

Install Python using the official installer for your operating system. Always choose a version of Python labeled **stable** that begins with a 3, such as 3.14.7. The larger the version number, the better.

**Windows.** Download the *Windows installer (64-bit)* from the [Windows downloads page](https://www.python.org/downloads/windows/) and run it. On the first screen of the installer, check the box labeled **Add python.exe to PATH** before clicking *Install Now*.

**Mac.** Download the *macOS 64-bit universal2 installer* from the [macOS downloads page](https://www.python.org/downloads/macos/), open the downloaded `.pkg` file, and follow the instructions of the installer.

<a id="installing-and-configuring-visual-studio-code"></a>
## Installing and Configuring Visual Studio Code[¶](3ed_getting-started.md#installing-and-configuring-visual-studio-code)

Editors are applications used to write and edit programs. Visual Studio Code, commonly called VS Code, is the most popular editor globally.

Install Visual Studio Code using the official installer for your operating system, which is available from the [Visual Studio Code download page](https://code.visualstudio.com/download).

**Windows.** Download the *Windows x64 User Installer* and run it.

**Mac.** Download the *Mac Universal* archive, open the downloaded file, and drag the *Visual Studio Code* application into your *Applications* folder.

When you first open VS Code and are asked to log in to use GitHub Copilot AI features or anything else, you can just close the login window. There’s no need to log in to VS Code.

There are two more important steps once VS Code is installed and open. If you open any of the companion assignments to this edition of the textbook, such as a lab or homework or project from [cs61a.org](http://cs61a.org), then these steps should happen automatically. If instead you just want to write your own programs, then follow these two steps:

- Add support for Python by clicking the *Extensions* icon ![Extensions icon](../assets/textbook/08f1f2792e4b_vscode_extension-b455abf53a2e420a69f5880b8527244a.png) in the left sidebar, searching for `python`, and installing the extension called [Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python) published by Microsoft. It should be the top option and have a description that starts with, “Python language support.”

- Turn off GitHub Copilot by searching for `copilot` and clicking on the pre-installed “GitHub Copilot Chat” extension. Near the top of the page that opens describing the extension, click “Disable AI Features” and then close the extension page.

<a id="interactive-sessions"></a>
## Interactive Sessions[¶](3ed_getting-started.md#interactive-sessions)

In an interactive Python session, you type some Python *code* after the *prompt*, `>>>`. The Python *interpreter* reads and executes what you type, carrying out your various commands.

To start an interactive session within VS Code, first select `New Terminal` from the `Terminal` menu, then start the Python interpreter by typing either `py` (Windows) or `python3` (Mac/Linux).

If you see the Python prompt, `>>>`, then you have successfully started an interactive session. Try typing `2 + 2` and pressing enter (Windows) or return (Mac/Linux). You should see the answer 4.

```python
>>> 2 + 2
4
```

Within VS Code, the terminal running the Python interpreter should look something like this:

![](../assets/textbook/fc84edaa117e_vscode_terminal-2e93367caf448c4cf35756e669d6ba02.png)

**Tip.** Up and down arrows cycle through the history of Python code you’ve written.

<a id="errors"></a>
## Errors[¶](3ed_getting-started.md#errors)

Python awaits your commands. You are encouraged to experiment with the language. In the rest of this chapter, type in the expressions you read about and change them around to see what happens. However, be prepared for errors. While programming languages are powerful tools, they are also extremely rigid. Even the smallest spelling and formatting changes will cause unexpected output and errors.

Learning to interpret errors and diagnose the cause of unexpected errors is called *debugging*. Some guiding principles of debugging are:

- **Test incrementally**: Every well-written program is composed of small, modular components that can be tried individually. Instead of starting with a long and complicated expression, first try evaluating its parts to make sure you get the result you expect. This approach will help you identify problems early and gain confidence in your components.

- **Isolate errors**: An error in the output of a statement can typically be attributed to a particular place in the code. When trying to diagnose a problem, trace the error to the smallest fragment of code you can before trying to correct it.

- **Check your assumptions**: Interpreters do carry out your instructions to the letter --- no more and no less. Their output is unexpected when the behavior of some code does not match what the programmer believes (or assumes) that behavior to be. Know your assumptions, then focus your debugging effort on verifying that your assumptions actually hold.

- **Consult others**: You are not alone! If you don’t understand an error message, ask a friend, instructor, search engine, or AI tool. A lot of valuable programming knowledge is shared in the process of discussing programs.

Incremental testing, modular design, precise assumptions, and discussion are themes that persist throughout this text. Hopefully, they will also persist throughout your computer science career.

[Composing Programs

Composing Programs](https://www.composingprograms.com/3ed/)[Chapter 1: Functions

1.2 Elements of Programming](3ed_elements-of-programming.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/elements-of-programming

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 1.2 Elements of Programming

A programming language is more than just a means for instructing a computer to perform tasks. The language also provides us with ways to organize our descriptions of computational processes. Programs serve to communicate those ideas among the members of a programming community. The preface to the first edition of the original SICP book emphasized this point: “Programs must be written for people to read, and only incidentally for machines to execute.”

When we describe a language, we should pay particular attention to the means that the language provides for composing simple descriptions into more complex ones. Every powerful language has three such mechanisms:

- **primitive expressions and statements**, which represent the simplest building blocks that the language provides,

- **means of combination**, by which compound elements are built from simpler ones, and

- **means of abstraction**, by which compound elements can be named and manipulated as units.

Programming deals primarily with two kinds of things: functions and data. (Soon we will discover that they are really not so distinct.) Informally, data is information that we want to manipulate, and functions describe the steps in manipulating the data. Thus, any powerful programming language should be able to describe data and functions, as well as have some methods for combining and abstracting both functions and data.

<a id="expressions"></a>
## Expressions[¶](3ed_elements-of-programming.md#expressions)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/vguCdBIHQmI)

We’ll start simple and build up to more interesting examples soon.

A primitive expression doesn’t have any other expressions within it. One kind of primitive expression is a number. More precisely, the expression that you type consists of the digits that represent the number.

```python
>>> 42
42
```

Expressions representing numbers may be combined with mathematical operators to form a compound expression, which the interpreter will evaluate:

```python
>>> -1 - -1
0
>>> 1/2 + 1/4 + 1/8 + 1/16 + 1/32 + 1/64 + 1/128
0.9921875
```

Python includes many ways to form compound expressions. Rather than attempt to enumerate them all immediately, we will introduce new expression forms as we go, along with the language features that they support.

<a id="call-expressions"></a>
## Call Expressions[¶](3ed_elements-of-programming.md#call-expressions)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/2SopsFYlGr4)

The most important kind of compound expression is a *call expression*, which calls a function on some arguments. In mathematics, a function maps from input values to an output value. Similarly, in Python a function is applied to input values that are called its *arguments*, performs some computation, and finally *returns* an output value, often called its *return value*. For example, the `max` function maps its inputs to a single output, which is the largest of the inputs. A call expression has the same form as a function call in mathematics.

```python
>>> max(7.5, 9.5)
9.5
```

This call expression has subexpressions: the *operator* is an expression that precedes parentheses, which enclose a comma-delimited list of *operand* expressions. [[ 1 ]](3ed_elements-of-programming.md#fn-operator)

![](../assets/textbook/7f39f36ee358_call_expression-fe591b1ecbb2e8ce55e32c12f81387ae.png)

The operator evaluates to the *function* to be called. Each operand evaluates to one of the *arguments*. Then, the function is *applied* to its arguments.

The order of the arguments in a call expression matters. For instance, the function `pow` raises its first argument to the power of its second argument.

```python
>>> pow(100, 2)
10000
>>> pow(2, 100)
1267650600228229401496703205376
```

Function notation has three principal advantages over the mathematical convention of placing an operator such as `+` between two expressions, which is called *infix notation*. First, functions may take an arbitrary number of arguments, not just two:

```python
>>> max(1, -2, 3, -4)
3
```

Second, function notation supports *nested* expressions, where the elements are themselves compound expressions. Unlike operators such as `+` and `*` that have order-of-operations rules that must be memorized, the order of a nested call expression is explicit in its nested parentheses.

```python
>>> max(min(1, -2), min(pow(3, 5), -4))
-2
```

There is no limit (in principle) to the depth of such nesting and to the overall complexity of the expressions that the Python interpreter can evaluate. However, humans quickly get confused by deep nesting. An important role for you as a programmer is to structure expressions so that they remain interpretable by yourself, your programming partners, and other people who may read your expressions in the future.

Third, mathematical notation has a great variety of forms: multiplication appears between terms, exponents appear as superscripts, division as a horizontal bar, and a square root as a roof with slanted siding. Some of this notation is very hard to type! A convenient way to simplify all of this notation in a way that is easy to type is to express all operations as call expressions.

<a id="importing-library-functions"></a>
## Importing Library Functions[¶](3ed_elements-of-programming.md#importing-library-functions)

Python defines a very large number of functions but does not make all of their names available by default. Instead, it organizes built-in functions into modules, which together comprise the Python Standard Library. To use these elements, one imports them. For example, the `math` module provides a variety of familiar mathematical functions:

```python
>>> from math import sqrt
>>> sqrt(256)
16.0
```

and the `operator` module provides access to functions corresponding to infix operators:

```python
>>> from operator import add, sub, mul
>>> add(14, 28)
42
>>> sub(100, mul(7, add(8, 4)))
16
```

An `import` statement designates a module name (e.g., `operator` or `math`), and then lists the named attributes of that module to import (e.g., `sqrt`). Once a function is imported, it can be called multiple times.

There is no difference between using these `operator` functions (e.g., `add`) and the operator symbols themselves (e.g., `+`).

The [Python 3 Standard Library Docs](https://docs.python.org/3/library/index.html) list the functions defined by each module, such as the [math module](https://docs.python.org/3/library/math.html). However, this documentation is written for developers who know the whole language well. For now, you may find that experimenting with a function tells you more about its behavior than reading the documentation. As you become familiar with the Python language and vocabulary, this documentation will become a valuable reference source.

<a id="names-and-the-environment"></a>
## Names and the Environment[¶](3ed_elements-of-programming.md#names-and-the-environment)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/JinchX1Vn-I)

A core feature of a programming language is its ways of assigning names to values. If some value has been given a name, we say that the name *binds* to the value.

In Python, we can establish new bindings using an assignment statement, which contains a name to the left of `=` and a value to the right:

```python
>>> radius = 10
>>> radius
10
>>> 2 * radius
20
>>> radius
10
>>> diameter = 2 * radius
>>> diameter
20
```

Names are also bound via `import` statements.

```python
>>> from math import pi
>>> pi * 71 / 223
1.0002380197528042
```

The `=` symbol is called the *assignment* operator in Python (and many other languages). Assignment is our simplest means of *abstraction*, for it allows us to use simple names to refer to the results of compound expressions, such as the `diameter` computed above. In this way, complex programs are constructed by building, step by step, data of increasing complexity.

The possibility of binding names to values and later retrieving those values by name means that the interpreter must maintain some sort of memory that keeps track of the names, values, and bindings. This memory is called an *environment*.

Names can also be bound to functions. For instance, the name `max` is bound to the max function we have been using. Functions, unlike numbers, are tricky to render as text, so Python prints an identifying description instead, when asked to describe a function:

```python
>>> max
<built-in function max>
```

We can use assignment statements to give new names to existing functions.

```python
>>> f = max
>>> f
<built-in function max>
>>> f(2, 3, 4)
4
```

And successive assignment statements can rebind a name to a new value.

```python
>>> f = 2
>>> f
2
```

In Python, names are often called *variable names* or *variables* because they can be bound to different values in the course of executing a program. When a name is bound to a new value through assignment, it is no longer bound to any previous value. One can even bind built-in names to new values.

```python
>>> max = 5
>>> max
5
```

After assigning `max` to 5, the name `max` is no longer bound to a function, and so attempting to call `max(2, 3, 4)` will cause an error.

When executing an assignment statement, Python evaluates the expression to the right of `=` before changing the binding to the name on the left. Therefore, one can refer to a name in the right-side expression, even if it is the name to be bound by the assignment statement.

```python
>>> x = 2
>>> x = x + 1
>>> x
3
```

We can also assign multiple values to multiple names in a single statement, where names on the left of `=` and expressions on the right of `=` are separated by commas.

```python
>>> area, circumference = pi * radius * radius, 2 * pi * radius
>>> area
314.1592653589793
>>> circumference
62.83185307179586
```

Changing the value of one name does not affect other names. Below, even though the name `area` was bound to a value defined originally in terms of `radius`, the value of `area` has not changed. Updating the value of `area` requires another assignment statement.

```python
>>> radius = 11
>>> area
314.1592653589793
>>> area = pi * radius * radius
>>> area
380.1327110843649
```

With multiple assignment, *all* expressions to the right of `=` are evaluated before *any* names to the left are bound to those values. As a result of this rule, swapping the values bound to two names can be performed in a single statement.

```python
>>> x, y = 3, 4.5
>>> y, x = x, y
>>> x
4.5
>>> y
3
```

<a id="evaluating-nested-expressions"></a>
## Evaluating Nested Expressions[¶](3ed_elements-of-programming.md#evaluating-nested-expressions)

The process of evaluating expressions is itself a computational procedure that we can describe as a sequence of steps. For example, in evaluating nested call expressions, the interpreter is following this procedure:

- Evaluate the operator and operand subexpressions, then

- Apply the function that is the value of the operator subexpression to the arguments that are the values of the operand subexpressions.

Even this simple procedure illustrates some important points about processes in general. The first step dictates that in order to accomplish the evaluation process for a call expression we must first evaluate other expressions. Thus, the evaluation procedure is *recursive* in nature; that is, it includes, as one of its steps, the need to invoke the rule itself.

For example, evaluating

```python
>>> mul(add(2, mul(4, 6)), add(3, 5))
208
```

requires that this evaluation procedure be applied four times. If we draw each expression that we evaluate, we can visualize the hierarchical structure of this process.

![](../assets/textbook/0febc1e7ad9d_expression_tree-6f43c5d4168ec9877d178a618b36dbb8.png)

This illustration is called an *expression tree*. Each position within the tree is an expression paired with its value.

Evaluating the full expression at the top requires first evaluating the subexpressions below it. The bottom expressions are primitive expressions that evaluate to either functions or numbers. Viewing evaluation in terms of this tree, we can imagine that the values of the operands percolate upward, starting from the primitive expressions at the bottom and then combining at higher and higher levels.

Next, observe that the repeated application of the first step brings us to the point where we need to evaluate, not call expressions, but primitive expressions such as numerals (e.g., 2) and names (e.g., `add`). We take care of the primitive cases by stipulating that

- A numeral evaluates[[ 2 ]](3ed_elements-of-programming.md#fn-evaluates) to the number it names,

- A (variable) name evaluates to the value bound to that name in the current environment.

Notice the important role of an environment in determining the values of the symbols in expressions. In Python, it is meaningless to speak of the value of an expression such as

```python
>>> add(x, 1)
```

without specifying any information about the environment that would provide a value for the name `x` (or even for the name `add`). Environments provide the context in which evaluation takes place, which plays an important role in our understanding of program execution.

This evaluation procedure does not suffice to evaluate all Python code, only call expressions, numerals, and names. For instance, it does not handle assignment statements. Executing

```python
>>> x = 3
```

does not return a value nor apply a function to some arguments, since the purpose of assignment is instead to bind a name to a value. Statements are not evaluated but *executed*; they do not produce a value but instead make some change. Each type of expression or statement has its own evaluation or execution procedure.

<a id="pure-and-non-pure-functions"></a>
## Pure and Non-Pure Functions[¶](3ed_elements-of-programming.md#pure-and-non-pure-functions)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/jNYc5Gdwo3c)

Throughout this text, we will distinguish between two types of functions.

<a id="pure-functions"></a>
### Pure Functions[¶](3ed_elements-of-programming.md#pure-functions)

Pure functions have some input (their arguments) and return some output (the result of applying them), and that’s it. Pure functions may perform computation, but what makes them pure is that they don’t have any other impact on the program or computer besides providing their return value and always return the same value each time they are called on the same arguments.

The built-in function `abs`, which computes and returns the absolute value of its argument, is an example.

```python
>>> abs(-2)
2
```

It can be depicted as a small machine that takes input and produces output.

![](../assets/textbook/cf27eb232dae_function_abs-661ccdc94090afff3dce0e629b1b7703.png)

<a id="non-pure-functions"></a>
### Non-Pure Functions[¶](3ed_elements-of-programming.md#non-pure-functions)

In addition to returning a value, applying a non-pure function can generate *side effects*, which make some change to the state of the interpreter or computer. A common side effect is to generate output on the screen. The `print` function does this.

```python
>>> print(1, 2, 3)
1 2 3
```

While `print` and `abs` may appear to be similar in these examples, they work in fundamentally different ways. The value that `print` returns is always `None`, a special Python value that represents nothing. The interactive Python interpreter does not automatically print the value `None`. In the case of `print`, the function itself is printing output as a side effect of being called.

![](../assets/textbook/417bb044ea33_function_print-630e6193dbe739dd8b8848f76e346ee5.png)

Assigning the return value to a name shows the difference.

```python
>>> x = abs(-3)
>>> print(x)
3
>>> y = print(-3)
-3
>>> print(y)
None
```

Because `print` does not return its argument, the result of calling print can’t be used in some more complicated expression. For example, while `abs(-3) * 2` is 6 because `abs(-3)` *returns* 3, `print(-3) * 2` causes an error because `print(-3)` returns `None`, which can’t be multiplied by 2.

A nested expression of calls to `print` is an interesting case to study. Each call to `print` displays one line, and calling `print` on the return value of a call to `print` displays `None`.

```python
>>> print(print(1), print(2))
1
2
None None
```

If you find this output to be unexpected, draw an expression tree to clarify why evaluating this expression produces this peculiar output.

Pure functions are restricted in that they cannot have side effects or change behavior over time. Imposing these restrictions yields substantial benefits. First, pure functions can be composed reliably into compound call expressions. We have seen that functions such as `max`, `pow` and `sqrt` can be used effectively in nested expressions.

Pure functions have other advantages, such as making complex programs easier to understand and more predictable, as well as allowing multiple functions to be applied concurrently.

For these reasons, we concentrate heavily on creating and using pure functions in the remainder of this chapter. Non-pure functions will be discussed at length in Chapter 2.

Footnotes[¶](3ed_elements-of-programming.md#footnotes)

- The [official Python language reference](https://docs.python.org/3/reference/expressions.html#calls) uses different terminology to describe the parts of call expressions. Rather than *operator*, the expression before parentheses is called the *primary* (or sometimes just the *function*). Rather than *operand*, the expressions within parentheses are called *argument expressions*. This text uses the more classic *operator* and *operand* terms because they can help distinguish between expressions (which are code) and values (which are data).

[↩](3ed_elements-of-programming.md#fnref-LgM1M7RHHb)

- A pedantic note: when we say that some expression evaluates to a value, we actually mean that the Python interpreter evaluates that expression to that value. It is the interpreter that endows meaning to the programming language by running programs. Since the interpreter is a fixed program that always behaves consistently, it’s natural to talk about what expressions evaluate to what values in the context of Python programs.

[↩](3ed_elements-of-programming.md#fnref-ublNAqqzWZ)

[Chapter 1: Functions

1.1 Getting Started](3ed_getting-started.md)[Chapter 1: Functions

1.3 Defining New Functions](3ed_defining-new-functions.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/defining-new-functions

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 1.3 Defining New Functions

```python
from pytutor import env_diagram
```

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/j3uTRrPBrKk)

We have identified in Python some of the elements that must appear in any powerful programming language:

- Numbers and arithmetic are *primitive* built-in data values and functions or operators.

- Nested function application provides a means of *combining* operations.

- Binding names to values provides a limited means of *abstraction*.

Now we will learn about *function definitions*, a much more powerful abstraction technique by which a name can be bound to a compound operation, which can then be referred to as a unit.

We begin by examining how to express the idea of *squaring*. We might say, “To square something, multiply it by itself.” This is expressed in Python as

```python
>>> def square(x):
        return mul(x, x)
```

which defines a new function that has been given the name `square`. This user-defined function is not built into the interpreter. It represents the compound operation of multiplying something by itself. The `x` in this definition is called a *formal parameter*, which provides a name for the thing to be multiplied. The definition creates this user-defined function and binds it to the name `square`.

<a id="def-statements"></a>
## Def Statements[¶](3ed_defining-new-functions.md#def-statements)

Function definitions consist of a `def` statement that indicates a `<name>` and a comma-separated list of named `<formal parameters>`, then a `return` statement, called the function body, that specifies the `<return expression>` of the function, which is an expression to be evaluated whenever the function is applied:

```python
def <name>(<formal parameters>):
    return <return expression>
```

The second line *must* be indented --- most programmers use four spaces to indent. The return expression is not evaluated right away; it is stored as part of the newly defined function and evaluated only when the function is eventually applied.

Having defined `square`, we can apply it with a call expression:

```python
>>> square(21)
441
>>> square(add(2, 5))
49
>>> square(square(3))
81
```

We can also use `square` as a building block in defining other functions. For example, we can easily define a function `sum_squares` that, given any two numbers as arguments, returns the sum of their squares:

```python
>>> def sum_squares(x, y):
        return add(square(x), square(y))

>>> sum_squares(3, 4)
25
```

User-defined functions are used in exactly the same way as built-in functions. Indeed, one cannot tell from the definition of `sum_squares` whether `square` is built into the interpreter, imported from a module, or defined by the user.

Both `def` statements and assignment statements bind names to values, and any existing bindings are lost. For example, `g` below first refers to a function of no arguments, then a number, and then a different function of two arguments.

```python
>>> def g():
        return 1
>>> g()
1
>>> g = 2
>>> g
2
>>> def g(h, i):
        return h + i
>>> g(1, 2)
3
```

<a id="environments"></a>
## Environments[¶](3ed_defining-new-functions.md#environments)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/gyk0Qutui1s)

Our subset of Python is now complex enough that the meaning of programs is non-obvious. What if a formal parameter has the same name as a built-in function? Can two functions share names without confusion? To resolve such questions, we must describe environments in more detail.

An environment in which an expression is evaluated is a sequence of *frames*, depicted as boxes. Each frame contains *bindings*, each of which associates a name with its corresponding value. Within a frame, a name can only appear once. There is a single *global* frame. Assignment and import statements add entries to the first frame of the current environment. So far, our environment consists only of the global frame.

```python
env_diagram(r'''
from math import pi
tau = 2 * pi
''', cumulative=False)
```

Loading...

This *environment diagram* shows the bindings of the current environment, along with the values to which names are bound. The environment diagrams in this text are interactive: you can step through the lines of the small program on the left to see the state of the environment evolve on the right. You can also click on the “Edit code in Online Python Tutor” link to load the example into the [Online Python Tutor](https://composingprograms.com/tutor.html), a tool created by [Philip Guo](https://www.pgbovine.net/) for generating these environment diagrams. You are encouraged to create examples yourself and study the resulting environment diagrams.

Functions appear in environment diagrams as well. An `import` statement binds a name to a built-in function. A `def` statement binds a name to a user-defined function created by the definition. The resulting environment after importing `mul` and defining `square` appears below:

```python
env_diagram(r'''
from operator import mul
def square(x):
    return mul(x, x)
''', cumulative=False, labels=False)
```

Loading...

Each function is a line that starts with `func`, followed by the function name and formal parameters. Built-in functions such as `mul` do not have formal parameter names, and so `...` is always used instead.

The name of a function is repeated twice, once in the frame and again as part of the function itself. The name appearing in the function is called the *intrinsic name*. The name in a frame is a *bound name*. Two or more different bound names may refer to the same function, but that function itself has only one intrinsic name that never changes.

The names bound to functions in frames are the ones used during evaluation. The intrinsic name of a function does not play a role in evaluation. Step through the example below using the *Forward* button to see that once the name `max` is bound to the value 3, it can no longer be used as a function.

```python
env_diagram(r'''
f = max
max = 3
result = f(2, 3, 4)
max(1, 2)  # Causes an error
''', step=2, cumulative=False, labels=False)
```

Loading...

The error message `TypeError: 'int' object is not callable` is reporting that the name `max` (currently bound to the number 3) is an integer and not a function. Therefore, it cannot be used as the operator in a call expression.

**Function signatures.** Functions differ in the number of arguments that they are allowed to take. To track these requirements, we draw each function in a way that shows the function name and its formal parameters. The user-defined function `square` takes only `x`; providing more or fewer arguments will result in an error. A description of the formal parameters of a function is called the function’s signature.

The function `max` can take an arbitrary number of arguments. It is rendered as `max(...)`. Regardless of the number of arguments taken, all built-in functions will be rendered as `<name>(...)`, because these primitive functions were never explicitly defined.

<a id="calling-user-defined-functions"></a>
## Calling User-Defined Functions[¶](3ed_defining-new-functions.md#calling-user-defined-functions)

To evaluate a call expression whose operator names a user-defined function, the Python interpreter follows a computational process. As with any call expression, the interpreter evaluates the operator and operand expressions, and then applies the named function to the resulting arguments.

Applying a user-defined function introduces a second *local* frame, which is only accessible to that function. To apply a user-defined function to some arguments:

- Bind the arguments to the names of the function’s formal parameters in a new *local* frame.

- Execute the body of the function in the environment that starts with this frame.

The environment in which the body is evaluated consists of two frames: first the local frame that contains formal parameter bindings, then the global frame that contains everything else. Each instance of a function application has its own independent local frame.

To illustrate an example in detail, several steps of the environment diagram for the same example are depicted below. After executing the first import statement, only the name `mul` is bound in the global frame.

```python
env_diagram(r'''
from operator import mul
def square(x):
    return mul(x, x)
square(-2)
''', step=1, cumulative=True, labels=False)
```

Loading...

First, the definition statement for the function `square` is executed. Notice that the entire `def` statement is processed in a single step. The body of a function is not executed until the function is called (not when it is defined).

```python
env_diagram(r'''
from operator import mul
def square(x):
    return mul(x, x)
square(-2)
''', step=2, cumulative=True, labels=False)
```

Loading...

Next, the `square` function is called with the argument `-2`, and so a new frame is created with the formal parameter `x` bound to the value `-2`.

```python
env_diagram(r'''
from operator import mul
def square(x):
    return mul(x, x)
square(-2)
''', step=3, cumulative=True, labels=False)
```

Loading...

Then, the name `x` is looked up in the current environment, which consists of the two frames shown. In both occurrences, `x` evaluates to `-2`, and so the `square` function returns 4.

```python
env_diagram(r'''
from operator import mul
def square(x):
    return mul(x, x)
square(-2)
''', step=4, cumulative=True, labels=False)
```

Loading...

The “Return value” in the `square()` frame is not a name binding; instead it indicates the value returned by the function call that created the frame.

Even in this simple example, two different environments are used. The top-level expression `square(-2)` is evaluated in the global environment, while the return expression `mul(x, x)` is evaluated in the environment created by calling `square`. Both `x` and `mul` are bound in this environment, but in different frames.

The order of frames in an environment affects the value returned by looking up a name in an expression. We stated previously that a name is evaluated to the value associated with that name in the current environment. We can now be more precise:

**Name evaluation.** A name evaluates to the value bound to that name in the earliest frame of the current environment in which that name is found. (Here, “earliest” refers to the order in which frames are inspected, starting with the local frame for the function being called.)

The purpose of having multiple frames is to allow the same name to have different meanings in different contexts. Natural languages such as English also have this property: the word “president” refers to different people when used to refer to the President of the United States on an American news broadcast, which is a broad global context shared by millions of viewers and when used to refer to the president of a student group during a meeting of the members of that group, which is a much more local context. Within the student group meeting, the more locally relevant meaning of “president” is used rather than the more global context.

This approach to name evaluation means that a name used within the body of a function (the indented code of the `def` statement) will prioritize formal parameters and assignment statements within the function over global names. If the same name is used in both the local and global frame, we say that the local name *shadows* the global name.

Our conceptual framework of environments, names, and functions constitutes a *model of evaluation*, which precisely and correctly describes how the interpreter evaluates call expressions. It is called a model because it leaves out some details, such as how the computer’s memory is organized. Those details turn out to be important for speed optimization, but not for understanding the behavior of a program.

<a id="example-calling-a-user-defined-function"></a>
## Example: Calling a User-Defined Function[¶](3ed_defining-new-functions.md#example-calling-a-user-defined-function)

Let us again consider our two simple function definitions and illustrate the process that evaluates a call expression for a user-defined function.

```python
env_diagram(r'''
from operator import add, mul
def square(x):
    return mul(x, x)

def sum_squares(x, y):
    return add(square(x), square(y))

result = sum_squares(5, 12)
''', step=3, cumulative=True, labels=False)
```

Loading...

Python first evaluates the name `sum_squares`, which is bound to a user-defined function in the global frame. The primitive numeric expressions 5 and 12 evaluate to the numbers they represent.

Next, Python applies `sum_squares`, which introduces a local frame that binds x to 5 and y to 12.

```python
env_diagram(r'''
from operator import add, mul
def square(x):
    return mul(x, x)

def sum_squares(x, y):
    return add(square(x), square(y))

result = sum_squares(5, 12)
''', step=4, cumulative=True, labels=False)
```

Loading...

The body of `sum_squares` contains this call expression:

```python
add       (  square(x)  ,  square(y)  )
________     _________     _________
operator     operand 0     operand 1
```

All three subexpressions are evaluated in the current environment, which begins with the frame labeled `sum_squares()`. The operator subexpression `add` is a name found in the global frame, bound to the built-in function for addition. The two operand subexpressions must be evaluated in turn, before addition is applied. Both operands are evaluated in the current environment beginning with the frame labeled `sum_squares`.

In `operand 0`, `square` names a user-defined function in the global frame, while `x` names the number 5 in the local frame. Python applies `square` to 5 by introducing yet another local frame that binds x to 5.

```python
env_diagram(r'''
from operator import add, mul
def square(x):
    return mul(x, x)

def sum_squares(x, y):
    return add(square(x), square(y))

result = sum_squares(5, 12)
''', step=5, cumulative=True, labels=False)
```

Loading...

Using this environment, the expression `mul(x, x)` evaluates to 25.

Our evaluation procedure now turns to `operand 1`, for which `y` names the number 12. Python evaluates the body of `square` again, this time introducing yet another local frame that binds `x` to 12. Hence, `operand 1` evaluates to 144.

```python
env_diagram(r'''
from operator import add, mul
def square(x):
    return mul(x, x)

def sum_squares(x, y):
    return add(square(x), square(y))

result = sum_squares(5, 12)
''', step=8, cumulative=True, labels=False)
```

Loading...

Finally, applying addition to the arguments 25 and 144 yields a final return value for `sum_squares`: 169.

```python
env_diagram(r'''
from operator import add, mul
def square(x):
    return mul(x, x)

def sum_squares(x, y):
    return add(square(x), square(y))

result = sum_squares(5, 12)
''', cumulative=True, labels=False)
```

Loading...

This example illustrates many of the fundamental ideas we have developed so far. Names are bound to values, which are distributed across many independent local frames, along with a single global frame that contains shared names. A new local frame is introduced every time a function is called, even if the same function is called twice.

All of this machinery exists to ensure that names resolve to the correct values at the correct times during program execution. This example illustrates why our model requires the complexity that we have introduced. All three local frames contain a binding for the name `x`, but that name is bound to different values in different frames. Local frames keep these names separate.

<a id="local-names"></a>
## Local Names[¶](3ed_defining-new-functions.md#local-names)

One detail of a function’s implementation that should not affect the function’s behavior is the implementer’s choice of names for the function’s formal parameters. Thus, the following functions should provide the same behavior:

```python
>>> def square(x):
        return mul(x, x)
>>> def square(y):
        return mul(y, y)
```

This principle -- that the meaning of a function should be independent of the parameter names chosen by its author -- has important consequences, such as the fact that the parameter names of a function only refer to their arguments within the body of the function. They are *local* to the function.

If the parameters were not local to the bodies of their respective functions, then the parameter `x` in `square` could be confused with the parameter `x` in `sum_squares`. Critically, this is not the case: the bindings for `x` in different local frames are unrelated. The language is designed to ensure this independence.

We say that the *scope* of a local name is limited to the body of the user-defined function that defines it. When a name is no longer accessible, it is out of scope. This scoping behavior isn’t a new fact about our model; it is a consequence of the way environments work.

How do scope and environments relate? Scope is about the code: it describes where in the code a name can be used. For example, a function’s parameter names can be used in the function’s body, but not outside of it. Environments are about evaluating code: they keep track of the bindings between names and values as a program runs. Scope and environments are related because the rules by which different environments are created and used ensure that the names which are in scope are always in the current environment, and the names which are out of scope are not.

<a id="choosing-names"></a>
## Choosing Names[¶](3ed_defining-new-functions.md#choosing-names)

The interchangeability of names does not imply that formal parameter names do not matter at all. On the contrary, well-chosen function and parameter names are essential for the human interpretability of function definitions!

The following guidelines are adapted from the [style guide for Python code](https://www.python.org/dev/peps/pep-0008), which serves as a guide for all (non-rebellious) Python programmers. A shared set of conventions smooths communication among members of a developer community. As a side effect of following these conventions, you will find that your code becomes more internally consistent.

- Function names are lowercase, with words separated by underscores. Descriptive names are encouraged.

- Function names typically evoke operations applied to arguments by the interpreter (e.g., `print`, `add`, `square`) or the name of the quantity that results (e.g., `max`, `abs`, `sum`).

- Parameter names are lowercase, with words separated by underscores. Single-word names are preferred.

- Parameter names should evoke the role of the parameter in the function, not just the kind of argument that is allowed.

- Single letter parameter names are acceptable when their role is obvious, but avoid “l” (lowercase ell), “O” (capital oh), or “I” (capital i) to avoid confusion with numerals.

There are many exceptions to these guidelines, even in the Python standard library. Like the vocabulary of the English language, Python has inherited words from a variety of contributors, and the result is not always consistent.

<a id="functions-as-abstractions"></a>
## Functions as Abstractions[¶](3ed_defining-new-functions.md#functions-as-abstractions)

Though it is very simple, `sum_squares` exemplifies the most powerful property of user-defined functions. The function `sum_squares` is defined in terms of the function `square`, but relies only on the relationship that `square` defines between its input arguments and its output values, not how it works.

We can write `sum_squares` without concerning ourselves with *how* to square a number. The details of how the square is computed can be ignored when reading the body of `sum_squares`. Indeed, as far as `sum_squares` is concerned, `square` is not a particular function body, but rather an abstraction of a function, a so-called functional abstraction. It could square by multiplying or by repeatedly adding or first multiplying then adding. Any function that computes the square is equally good.

Thus, considering only the values they return, the following two functions for squaring a number should be indistinguishable. Each takes a numerical argument and produces the square of that number as the value.

```python
>>> def square(x):
        return mul(x, x)
>>> def square(x):
        return mul(x, x-1) + x
```

In other words, a function definition gives a name to some relationship between inputs and outputs, but abstracts away the details. The users of the function may not have written the function themselves and might not even know how it works. A programmer should not need to know how the function is implemented in order to use it. The Python Library has this property. Many developers use the functions defined there, but few ever inspect their implementation. That’s abstraction at work.

**Aspects of a functional abstraction.** To master the use of a functional abstraction, it is often useful to consider its three core attributes. The *domain* of a function is the set of arguments it can take. The *range* of a function is the set of values it can return. The *intent* or *behavior* of a function is the relationship it computes between inputs and output (as well as any side effects it might generate). Understanding functional abstractions via their domain, range, and intent is critical to using them correctly in a complex program.

For example, any `square` function that we use to implement `sum_squares` should have these attributes:

- The *domain* is any single real number.

- The *range* is any non-negative real number.

- The *intent* is that the output is the square of the input.

These attributes do not specify how the intent is carried out; that detail is abstracted away.

<a id="operators"></a>
## Operators[¶](3ed_defining-new-functions.md#operators)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/gDsdcF1bpBs)

Mathematical operators (such as `+` and `-`) provided our first example of a method of combination, but we have yet to define an evaluation procedure for expressions that contain these operators.

Python expressions with infix operators each have their own evaluation procedures, but you can often think of them as short-hand for call expressions. When you see

```python
>>> 2 + 3
5
```

simply consider it to be short-hand for

```python
>>> add(2, 3)
5
```

Infix notation can be nested, just like call expressions. Python applies the normal mathematical rules of operator precedence, which dictate how to interpret a compound expression with multiple operators.

```python
>>> 2 + 3 * 4 + 5
19
```

evaluates to the same result as

```python
>>> add(add(2, mul(3, 4)), 5)
19
```

The nesting in the call expression is more explicit than the operator version, but also harder to read. Python also allows subexpression grouping with parentheses, to override the normal precedence rules or make the nested structure of an expression more explicit.

```python
>>> (2 + 3) * (4 + 5)
45
```

evaluates to the same result as

```python
>>> mul(add(2, 3), add(4, 5))
45
```

When it comes to division, Python provides two infix operators: `/` and `//`. The former is normal division, so that it results in a *floating point*, or decimal value, even if the divisor evenly divides the dividend:

```python
>>> 5 / 4
1.25
>>> 8 / 4
2.0
```

The `//` operator, on the other hand, rounds the result down to an integer:

```python
>>> 5 // 4
1
>>> -5 // 4
-2
```

These two operators are shorthand for the `truediv` and `floordiv` functions.

```python
>>> from operator import truediv, floordiv
>>> truediv(5, 4)
1.25
>>> floordiv(5, 4)
1
```

You should feel free to use infix operators and parentheses in your programs. Idiomatic Python prefers operators over call expressions for simple mathematical operations.

[Chapter 1: Functions

1.2 Elements of Programming](3ed_elements-of-programming.md)[Chapter 1: Functions

1.4 Designing Functions](3ed_designing-functions.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/designing-functions

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 1.4 Designing Functions

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/FzbVzGnVBB4)

Functions are an essential ingredient of all programs, large and small, and serve as our primary medium to express computational processes in a programming language. So far, we have discussed the formal properties of functions and how they are applied. We now turn to the topic of what makes a good function. Fundamentally, the qualities of good functions all reinforce the idea that functions are abstractions.

- Each function should have exactly one job. That job should be identifiable with a short name and characterizable in a single line of text. Functions that perform multiple jobs in sequence should be divided into multiple functions.

- *Don’t repeat yourself* is a central tenet of software engineering. The so-called DRY principle states that multiple fragments of code should not describe redundant logic. Instead, that logic should be implemented once, given a name, and applied multiple times. If you find yourself copying and pasting a block of code, you have probably found an opportunity for functional abstraction.

- Functions should be defined generally. Squaring is not in the Python Library precisely because it is a special case of the `pow` function, which raises numbers to arbitrary powers.

These guidelines improve the readability of code, reduce the number of errors, and often minimize the total amount of code written. Decomposing a complex task into concise functions is a skill that takes experience to master. Fortunately, Python provides several features to support your efforts.

<a id="documentation"></a>
## Documentation[¶](3ed_designing-functions.md#documentation)

A function definition will often include documentation describing the function, called a *docstring*, which must be indented along with the function body. Docstrings are conventionally triple quoted. The first line describes the job of the function in one line. The following lines can describe arguments and clarify the behavior of the function:

```python
>>> def pressure(v, t, n):
        """Compute the pressure in pascals of an ideal gas.

        Applies the ideal gas law: https://en.wikipedia.org/wiki/Ideal_gas_law

        v -- volume of gas, in cubic meters
        t -- absolute temperature in degrees kelvin
        n -- particles of gas
        """
        k = 1.38e-23  # Boltzmann's constant
        return n * k * t / v
```

When you call `help` with the name of a function as an argument, you see its docstring (type `q` to quit Python help).

```python
>>> help(pressure)
```

When writing Python programs, include docstrings for all but the simplest functions. Remember, code is written only once, but often read many times. The Python docs include [docstring guidelines](https://www.python.org/dev/peps/pep-0257/) that maintain consistency across different Python projects.

**Comments.** Comments in Python can be attached to the end of a line following the `#` symbol. For example, the comment `Boltzmann's constant` above describes `k`. These comments don’t ever appear in Python’s `help`, and they are ignored by the interpreter. They exist for humans alone.

<a id="default-argument-values"></a>
## Default Argument Values[¶](3ed_designing-functions.md#default-argument-values)

A consequence of defining general functions is the introduction of additional arguments. Functions with many arguments can be awkward to call and difficult to read.

In Python, we can provide default values for the arguments of a function. When calling that function, arguments with default values are optional. If they are not provided, then the default value is bound to the formal parameter name instead. For instance, if an application commonly computes pressure for one mole of particles, this value can be provided as a default:

```python
>>> def pressure(v, t, n=6.022e23):
        """Compute the pressure in pascals of an ideal gas.

        v -- volume of gas, in cubic meters
        t -- absolute temperature in degrees kelvin
        n -- particles of gas (default: one mole)
        """
        k = 1.38e-23  # Boltzmann's constant
        return n * k * t / v
```

The `=` symbol means two different things in this example, depending on the context in which it is used. In the `def` statement header, `=` does not perform assignment, but instead indicates a default value to use when the `pressure` function is called. By contrast, the assignment statement to `k` in the body of the function binds the name `k` to an approximation of Boltzmann’s constant.

```python
>>> pressure(1, 273.15)
2269.974834
>>> pressure(1, 273.15, 3 * 6.022e23)
6809.924502
```

The `pressure` function is defined to take three arguments, but only two are provided in the first call expression above. In this case, the value for `n` is taken from the `def` statement default. If a third argument is provided, the default is ignored.

As a guideline, most data values used in a function’s body should be expressed as default values to named arguments, so that they are easy to inspect and can be changed by the function caller. Some values that never change, such as the fundamental constant `k`, can be bound in the function body or in the global frame.

[Chapter 1: Functions

1.3 Defining New Functions](3ed_defining-new-functions.md)[Chapter 1: Functions

1.5 Control](3ed_control.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/control

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 1.5 Control

```python
from pytutor import env_diagram
from operator import mul
```

The expressive power of the functions that we can define at this point is very limited because we have not introduced a way to make comparisons and to perform different operations depending on the result of a comparison. *Control statements* give us this ability. They are statements that control the flow of a program’s execution based on the results of logical comparisons.

Control statements differ from the expressions that we have studied so far. They don’t have a value like an expression does. Instead, executing a control statement determines what the interpreter should do next.

<a id="statements"></a>
## Statements[¶](3ed_control.md#statements)

We have seen three kinds of statements already: assignment, `def`, and `return` statements. These lines of Python code are not themselves expressions, although they all contain expressions as components.

Rather than being evaluated, statements are *executed*. Each statement describes some change to the interpreter state, and executing a statement applies that change. As we have seen for `return` and assignment statements, executing statements can involve evaluating subexpressions contained within them.

The body of a function is a sequence of statements. In Python, an expression can be written on a line by itself, in which case it is treated as a statement and called an *expression statement*. The value of such an expression is discarded.

For example, leaving out the `return` keyword in the example below makes `mul(x, x)` an expression statement, and so `x` is multiplied by itself, but the result is discarded rather than returned.

```python
>>> def square(x):
        mul(x, x) # Watch out! This call doesn't return a value.

>>> print(square(3))
None
>>> y = square(4)
>>> print(y)
None
```

In order to do something with the value of an expression, it must be part of some larger statement, such as an assignment or return statement.

```python
>>> def square(x):
        return mul(x, x)

>>> print(square(3))
9
>>> y = square(4)
>>> print(y)
16
```

Sometimes it does make sense to have a function whose body is an expression, when a non-pure function like `print` is called. However, displaying a value with `print` does not return it, and so that value is not available to be assigned or otherwise combined further.

```python
>>> def print_square(x):
        print(mul(x, x))
>>> print_square(3)
9
>>> y = print_square(4)
16
>>> print(y)
None
```

The Python interpreter’s job is to execute programs, which are sequences of statements. However, much of the interesting work of computation comes from evaluating expressions. Statements control which expressions are evaluated in a program, what environments they are evaluated in, and what happens to their results.

<a id="compound-statements"></a>
## Compound Statements[¶](3ed_control.md#compound-statements)

A simple statement is a single line that doesn’t end in a colon. A compound statement is so called because it is composed of other statements (both simple and compound). Compound statements typically span multiple lines and start with a one-line header ending in a colon, which identifies the type of statement. Together, a header and an indented suite of statements is called a clause. A compound statement consists of one or more clauses:

```python
<header>:
    <statement>
    <statement>
    ...
<separating header>:
    <statement>
    <statement>
    ...
...
```

We can understand the statements we have already introduced in these terms.

- Expression statements, return statements, and assignment statements are simple statements.

- A `def` statement is a compound statement. The suite that follows the `def` header defines the function body.

Specialized evaluation rules for each kind of header dictate when and if the statements in its suite are executed. We say that the header controls its suite. For example, in the case of `def` statements, we saw that the return expression is not evaluated immediately, but instead stored for later use when the defined function is eventually called.

We can also understand multi-line programs now.

- To execute a sequence of statements, execute the first statement. If that statement does not redirect control, then proceed to execute the rest of the sequence of statements, if any remain.

This definition exposes the essential structure of a recursively defined *sequence*: a sequence can be decomposed into its first item and the rest of its items. The *rest* of a sequence of statements is itself a sequence of statements! Thus, we can recursively apply this execution rule.

The important consequence of this rule is that statements are executed in order, but later statements may never be reached if control is redirected.

**Practical guidance.** When indenting a suite, all lines must be indented the same amount and in the same way (use spaces, not tabs). Any variation in indentation will cause an error.

<a id="local-assignment"></a>
## Local Assignment[¶](3ed_control.md#local-assignment)

Originally, we stated that the body of a user-defined function consisted only of a `return` statement with a single return expression. In fact, functions can define a sequence of operations that extends beyond a single expression.

Whenever a user-defined function is applied, the sequence of clauses in the suite of its definition is executed in an environment starting with a local frame that is created by calling that function. A `return` statement redirects control: the process of function application ends whenever the first `return` statement is executed, and the value of the `return` expression is the returned value of the function being applied.

Assignment statements can appear within a function body. For instance, this function returns the absolute difference between two quantities as a percentage of the first, using a two-step calculation:

```python
env_diagram(r'''
def percent_difference(x, y):
    difference = abs(x-y)
    return 100 * difference / x
result = percent_difference(40, 50)
''', cumulative=True, labels=False)
```

Loading...

The effect of an assignment statement is to bind a name to a value in the first frame of the current environment. As a consequence, assignment statements within a function body cannot affect the global frame. The fact that functions can only manipulate their local frame greatly simplifies programming. Pure functions interact only via the values they take and return, rather than affecting the behavior of other functions.

Of course, the `percent_difference` function could be written as a single expression, as shown below, but the return expression is more complex.

```python
>>> def percent_difference(x, y):
        return 100 * abs(x-y) / x
>>> percent_difference(40, 50)
25.0
```

So far, local assignment hasn’t increased the expressive power of our function definitions. It will do so when combined with other control statements. It can still be useful on its own to clarify the meaning of complex expressions by assigning names to intermediate quantities.

<a id="conditional-statements"></a>
## Conditional Statements[¶](3ed_control.md#conditional-statements)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/dijoBZH44kU)

Python has a built-in function for computing absolute values.

```python
>>> abs(-2)
2
```

We would like to be able to implement such a function ourselves, but doing so requires a comparison and a choice. We would like to express that if `x` is negative, `abs(x)` returns `-x`. Furthermore, if `x` is 0, `abs(x)` returns 0. Otherwise, `x` is positive and so `abs(x)` returns `x`. In Python, we can express this choice with a conditional statement.

```python
env_diagram(r'''
def absolute_value(x):
    """Compute abs(x)."""
    if x < 0:
        return -x
    elif x == 0:
        return 0
    else:
        return x

result = absolute_value(-2)
''', cumulative=True, labels=False)
```

Loading...

A conditional statement in Python consists of a series of headers and suites: a required `if` clause, an optional sequence of `elif` clauses, and finally an optional `else` clause:

```python
if <expression>:
    <suite>
elif <expression>:
    <suite>
else:
    <suite>
```

When executing a conditional statement, each clause is considered in order. The computational process of executing a conditional clause follows.

- Evaluate the header’s expression.

- If it is a true value, execute the suite. Then, skip over all subsequent clauses in the conditional statement.

If the `else` clause is reached (which only happens if all `if` and `elif` expressions evaluate to false values), its suite is executed.

<a id="boolean-values-and-operators"></a>
### Boolean Values and Operators[¶](3ed_control.md#boolean-values-and-operators)

**Boolean contexts.** Above, the execution procedures mention “a false value” and “a true value.” The expressions inside the header statements of conditional blocks are said to be in *boolean contexts*: their truth values matter to control flow, but otherwise their values are not assigned or returned. Python includes several false values, including 0, `None`, and the *boolean* value `False`. All other numbers are true values. In Chapter 2, we will see that every built-in kind of data in Python has both true and false values.

**Boolean values.** Python has two boolean values, called `True` and `False`. Boolean values represent truth values in logical expressions. The built-in comparison operations, `>, <, >=, <=, ==, !=`, return these values.

```python
>>> 4 < 2
False
>>> 5 >= 5
True
```

This second example reads “5 is greater than or equal to 5”, and corresponds to the function `ge` in the `operator` module.

```python
>>> 0 == -0
True
```

This final example reads “0 equals -0”, and corresponds to `eq` in the `operator` module. Notice that Python distinguishes assignment (`=`) from equality comparison (`==`), a convention shared across many programming languages.

**Boolean operators.** Three basic logical operators are also built into Python:

```python
>>> True and False
False
>>> True or False
True
>>> not False
True
```

Logical expressions have corresponding evaluation procedures. These procedures exploit the fact that the truth value of a logical expression can sometimes be determined without evaluating all of its subexpressions, a feature called *short-circuiting*.

To evaluate the expression `<left> and <right>`:

- Evaluate the subexpression `<left>`.

- If the result is a false value `v`, then the expression evaluates to `v`.

- Otherwise, the expression evaluates to the value of the subexpression `<right>`.

To evaluate the expression `<left> or <right>`:

- Evaluate the subexpression `<left>`.

- If the result is a true value `v`, then the expression evaluates to `v`.

- Otherwise, the expression evaluates to the value of the subexpression `<right>`.

To evaluate the expression `not <exp>`:

- Evaluate `<exp>`; the value is `True` if the result is a false value, and `False` otherwise.

These values, rules, and operators provide us with a way to combine the results of comparisons. Functions that perform comparisons and return boolean values typically begin with `is`, not followed by an underscore (e.g., `isfinite`, `isdigit`, `isinstance`, etc.).

<a id="iteration"></a>
## Iteration[¶](3ed_control.md#iteration)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/x23Rw591l-s)

In addition to selecting which statements to execute, control statements are used to express repetition. If each line of code we wrote were only executed once, programming would be a very unproductive exercise. Only through repeated execution of statements do we unlock the full potential of computers. We have already seen one form of repetition: a function can be applied many times, although it is only defined once. Iterative control structures are another mechanism for executing the same statements many times.

Consider the sequence of Fibonacci numbers, in which each number is the sum of the preceding two:

```python
0, 1, 1, 2, 3, 5, 8, 13, 21, ...
```

Each value is constructed by repeatedly applying the sum-previous-two rule. The zeroth and first are fixed to 0 and 1, so that 1 is the second item. For instance, the eighth Fibonacci number is 21.

We can use a `while` statement to compute the `n`th Fibonacci number. We need to track which value we’ve reached (`k`), along with the kth value (`curr`) and its predecessor (`pred`). Step through this function and observe how the Fibonacci numbers evolve one by one, bound to `curr`.

```python
env_diagram(r'''
def fib(n):
    """Compute the nth Fibonacci number, for n >= 1."""
    pred, curr = 0, 1   # Fibonacci numbers 0 and 1
    k = 1               # Which Fib number is curr?
    while k < n:
        pred, curr = curr, pred + curr
        k = k + 1
    return curr

result = fib(8)
''', step=1, cumulative=False, labels=False)
```

Loading...

Remember that commas separate multiple names and values in an assignment statement. The line:

```python
pred, curr = curr, pred + curr
```

has the effect of rebinding the name `pred` to the value of `curr`, and simultaneously rebinding `curr` to the value of `pred + curr`. All of the expressions to the right of `=` are evaluated before any rebinding takes place.

This order of events -- evaluating everything on the right of `=` before updating any bindings on the left -- is essential for correctness of this function.

A `while` clause contains a header expression followed by a suite:

```python
while <expression>:
    <suite>
```

To execute a `while` clause:

- Evaluate the header’s expression.

- If it is a true value, execute the suite, then return to step 1.

In step 2, the entire suite of the `while` clause is executed before the header expression is evaluated again.

In order to prevent the suite of a `while` clause from being executed indefinitely, the suite should always change some binding in each pass.

A `while` statement that does not terminate is called an infinite loop. Press `<Control>-C` to force Python to stop looping.

<a id="testing"></a>
## Testing[¶](3ed_control.md#testing)

*Testing* a function is the act of verifying that the function’s behavior matches expectations. Our language of functions is now sufficiently complex that we need to start testing our implementations.

A *test* is a mechanism for systematically performing this verification. Tests typically take the form of another function that contains one or more sample calls to the function being tested. The returned value is then verified against an expected result. Unlike most functions, which are meant to be general, tests involve selecting and validating calls with specific argument values. Tests also serve as documentation: they demonstrate how to call a function and what argument values are appropriate.

<a id="assertions"></a>
### Assertions[¶](3ed_control.md#assertions)

Programmers use `assert` statements to verify expectations, such as the output of a function being tested. An `assert` statement has an expression in a boolean context, followed by a quoted line of text (single or double quotes are both fine, but be consistent) that will be displayed if the expression evaluates to a false value.

```python
>>> assert fib(8) == 21, 'The 8th Fibonacci number should be 21'
```

When the expression being asserted evaluates to a true value, executing an assert statement has no effect. When it is a false value, `assert` causes an error that halts execution.

A test function for `fib` should test several arguments, including extreme values of `n`.

```python
>>> def fib_test():
        assert fib(1) == 1, 'The 1st Fibonacci number should be 1'
        assert fib(3) == 2, 'The 3rd Fibonacci number should be 2'
        assert fib(50) == 12586269025, 'Error at the 50th Fibonacci number'
```

When writing Python in files, rather than directly into the interpreter, tests are typically written in the same file or a neighboring file with the suffix `_test.py`.

<a id="doctests"></a>
### Doctests[¶](3ed_control.md#doctests)

Python provides a convenient method for placing simple tests directly in the docstring of a function. The first line of a docstring should contain a one-line description of the function, followed by a blank line. A detailed description of arguments and behavior may follow. In addition, the docstring may include a sample interactive session that calls the function:

```python
>>> def sum_naturals(n):
        """Return the sum of the first n natural numbers.

        >>> sum_naturals(10)
        55
        >>> sum_naturals(100)
        5050
        """
        total, k = 0, 1
        while k <= n:
            total = total + k
            k = k + 1
        return total
```

Then, the interaction can be verified via the [doctest module](https://docs.python.org/py3k/library/doctest.html).

```python
>>> from doctest import testmod
>>> testmod()
TestResults(failed=0, attempted=2)
```

To verify the doctest interactions for only a single function, we use a `doctest` function called `run_docstring_examples`. This function is (unfortunately) a bit complicated to call. Its first argument is the function to test. The second should always be the result of the expression `globals()`, a built-in function that returns the global environment. The third argument is `True` to indicate that we would like “verbose” output: a catalog of all tests run.

```python
>>> from doctest import run_docstring_examples
>>> run_docstring_examples(sum_naturals, globals(), True)
Finding tests in NoName
Trying:
    sum_naturals(10)
Expecting:
    55
ok
Trying:
    sum_naturals(100)
Expecting:
    5050
ok
```

When the return value of a function does not match the expected result, the `run_docstring_examples` function will report this problem as a test failure.

When writing Python in files, all doctests in a file can be run by starting Python with the doctest command line option:

```python
python3 -m doctest <python_source_file>
```

The key to effective testing is to write (and run) tests immediately after implementing new functions. It is even good practice to write some tests before you implement, in order to have some example inputs and outputs in your mind. A test that applies a single function is called a *unit test*. Exhaustive unit testing is a hallmark of good program design.

[Chapter 1: Functions

1.4 Designing Functions](3ed_designing-functions.md)[Chapter 1: Functions

1.6 Higher-Order Functions](3ed_higher-order-functions.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/higher-order-functions

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 1.6 Higher-Order Functions

```python
from pytutor import env_diagram
```

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/UlXvz-34Me0)

We have seen that functions describe compound operations independent of the particular values of their arguments. That is, in `square`,

```python
>>> def square(x):
        return x * x
```

we are not talking about the square of a particular number, but rather about a method for obtaining the square of any number. Of course, we could get along without ever defining this function, by always writing expressions such as

```python
>>> 3 * 3
9
>>> 5 * 5
25
```

and never mentioning `square` explicitly. This practice would suffice for simple computations such as `square`, but would become arduous for more complex examples such as `abs` or `fib`. In general, lacking function definition would put us at the disadvantage of forcing us to work always at the level of the particular operations that happen to be primitives in the language (multiplication, in this case) rather than in terms of functional abstractions. Our programs would be able to compute squares, but our language would lack the ability to express the concept of squaring.

One of the things we should demand from a powerful programming language is the ability to build abstractions by assigning names to common patterns and then to work in terms of the names directly. Functions provide this ability. As we will see in the following examples, there are common programming patterns that recur in code, but are used with a number of different functions. These patterns can also be abstracted, by giving them names.

To express certain general patterns as named concepts, we will need to construct functions that can accept other functions as arguments or return functions as values. Functions that manipulate functions are called higher-order functions. This section shows how higher-order functions can serve as powerful abstraction mechanisms, vastly increasing the expressive power of our language.

<a id="functions-as-arguments"></a>
## Functions as Arguments[¶](3ed_higher-order-functions.md#functions-as-arguments)

Consider the following three functions, which all compute summations. The first, `sum_naturals`, computes the sum of natural numbers up to `n`:

```python
>>> def sum_naturals(n):
        total, k = 0, 1
        while k <= n:
            total = total + k
            k = k + 1
        return total

>>> sum_naturals(100)
5050
```

The second, `sum_cubes`, computes the sum of the cubes of natural numbers up to `n`.

```python
>>> def sum_cubes(n):
        total, k = 0, 1
        while k <= n:
            total = total + k * k * k
            k = k + 1
        return total

>>> sum_cubes(100)
25502500
```

The third, `pi_sum`, computes the sum of terms in the series

81⋅3+85⋅7+89⋅11+…\frac{8}{1 \cdot 3} + \frac{8}{5 \cdot 7} + \frac{8}{9 \cdot 11} + \dots1⋅38​+5⋅78​+9⋅118​+…

[( 1 )](3ed_higher-order-functions.md#HMKGKTTOmh)

which converges to π\piπ (very slowly).

```python
>>> def pi_sum(n):
        total, k = 0, 1
        while k <= n:
            total = total + 8 / ((4*k-3) * (4*k-1))
            k = k + 1
        return total

>>> pi_sum(100)
3.1365926848388144
```

These three functions clearly share a common underlying pattern. They are for the most part identical, differing only in name and the expression involving `k` used to compute the term to be added. We could generate each of the functions by filling in slots in the same template:

```python
def <name>(n):
    total, k = 0, 1
    while k <= n:
        total = total + <term>(k)
        k = k + 1
    return total
```

The presence of such a common pattern is strong evidence that there is a useful abstraction waiting to be brought to the surface. Each of these functions is a summation of terms. As program designers, we would like our language to be powerful enough so that we can write a function that expresses the concept of summation itself rather than only functions that compute particular sums. We can do so readily in Python by taking the common template shown above and transforming the “slots” into formal parameters:

In the example below, `summation` takes as its two arguments the upper bound `n` together with the function `term` that computes the kth term. We can use `summation` just as we would any function, and it expresses summations succinctly. Take the time to step through this example, and notice how binding `cube` to the local name `term` ensures that the result `1*1*1 + 2*2*2 + 3*3*3 = 36` is computed correctly. In this example, frames which are no longer needed are removed to save space.

```python
env_diagram(r'''
def summation(n, term):
    total, k = 0, 1
    while k <= n:
        total = total + term(k)
        k = k + 1
    return total

def cube(x):
    return x*x*x

def sum_cubes(n):
    return summation(n, cube)

result = sum_cubes(3)
''', step=3, cumulative=False, labels=False)
```

Loading...

Using an `identity` function that returns its argument, we can also sum natural numbers using exactly the same `summation` function.

```python
>>> def summation(n, term):
        total, k = 0, 1
        while k <= n:
            total = total + term(k)
            k = k + 1
        return total

>>> def identity(x):
        return x

>>> def sum_naturals(n):
        return summation(n, identity)

>>> sum_naturals(10)
55
```

The `summation` function can also be called directly, without defining another function for a specific sequence.

```python
>>> summation(10, square)
385
```

We can define `pi_sum` using our `summation` abstraction by defining a function `pi_term` to compute each term. We pass the argument `1e6`, a shorthand for `1 * 10^6 = 1000000`, to generate a close approximation to pi.

```python
>>> def pi_term(x):
        return 8 / ((4*x-3) * (4*x-1))

>>> def pi_sum(n):
        return summation(n, pi_term)

>>> pi_sum(1e6)
3.141592153589902
```

<a id="functions-as-general-methods"></a>
## Functions as General Methods[¶](3ed_higher-order-functions.md#functions-as-general-methods)

We introduced user-defined functions as a mechanism for abstracting patterns of numerical operations so as to make them independent of the particular numbers involved. With higher-order functions, we begin to see a more powerful kind of abstraction: some functions express general methods of computation, independent of the particular functions they call.

Despite this conceptual extension of what a function means, our environment model of how to evaluate a call expression extends gracefully to the case of higher-order functions, without change. When a user-defined function is applied to some arguments, the formal parameters are bound to the values of those arguments (which may be functions) in a new local frame.

Consider the following example, which implements a general method for iterative improvement and uses it to compute the [golden ratio](https://www.geom.uiuc.edu/~demo5337/s97b/art.htm). The golden ratio, often called “phi” or ϕ\phiϕ, is a number near 1.6 that appears frequently in nature, art, and architecture. It’s the number that’s exactly one more than its reciprocal: ϕ=1+1ϕ\phi = 1 + \frac{1}{\phi}ϕ=1+ϕ1​.

An iterative improvement algorithm begins with a `guess` of a solution to an equation. It repeatedly applies an `update` function to improve that guess, and applies a `close` comparison to check whether the current `guess` is “close enough” to be considered correct.

```python
>>> def improve(update, close, guess=1):
        while not close(guess):
            guess = update(guess)
        return guess
```

This `improve` function is a general expression of repetitive refinement. It doesn’t specify what problem is being solved: those details are left to the `update` and `close` functions passed in as arguments.

Among the well-known properties of the golden ratio are that it can be computed by repeatedly summing the inverse of any positive number with 1, and that it is one less than its square. We can express these properties as functions to be used with `improve`.

```python
>>> def golden_update(guess):
        return 1/guess + 1

>>> def square_close_to_successor(guess):
        return approx_eq(guess * guess, guess + 1)
```

Above, we introduce a call to `approx_eq` that is meant to return `True` if its arguments are approximately equal to each other. To implement `approx_eq`, we can compare the absolute value of the difference between two numbers to a small tolerance value.

```python
>>> def approx_eq(x, y, tolerance=1e-15):
        return abs(x - y) < tolerance
```

Calling `improve` with the arguments `golden_update` and `square_close_to_successor` will compute a finite approximation to the golden ratio.

```python
>>> improve(golden_update, square_close_to_successor)
1.6180339887498951
```

By tracing through the steps of evaluation, we can see how this result is computed. First, a local frame for `improve` is constructed with bindings for `update`, `close`, and `guess`. In the body of `improve`, the name `close` is bound to `square_close_to_successor`, which is called on the initial value of `guess`. Trace through the rest of the steps to see the computational process that evolves to compute the golden ratio.

```python
env_diagram(r'''
def improve(update, close, guess=1):
    while not close(guess):
        guess = update(guess)
    return guess

def golden_update(guess):
    return 1/guess + 1

def square_close_to_successor(guess):
    return approx_eq(guess * guess,
                     guess + 1)

def approx_eq(x, y, tolerance=1e-3):
    return abs(x - y) < tolerance

phi = improve(golden_update,
              square_close_to_successor)
''', step=6, cumulative=False, labels=False)
```

Loading...

This example illustrates two related big ideas in computer science. First, naming and functions allow us to abstract away a vast amount of complexity. While each function definition has been trivial, the computational process set in motion by our evaluation procedure is quite intricate. Second, it is only by virtue of the fact that we have an extremely general evaluation procedure for the Python language that small components can be composed into complex processes. Understanding the procedure of interpreting programs allows us to validate and inspect the process we have created.

As always, our new general method `improve` needs a test to check its correctness. The golden ratio can provide such a test, because it also has an exact closed-form solution, which we can compare to this iterative result.

```python
>>> from math import sqrt
>>> phi = 1/2 + sqrt(5)/2
>>> def improve_test():
        approx_phi = improve(golden_update, square_close_to_successor)
        assert approx_eq(phi, approx_phi), 'phi differs from its approximation'

>>> improve_test()
```

For this test, no news is good news: `improve_test` returns `None` after its `assert` statement is executed successfully.

<a id="defining-functions-iii-nested-definitions"></a>
## Defining Functions III: Nested Definitions[¶](3ed_higher-order-functions.md#defining-functions-iii-nested-definitions)

The above examples demonstrate how the ability to pass functions as arguments significantly enhances the expressive power of our programming language. Each general concept or equation maps onto its own short function. One negative consequence of this approach is that the global frame becomes cluttered with names of small functions, which must all be unique. Another problem is that we are constrained by particular function signatures: the `update` argument to `improve` must take exactly one argument. Nested function definitions address both of these problems, but require us to enrich our environment model.

Let’s consider a new problem: computing the square root of a number. In programming languages, “square root” is often abbreviated as `sqrt`. Repeated application of the following update converges to the square root of `a`:

```python
>>> def average(x, y):
        return (x + y)/2

>>> def sqrt_update(x, a):
        return average(x, a/x)
```

This two-argument update function is incompatible with `improve` (it takes two arguments, not one), and it provides only a single update, while we really care about taking square roots by repeated updates. The solution to both of these issues is to place function definitions inside the body of other definitions.

```python
>>> def sqrt(a):
        def sqrt_update(x):
            return average(x, a/x)
        def sqrt_close(x):
            return approx_eq(x * x, a)
        return improve(sqrt_update, sqrt_close)
```

Like local assignment, local `def` statements only affect the current local frame. These functions are only in scope while `sqrt` is being evaluated. Consistent with our evaluation procedure, these local `def` statements don’t even get evaluated until `sqrt` is called.

<a id="lexical-scope"></a>
### Lexical Scope[¶](3ed_higher-order-functions.md#lexical-scope)

Locally defined functions also have access to the name bindings in the scope in which they are defined. In this example, `sqrt_update` refers to the name `a`, which is a formal parameter of its enclosing function `sqrt`. This discipline of sharing names among nested definitions is called *lexical scoping*. Critically, the inner functions have access to the names in the environment where they are defined (not where they are called).

We require two extensions to our environment model to enable lexical scoping.

- Each user-defined function has a parent environment: the environment in which it was defined.

- When a user-defined function is called, its local frame’s parent is that parent environment.

Previous to `sqrt`, all functions were defined in the global environment, and so they all had the same parent: global. By contrast, when Python evaluates the first two clauses of `sqrt`, it creates functions that are associated with a local environment. In the call

```python
>>> sqrt(256)
16.0
```

the environment first adds a local frame for `sqrt` and evaluates the `def` statements for `sqrt_update` and `sqrt_close`.

```python
env_diagram(r'''
def average(x, y):
    return (x + y)/2

def improve(update, close, guess=1):
    while not close(guess):
        guess = update(guess)
    return guess

def approx_eq(x, y, tolerance=1e-3):
    return abs(x - y) < tolerance

def sqrt(a):
    def sqrt_update(x):
        return average(x, a/x)
    def sqrt_close(x):
        return approx_eq(x * x, a)
    return improve(sqrt_update, sqrt_close)

result = sqrt(256)
''', step=7, cumulative=False)
```

Loading...

Function values each have a new annotation that we will include in environment diagrams from now on, a *parent*. The parent of a function value is the first frame of the environment in which that function was defined. Functions without parent annotations were defined in the global environment. When a user-defined function is called, the frame created has the same parent as that function.

Subsequently, the name `sqrt_update` resolves to this newly defined function, which is passed as an argument to `improve`. Within the body of `improve`, we must apply our `update` function (bound to `sqrt_update`) to the initial guess `x` of 1. This final application creates an environment for `sqrt_update` that begins with a local frame containing only `x`, but with the parent frame `sqrt` still containing a binding for `a`.

```python
env_diagram(r'''
def average(x, y):
    return (x + y)/2

def improve(update, close, guess=1):
    while not close(guess):
        guess = update(guess)
    return guess

def approx_eq(x, y, tolerance=1e-3):
    return abs(x - y) < tolerance

def sqrt(a):
    def sqrt_update(x):
        return average(x, a/x)
    def sqrt_close(x):
        return approx_eq(x * x, a)
    return improve(sqrt_update, sqrt_close)

result = sqrt(256)
''', step=14, cumulative=False)
```

Loading...

The most critical part of this evaluation procedure is the transfer of the parent for `sqrt_update` to the frame created by calling `sqrt_update`. This frame is also annotated with `[parent=f1]`.

**Extended environments.** An environment can consist of an arbitrarily long chain of frames, which always concludes with the global frame. Previous to this `sqrt` example, environments had at most two frames: a local frame and the global frame. By calling functions that were defined within other functions, via nested `def` statements, we can create longer chains. The environment for this call to `sqrt_update` consists of three frames: the local `sqrt_update` frame, the `sqrt` frame in which `sqrt_update` was defined (labeled `f1`), and the global frame.

The return expression in the body of `sqrt_update` can resolve a value for `a` by following this chain of frames. Looking up a name finds the first value bound to that name in the current environment. Python checks first in the `sqrt_update` frame -- no `a` exists. Python checks next in the parent frame, `f1`, and finds a binding for `a` to 256.

Hence, we realize two key advantages of lexical scoping in Python.

- The names of a local function do not interfere with names external to the function in which it is defined, because the local function name will be bound in the current local environment in which it was defined, rather than the global environment.

- A local function can access the environment of the enclosing function, because the body of the local function is evaluated in an environment that extends the evaluation environment in which it was defined.

The `sqrt_update` function carries with it some data: the value for `a` referenced in the environment in which it was defined. Because they “enclose” information in this way, locally defined functions are often called *closures*.

<a id="functions-as-returned-values"></a>
## Functions as Returned Values[¶](3ed_higher-order-functions.md#functions-as-returned-values)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/Q9ztlG4ezVs)

We can achieve even more expressive power in our programs by creating functions whose returned values are themselves functions. An important feature of lexically scoped programming languages is that locally defined functions maintain their parent environment when they are returned. The following example illustrates the utility of this feature.

Once many simple functions are defined, function *composition* is a natural method of combination to include in our programming language. That is, given two functions `f(x)` and `g(x)`, we might want to define `h(x) = f(g(x))`. We can define function composition using our existing tools:

```python
>>> def compose1(f, g):
        def h(x):
            return f(g(x))
        return h
```

The environment diagram for this example shows how the names `f` and `g` are resolved correctly, even in the presence of conflicting names.

```python
env_diagram(r'''
def square(x):
    return x * x

def successor(x):
    return x + 1

def compose1(f, g):
    def h(x):
        return f(g(x))
    return h

def f(x):
    """Never called."""
    return -x

square_successor = compose1(square, successor)
result = square_successor(12)
''', cumulative=True)
```

Loading...

The 1 in `compose1` is meant to signify that the composed functions all take a single argument. This naming convention is not enforced by the interpreter; the 1 is just part of the function name.

At this point, we begin to observe the benefits of our effort to define precisely the environment model of computation. No modification to our environment model is required to explain our ability to return functions in this way.

<a id="example-newtons-method"></a>
## Example: Newton’s Method[¶](3ed_higher-order-functions.md#example-newtons-method)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/zJlcbEOw1VU)

This extended example shows how function return values and local definitions can work together to express general ideas concisely. We will implement an algorithm that is used broadly in machine learning, scientific computing, hardware design, and optimization.

Newton’s method is a classic iterative approach to finding the arguments of a mathematical function that yield a return value of 0. These values are called the *zeros* of the function. Finding a zero of a function is often equivalent to solving some other problem of interest, such as computing a square root.

A motivating comment before we proceed: it is easy to take for granted the fact that we know how to compute square roots. Not just Python, but your phone, web browser, or pocket calculator can do so for you. However, part of learning computer science is understanding how quantities like these can be computed, and the general approach presented here is applicable to solving a large class of equations beyond those built into Python.

Newton’s method is an iterative improvement algorithm: it improves a guess of the zero for any function that is *differentiable*, which means that it can be approximated by a straight line at any point. Newton’s method follows these linear approximations to find function zeros.

Imagine a line through the point (x,f(x))(x, f(x))(x,f(x)) that has the same slope as the curve for function f(x)f(x)f(x) at that point. Such a line is called the *tangent*, and its slope is called the *derivative* of fff at xxx.

This line’s slope is the ratio of the change in function value to the change in function argument. Hence, translating xxx by f(x)f(x)f(x) divided by the slope will give the argument value at which this tangent line touches 0.

![](../assets/textbook/fa95223db2d5_newton-7b3d00ede048705436b0d5208ef25bc3.png)

A `newton_update` expresses the computational process of following this tangent line to 0, for a function `f` and its derivative `df`.

```python
>>> def newton_update(f, df):
        def update(x):
            return x - f(x) / df(x)
        return update
```

Finally, we can define the `find_zero` function in terms of `newton_update`, our `improve` algorithm, and a comparison to see if f(x)f(x)f(x) is near 0.

```python
>>> def find_zero(f, df):
        def near_zero(x):
            return approx_eq(f(x), 0)
        return improve(newton_update(f, df), near_zero)
```

<a id="computing-roots"></a>
### Computing Roots[¶](3ed_higher-order-functions.md#computing-roots)

Using Newton’s method, we can compute roots of arbitrary degree nnn. The degree nnn root of aaa is xxx such that x⋅x⋅x…x=ax \cdot x \cdot x \dots x = ax⋅x⋅x…x=a with xxx repeated nnn times. For example,

- The square (second) root of 64 is 8, because 8⋅8=648 \cdot 8 = 648⋅8=64.

- The cube (third) root of 64 is 4, because 4⋅4⋅4=644 \cdot 4 \cdot 4 = 644⋅4⋅4=64.

- The sixth root of 64 is 2, because 2⋅2⋅2⋅2⋅2⋅2=642 \cdot 2 \cdot 2 \cdot 2 \cdot 2 \cdot 2 = 642⋅2⋅2⋅2⋅2⋅2=64.

We can compute roots using Newton’s method with the following observations:

- The square root of 64 (written 64\sqrt{64}64​) is the value xxx such that x2−64=0x^2 - 64 = 0x2−64=0

- More generally, the degree nnn root of aaa (written an\sqrt[n]{a}na​) is the value xxx such that xn−a=0x^n - a = 0xn−a=0

If we can find a zero of this last equation, then we can compute degree nnn roots. By plotting the curves for nnn equal to 2, 3, and 6 and aaa equal to 64, we can visualize this relationship.

![](../assets/textbook/ef3493716526_curves-7baa1d15589266c83dd9cb9f45535393.png)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/71Vp90zsSds)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/OtNBPOKpB30)

We first implement `square_root_newton` by defining `f` and its derivative `df`. We use from calculus the fact that the derivative of f(x)=x2−af(x) = x^2 - af(x)=x2−a is the linear function df(x)=2xdf(x) = 2xdf(x)=2x.

```python
>>> def square_root_newton(a):
        def f(x):
            return x * x - a
        def df(x):
            return 2 * x
        return find_zero(f, df)

>>> square_root_newton(64)
8.0
```

Generalizing to roots of arbitrary degree nnn, we compute f(x)=xn−af(x) = x^n - af(x)=xn−a and its derivative df(x)=n⋅xn−1df(x) = n \cdot x^{n-1}df(x)=n⋅xn−1.

```python
>>> def power(x, n):
        """Return x * x * x * ... * x for x repeated n times."""
        product, k = 1, 0
        while k < n:
            product, k = product * x, k + 1
        return product

>>> def nth_root_of_a(n, a):
        def f(x):
            return power(x, n) - a
        def df(x):
            return n * power(x, n-1)
        return find_zero(f, df)

>>> nth_root_of_a(2, 64)
8.0
>>> nth_root_of_a(3, 64)
4.0
>>> nth_root_of_a(6, 64)
2.0
```

The approximation error in all of these computations can be reduced by changing the `tolerance` in `approx_eq` to a smaller number.

As you experiment with Newton’s method, be aware that it will not always converge. The initial guess of `improve` must be sufficiently close to the zero, and various conditions about the function must be met. Despite this shortcoming, Newton’s method is a powerful general computational method for solving differentiable equations. Very fast algorithms for logarithms and large integer division employ variants of the technique in modern computers.

<a id="currying"></a>
## Currying[¶](3ed_higher-order-functions.md#currying)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/6HMa5hfhRVc)

We can use higher-order functions to convert a function that takes multiple arguments into a chain of functions that each take a single argument. More specifically, given a function `f(x, y)`, we can define a function `g` such that `g(x)(y)` is equivalent to `f(x, y)`. Here, `g` is a higher-order function that takes in a single argument `x` and returns another function that takes in a single argument `y`. This transformation is called *currying*.

As an example, we can define a curried version of the `pow` function:

```python
>>> def curried_pow(x):
        def h(y):
            return pow(x, y)
        return h

>>> curried_pow(2)(3)
8
```

Some programming languages, such as Haskell, only allow functions that take a single argument, so the programmer must curry all multi-argument procedures. In more general languages such as Python, currying is useful when we require a function that takes in only a single argument. For example, the *map* pattern applies a single-argument function to a sequence of values. In later chapters, we will see more general examples of the map pattern, but for now, we can implement the pattern in a function:

```python
>>> def map_to_range(start, end, f):
        while start < end:
            print(f(start))
            start = start + 1
```

We can use `map_to_range` and `curried_pow` to compute the first ten powers of two, rather than specifically writing a function to do so:

```python
>>> map_to_range(0, 10, curried_pow(2))
1
2
4
8
16
32
64
128
256
512
```

We can similarly use the same two functions to compute powers of other numbers. Currying allows us to do so without writing a specific function for each number whose powers we wish to compute.

In the above examples, we manually performed the currying transformation on the `pow` function to obtain `curried_pow`. Instead, we can define functions to automate currying, as well as the inverse *uncurrying* transformation:

```python
>>> def curry2(f):
        """Return a curried version of the given two-argument function."""
        def g(x):
            def h(y):
                return f(x, y)
            return h
        return g

>>> def uncurry2(g):
        """Return a two-argument version of the given curried function."""
        def f(x, y):
            return g(x)(y)
        return f

>>> pow_curried = curry2(pow)
>>> pow_curried(2)(5)
32
>>> map_to_range(0, 10, pow_curried(2))
1
2
4
8
16
32
64
128
256
512
```

The `curry2` function takes in a two-argument function `f` and returns a single-argument function `g`. When `g` is applied to an argument `x`, it returns a single-argument function `h`. When `h` is applied to `y`, it calls `f(x, y)`. Thus, `curry2(f)(x)(y)` is equivalent to `f(x, y)`. The `uncurry2` function reverses the currying transformation, so that `uncurry2(curry2(f))` is equivalent to `f`.

```python
>>> uncurry2(pow_curried)(2, 5)
32
```

<a id="lambda-expressions"></a>
## Lambda Expressions[¶](3ed_higher-order-functions.md#lambda-expressions)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/vCeNq_P3akI)

So far, each time we have wanted to define a new function, we needed to give it a name. But for other types of expressions, we don’t need to associate intermediate values with a name. That is, we can compute `a*b + c*d` without having to name the subexpressions `a*b` or `c*d`, or the full expression. In Python, we can create function values on the fly using `lambda` expressions, which evaluate to unnamed functions. A lambda expression evaluates to a function that has a single return expression as its body. Assignment and control statements are not allowed.

```python
>>> def compose1(f, g):
        return lambda x: f(g(x))
```

We can understand the structure of a `lambda` expression by constructing a corresponding English sentence:

```python
lambda            x            :          f(g(x))
"A function that    takes x    and returns     f(g(x))"
```

The result of a lambda expression is called a lambda function. It has no intrinsic name (and so Python prints `<lambda>` for the name), but otherwise it behaves like any other function.

```python
>>> s = lambda x: x * x
>>> s
<function <lambda> at 0xf3f490>
>>> s(12)
144
```

In an environment diagram, the result of a lambda expression is a function as well, named with the Greek letter λ (lambda). Our compose example can be expressed quite compactly with lambda expressions.

```python
env_diagram(r'''
def compose1(f, g):
    return lambda x: f(g(x))

f = compose1(lambda x: x * x,
             lambda y: y + 1)
result = f(12)
''', cumulative=True)
```

Loading...

Some programmers find using unnamed functions from lambda expressions to be shorter and more direct. However, compound `lambda` expressions are notoriously illegible, despite their brevity. The following definition is correct, but many programmers have trouble understanding it quickly.

```python
>>> compose1 = lambda f,g: lambda x: f(g(x))
```

In general, Python style prefers explicit `def` statements to lambda expressions, but allows them in cases where a simple function is needed as an argument or return value.

Such stylistic rules are merely guidelines; you can program any way you wish. However, as you write programs, think about the audience of people who might read your program one day. When you can make your program easier to understand, you do those people a favor.

The term *lambda* is a historical accident resulting from the incompatibility of written mathematical notation and the constraints of early type-setting systems.

It may seem perverse to use lambda to introduce a procedure/function. The notation goes back to Alonzo Church, who in the 1930’s started with a “hat” symbol; he wrote the square function as “ŷ . y × y”. But frustrated typographers moved the hat to the left of the parameter and changed it to a capital lambda: “Λy . y × y”; from there the capital lambda was changed to lowercase, and now we see “λy . y × y” in math books and `(lambda (y) (* y y))` in Lisp.

Peter Norvig ([norvig.com/lispy2.html](http://norvig.com/lispy2.html))

Despite their unusual etymology, `lambda` expressions and the corresponding formal language for function application, the *lambda calculus*, are fundamental computer science concepts shared far beyond the Python programming community. We will revisit this topic when we study the design of interpreters in Chapter 3.

<a id="abstractions-and-first-class-functions"></a>
## Abstractions and First-Class Functions[¶](3ed_higher-order-functions.md#abstractions-and-first-class-functions)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/bi_2gAetCiI)

We began this section with the observation that user-defined functions are a crucial abstraction mechanism, because they permit us to express general methods of computing as explicit elements in our programming language. Now we’ve seen how higher-order functions permit us to manipulate these general methods to create further abstractions.

As programmers, we should be alert to opportunities to identify the underlying abstractions in our programs, build upon them, and generalize them to create more powerful abstractions. This is not to say that one should always write programs in the most abstract way possible; expert programmers know how to choose the level of abstraction appropriate to their task. But it is important to be able to think in terms of these abstractions, so that we can be ready to apply them in new contexts. The significance of higher-order functions is that they enable us to represent these abstractions explicitly as elements in our programming language, so that they can be handled just like other computational elements.

In general, programming languages impose restrictions on the ways in which computational elements can be manipulated. Elements with the fewest restrictions are said to have first-class status. Some of the “rights and privileges” of first-class elements are:

- They may be bound to names.

- They may be passed as arguments to functions.

- They may be returned as the results of functions.

- They may be included in data structures.

Python awards functions full first-class status, and the resulting gain in expressive power is enormous.

<a id="function-decorators"></a>
## Function Decorators[¶](3ed_higher-order-functions.md#function-decorators)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/th_SlHfhlBo)

Python provides special syntax to apply higher-order functions as part of executing a `def` statement, called a decorator. Perhaps the most common example is a trace.

```python
>>> def trace(fn):
        def wrapped(x):
            print('-> ', fn, '(', x, ')')
            return fn(x)
        return wrapped

>>> @trace
    def triple(x):
        return 3 * x

>>> triple(12)
->  <function triple at 0x102a39848> ( 12 )
36
```

In this example, a higher-order function `trace` is defined, which returns a function that precedes a call to its argument with a `print` statement that outputs the argument. The `def` statement for `triple` has an annotation, `@trace`, which affects the execution rule for `def`. As usual, the function `triple` is created. However, the name `triple` is not bound to this function. Instead, the name `triple` is bound to the returned function value of calling `trace` on the newly defined `triple` function. In code, this decorator is equivalent to:

```python
>>> def triple(x):
        return 3 * x

>>> triple = trace(triple)
```

In the projects associated with this text, decorators are used for tracing, as well as selecting which functions to call when a program is run from the command line.

**Extra for experts.** The decorator symbol `@` may also be followed by a call expression. The expression following `@` is evaluated first (just as the name `trace` was evaluated above), the `def` statement second, and finally the result of evaluating the decorator expression is applied to the newly defined function, and the result is bound to the name in the `def` statement.

[Chapter 1: Functions

1.5 Control](3ed_control.md)[Chapter 1: Functions

1.7 Recursive Functions](3ed_recursive-functions.md)


---

> [from docs] Verbatim source prose; Markdown formatting conversion. Source: https://www.composingprograms.com/3ed/recursive-functions

[Content License: Creative Commons Attribution Non Commercial Share Alike 4.0 International (CC-BY-NC-SA-4.0)Credit must be given to the creatorOnly noncommercial uses of the work are permittedAdaptations must be shared under the same terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<a id="skip-to-frontmatter"></a>
# 1.7 Recursive Functions

```python
from pytutor import env_diagram
```

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/B2_8t2jyvX0)

A function is called *recursive* if the body of the function calls the function itself, either directly or indirectly. That is, the process of executing the body of a recursive function may in turn require applying that function again. Recursive functions do not use any special syntax in Python, but they do require some effort to understand and create.

We’ll begin with an example problem: write a function that sums the digits of a natural number. When designing recursive functions, we look for ways in which a problem can be broken down into simpler problems. In this case, the operators `%` and `//` can be used to separate a number into two parts: its last digit and all but its last digit.

```python
>>> 18117 % 10
7
>>> 18117 // 10
1811
```

The sum of the digits of 18117 is `1+8+1+1+7 = 18`. Just as we can separate the number, we can separate this sum into the last digit, 7, and the sum of all but the last digit, `1+8+1+1 = 11`. This separation gives us an algorithm: to sum the digits of a number `n`, add its last digit `n % 10` to the sum of the digits of `n // 10`. There’s one special case: if a number has only one digit, then the sum of its digits is itself. This algorithm can be implemented as a recursive function.

```python
>>> def sum_digits(n):
        """Return the sum of the digits of positive integer n."""
        if n < 10:
            return n
        else:
            all_but_last, last = n // 10, n % 10
            return sum_digits(all_but_last) + last
```

This definition of `sum_digits` is both complete and correct, even though the `sum_digits` function is called within its own body. The problem of summing the digits of a number is broken down into two steps: summing all but the last digit, then adding the last digit. Both of these steps are simpler than the original problem. The function is recursive because the first step is the same kind of problem as the original problem. That is, `sum_digits` is exactly the function we need in order to implement `sum_digits`.

```python
>>> sum_digits(9)
9
>>> sum_digits(18117)
18
>>> sum_digits(9437184)
36
>>> sum_digits(11408855402054064613470328848384)
126
```

We can understand precisely how this recursive function applies successfully using our environment model of computation. No new rules are required.

```python
env_diagram(r'''
def sum_digits(n):
    if n < 10:
        return n
    else:
        all_but_last, last = n // 10, n % 10
        return sum_digits(all_but_last) + last

sum_digits(738)
''', cumulative=True)
```

Loading...

When the `def` statement is executed, the name `sum_digits` is bound to a new function, but the body of that function is not yet executed. Therefore, the circular nature of `sum_digits` is not a problem yet. Then, `sum_digits` is called on 738:

- A local frame for `sum_digits` with `n` bound to 738 is created, and the body of `sum_digits` is executed in the environment that starts with that frame.

- Since 738 is not less than 10, the assignment statement on line 5 is executed, splitting 738 into 73 and 8.

- In the following return statement, `sum_digits` is called on 73, the value of `all_but_last` in the current environment.

- Another local frame for `sum_digits` is created, this time with `n` bound to 73. The body of `sum_digits` is again executed in the new environment that starts with this frame.

- Since 73 is also not less than 10, 73 is split into 7 and 3 and `sum_digits` is called on 7, the value of `all_but_last` evaluated in this frame.

- A third local frame for `sum_digits` is created, with `n` bound to 7.

- In the environment starting with this frame, it is true that `n < 10`, and therefore 7 is returned.

- In the second local frame, this return value 7 is summed with 3, the value of `last`, to return 10.

- In the first local frame, this return value 10 is summed with 8, the value of `last`, to return 18.

This recursive function applies correctly, despite its circular character, because it is applied twice, but with a different argument each time. Moreover, the second application was a simpler instance of the digit summing problem than the first. Generate the environment diagram for the call `sum_digits(18117)` to see that each successive call to `sum_digits` takes a smaller argument than the last, until eventually a single-digit input is reached.

This example also illustrates how functions with simple bodies can evolve complex computational processes by using recursion.

<a id="the-anatomy-of-recursive-functions"></a>
## The Anatomy of Recursive Functions[¶](3ed_recursive-functions.md#the-anatomy-of-recursive-functions)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/8G7a8ANMwzQ)

A common pattern can be found in the body of many recursive functions. The body begins with a *base case*, a conditional statement that defines the behavior of the function for the inputs that are simplest to process. In the case of `sum_digits`, the base case is any single-digit argument, and we simply return that argument. Some recursive functions will have multiple base cases.

The base cases are then followed by one or more *recursive calls*. Recursive calls always have a certain character: they simplify the original problem. Recursive functions express computation by simplifying problems incrementally. For example, summing the digits of 7 is simpler than summing the digits of 73, which in turn is simpler than summing the digits of 738. For each subsequent call, there is less work left to be done.

Recursive functions often solve problems in a different way than the iterative approaches that we have used previously. Consider a function `fact` to compute `n` factorial, where for example `fact(4)` computes 4!=4⋅3⋅2⋅1=244! = 4 \cdot 3 \cdot 2 \cdot 1 = 244!=4⋅3⋅2⋅1=24.

A natural implementation using a `while` statement accumulates the total by multiplying together each positive integer up to `n`.

```python
>>> def fact_iter(n):
        total, k = 1, 1
        while k <= n:
            total, k = total * k, k + 1
        return total

>>> fact_iter(4)
24
```

On the other hand, a recursive implementation of factorial can express `fact(n)` in terms of `fact(n-1)`, a simpler problem. The base case of the recursion is the simplest form of the problem: `fact(1)` is 1.

```python
env_diagram(r'''
def fact(n):
    if n == 1:
        return 1
    else:
        return n * fact(n-1)

fact(4)
''', cumulative=True)
```

Loading...

These two factorial functions differ conceptually. The iterative function constructs the result from the base case of 1 to the final total by successively multiplying in each term. The recursive function, on the other hand, constructs the result directly from the final term, `n`, and the result of the simpler problem, `fact(n-1)`.

As the recursion “unwinds” through successive applications of the *fact* function to simpler and simpler problem instances, the result is eventually built starting from the base case. The recursion ends by passing the argument 1 to `fact`; the result of each call depends on the next until the base case is reached.

The correctness of this recursive function is easy to verify from the standard definition of the mathematical function for factorial:

(n−1)!=(n−1)⋅(n−2)⋅⋯⋅1n!=n⋅(n−1)⋅(n−2)⋅⋯⋅1n!=n⋅(n−1)!\begin{aligned} (n-1)! &= (n-1) \cdot (n-2) \cdot \dots \cdot 1 \\ n! &= n \cdot (n-1) \cdot (n-2) \cdot \dots \cdot 1 \\ n! &= n \cdot (n-1)! \end{aligned}(n−1)!n!n!​=(n−1)⋅(n−2)⋅⋯⋅1=n⋅(n−1)⋅(n−2)⋅⋯⋅1=n⋅(n−1)!​

[( 1 )](3ed_recursive-functions.md#XTh5iWL15C)

While we can unwind the recursion using our model of computation, it is often clearer to think about recursive calls as functional abstractions. That is, we should not care about how `fact(n-1)` is implemented in the body of `fact`; we should simply trust that it computes the factorial of `n-1`. Treating a recursive call as a functional abstraction has been called a *recursive leap of faith*. We define a function in terms of itself, but simply trust that the simpler cases will work correctly when verifying the correctness of the function. In this example, we trust that `fact(n-1)` will correctly compute `(n-1)!`; we must only check that `n!` is computed correctly if this assumption holds. In this way, verifying the correctness of a recursive function is a form of proof by induction.

The functions *fact_iter* and *fact* also differ because the former must introduce two additional names, `total` and `k`, that are not required in the recursive implementation. In general, iterative functions must maintain some local state that changes throughout the course of computation. At any point in the iteration, that state characterizes the result of completed work and the amount of work remaining. For example, when `k` is 3 and total is 2, there are still two terms remaining to be processed, 3 and 4. On the other hand, *fact* is characterized by its single argument `n`. The state of the computation is entirely contained within the structure of the environment, which has return values that take the role of `total`, and binds `n` to different values in different frames rather than explicitly tracking `k`.

Recursive functions leverage the rules of evaluating call expressions to bind names to values, often avoiding the nuisance of correctly assigning local names during iteration. For this reason, recursive functions can be easier to define correctly. However, learning to recognize the computational processes evolved by recursive functions certainly requires practice.

<a id="mutual-recursion"></a>
## Mutual Recursion[¶](3ed_recursive-functions.md#mutual-recursion)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/IhY2cNaFktw)

When a recursive procedure is divided among two functions that call each other, the functions are said to be *mutually recursive*. As an example, consider the following definition of even and odd for non-negative integers:

- a number is even if it is one more than an odd number

- a number is odd if it is one more than an even number

- 0 is even

Using this definition, we can implement mutually recursive functions to determine whether a number is even or odd:

```python
env_diagram(r'''
def is_even(n):
    if n == 0:
        return True
    else:
        return is_odd(n-1)

def is_odd(n):
    if n == 0:
        return False
    else:
        return is_even(n-1)

result = is_even(4)
''', step=0, cumulative=False)
```

Loading...

Mutually recursive functions can be turned into a single recursive function by breaking the abstraction boundary between the two functions. In this example, the body of `is_odd` can be incorporated into that of `is_even`, making sure to replace `n` with `n-1` in the body of `is_odd` to reflect the argument passed into it:

```python
>>> def is_even(n):
        if n == 0:
            return True
        else:
            if (n-1) == 0:
                return False
            else:
                return is_even((n-1)-1)
```

As such, mutual recursion is no more mysterious or powerful than simple recursion, and it provides a mechanism for maintaining abstraction within a complicated recursive program.

<a id="printing-in-recursive-functions"></a>
## Printing in Recursive Functions[¶](3ed_recursive-functions.md#printing-in-recursive-functions)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/VYYkJ1OLXBw)

The computational process evolved by a recursive function can often be visualized using calls to `print`. As an example, we will implement a function `cascade` that prints all prefixes of a number from largest to smallest to largest.

```python
>>> def cascade(n):
        """Print a cascade of prefixes of n."""
        if n < 10:
            print(n)
        else:
            print(n)
            cascade(n//10)
            print(n)

>>> cascade(2013)
2013
201
20
2
20
201
2013
```

In this recursive function, the base case is a single-digit number, which is printed. Otherwise, a recursive call is placed between two calls to `print`.

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/uK3KrG8qxPg)

It is not a rigid requirement that base cases be expressed before recursive calls. In fact, this function can be expressed more compactly by observing that `print(n)` is repeated in both clauses of the conditional statement, and therefore can precede it.

```python
>>> def cascade(n):
        """Print a cascade of prefixes of n."""
        print(n)
        if n >= 10:
            cascade(n//10)
            print(n)
```

As another example of mutual recursion, consider a two-player game in which there are `n` initial pebbles on a table. The players take turns, removing either one or two pebbles from the table, and the player who removes the final pebble wins. Suppose that Alice and Bob play this game, each using a simple strategy:

- Alice always removes a single pebble

- Bob removes two pebbles if an even number of pebbles is on the table, and one otherwise

Given `n` initial pebbles and Alice starting, who wins the game?

A natural decomposition of this problem is to encapsulate each strategy in its own function. This allows us to modify one strategy without affecting the other, maintaining the abstraction barrier between the two. In order to incorporate the turn-by-turn nature of the game, these two functions call each other at the end of each turn.

```python
>>> def play_alice(n):
        if n == 0:
            print("Bob wins!")
        else:
            play_bob(n-1)

>>> def play_bob(n):
        if n == 0:
            print("Alice wins!")
        elif is_even(n):
            play_alice(n-2)
        else:
            play_alice(n-1)

>>> play_alice(20)
Bob wins!
```

In `play_bob`, we see that multiple recursive calls may appear in the body of a function. However, in this example, each call to `play_bob` calls `play_alice` at most once. In the next section, we consider what happens when a single function call makes multiple direct recursive calls.

<a id="tree-recursion"></a>
## Tree Recursion[¶](3ed_recursive-functions.md#tree-recursion)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/ls0GsJyLVLw)

Another common pattern of computation is called tree recursion, in which a function calls itself more than once. As an example, consider computing the sequence of Fibonacci numbers, in which each number is the sum of the preceding two.

```python
env_diagram(r'''
def fib(n):
    if n == 0:
        return 0
    if n == 1:
        return 1
    else:
        return fib(n-2) + fib(n-1)

result = fib(6)
''', step=0, cumulative=False)
```

Loading...

This recursive definition is tremendously appealing relative to our previous attempts: it exactly mirrors the familiar definition of Fibonacci numbers. A function with multiple recursive calls is said to be *tree recursive* because each call branches into multiple smaller calls, each of which branches into yet smaller calls, just as the branches of a tree become smaller but more numerous as they extend from the trunk.

We were already able to define a function to compute Fibonacci numbers without tree recursion. In fact, our previous attempts were more efficient, a topic discussed later in the text. Next, we consider a problem for which the tree recursive solution is substantially simpler than any iterative alternative.

<a id="example-partitions"></a>
## Example: Partitions[¶](3ed_recursive-functions.md#example-partitions)

[Interactive diagram (requires network)](https://www.youtube-nocookie.com/embed/DvgT4dnSMVM)

The number of partitions of a positive integer `n`, using parts up to size `m`, is the number of ways in which `n` can be expressed as the sum of positive integer parts up to `m` in increasing order. For example, the number of partitions of 6 using parts up to 4 is 9.

- `6 = 2 + 4`

- `6 = 1 + 1 + 4`

- `6 = 3 + 3`

- `6 = 1 + 2 + 3`

- `6 = 1 + 1 + 1 + 3`

- `6 = 2 + 2 + 2`

- `6 = 1 + 1 + 2 + 2`

- `6 = 1 + 1 + 1 + 1 + 2`

- `6 = 1 + 1 + 1 + 1 + 1 + 1`

We will define a function `count_partitions(n, m)` that returns the number of different partitions of `n` using parts up to `m`. This function has a simple solution as a tree-recursive function, based on the following observation:

The number of ways to partition `n` using integers up to `m` equals

- the number of ways to partition `n-m` using integers up to `m`, and

- the number of ways to partition `n` using integers up to `m-1`.

To see why this is true, observe that all the ways of partitioning `n` can be divided into two groups: those that include at least one `m` and those that do not. Moreover, each partition in the first group is a partition of `n-m`, followed by `m` added at the end. In the example above, the first two partitions contain 4, and the rest do not.

Therefore, we can recursively reduce the problem of partitioning `n` using integers up to `m` into two simpler problems: (1) partition a smaller number `n-m`, and (2) partition with smaller components up to `m-1`.

To complete the implementation, we need to specify the following base cases:

- There is one way to partition 0: include no parts.

- There are 0 ways to partition a negative `n`.

- There are 0 ways to partition any `n` greater than 0 using parts of size 0 or less.

```python
>>> def count_partitions(n, m):
        """Count the ways to partition n using parts up to m."""
        if n == 0:
            return 1
        elif n < 0:
            return 0
        elif m == 0:
            return 0
        else:
            return count_partitions(n-m, m) + count_partitions(n, m-1)

>>> count_partitions(6, 4)
9
>>> count_partitions(5, 5)
7
>>> count_partitions(10, 10)
42
>>> count_partitions(15, 15)
176
>>> count_partitions(20, 20)
627
```

We can think of a tree-recursive function as exploring different possibilities. In this case, we explore the possibility that we use a part of size `m` and the possibility that we do not. The first and second recursive calls correspond to these possibilities.

Implementing this function without recursion would be substantially more involved. Interested readers are encouraged to try.

[Chapter 1: Functions

1.6 Higher-Order Functions](3ed_higher-order-functions.md)[Chapter 1: Functions

Functions Reference](3ed_functions.md)
