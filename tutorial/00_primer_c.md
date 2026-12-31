# Day 0 primer: C

> **Time:** ~90 min · **You need:** your laptop terminal, the Spark at `learner@192.0.2.11`, `~/file.transformer`, its `.venv`, GCC, GDB, and the existing CUDA toolkit. No installation is part of this primer. · **Deep dive:** Chapter 31 §31.1–31.2, §31.13–31.14; Chapter 45 §45.1, §45.4.

You will encounter C beneath Python: numerical libraries execute compiled instructions, PyTorch calls native libraries, and CUDA kernels express GPU work. **Native** means compiled for the executing machine. Here, it uses AArch64, the instruction vocabulary of its ARM processors. C helps you read where values live and who owns storage.

Today's finish: compile, explain a pointer, follow an allocation, call C from Python, and recognise a kernel. Spend half the session reading, half an hour doing the guided sequence, and the remainder measuring and checking yourself. The entries are a recognition kit, not a memorisation assignment or production-C course.

**[run on the Spark]** outputs are real observations from `example-gpu-host`, AArch64, on 2026-10-06. Start in `~/file.transformer` unless stated otherwise. **[run here]** means your laptop terminal, the window accepting commands. **[expected] (unverified)** marks an unexecuted procedure. Addresses and timings vary. Evidence: runs/day0/c (local/historical artifact omitted).

## 1. Mental model

> **One-sentence model:** memory is bytes with addresses; a program is instructions that interpret and operate on those bytes.
>
> A **byte** is a unit of storage; an **address** identifies a location in a process's memory. A **process** is a running program with its own view of memory. A **type** tells C how to interpret a value and how much storage it occupies.
>
> ```text
> a:   [10][20][30][40]     an array of int values
>       ^   ^
>       p   p+1             pointers to successive elements
>           * (p+1)         read the value at that location
> ```
>
> **Misconception:** a pointer contains the whole array. It contains an address; neither the array's length nor ownership comes with it.
>
> **One-command proof [run on the Spark]:** after the setup below, run `work/day0/c/pointers`. Its measured output includes `p[1]=20 *(p+1)=20 equal=1`. Both expressions select the same element; writing through the pointer changes the array.

Addresses are **virtual**: the operating system maps the process's addresses onto storage. Printed addresses are not physical RAM locations. A compiler can also keep values in processor registers, small pieces of processor storage, or eliminate them entirely.

Prepare the CPU examples once, **[run on the Spark]**:

```bash
cd ~/file.transformer
OMP_NUM_THREADS=4 .venv/bin/python code/day0/run_c_cpu.py
```

This builds and runs our examples under `work/day0/c`, writing `cpu_transcript.txt`. It checks the deliberate bounds-error failure and continues. Source stays under `code/day0`. For any other failure, use the troubleshooting table.

## 2. The 20 things you will use every day

### 1. The compile–run cycle

A **compiler** translates source text into instructions; GCC is the compiler here. This complete [hello.c](../code/day0/hello.c) prints a message; `main` is the program's starting function, and `return 0` reports success:

```c
#include <stdio.h>

int main(void) {
    printf("hello from C\n");
    return 0;
}
```

**Command [run on the Spark]:** these commands were executed; successful compilation printed nothing, and running printed the message below.

```bash
cp code/day0/hello.c work/day0/c/hello.c
cd work/day0/c
gcc -O2 hello.c -o hello
./hello
cd ~/file.transformer
```

**Output [run on the Spark]:**

```text
hello from C
```

**Gotcha:** editing `hello.c` does not update `hello`; recompile. `-o` names the output, while `-O2` selects compiler optimisation, transformations intended to improve generated code. The capital letter matters.

### 2. Ask what kind of executable you built

An **executable** is a file the operating system can start. `file` examines its format and target architecture.
**Command [run on the Spark]:** `file work/day0/c/hello`
**Output [run on the Spark]:**

```text
work/day0/c/hello: ELF 64-bit LSB pie executable, ARM aarch64, version 1 (SYSV), dynamically linked, interpreter /lib/ld-linux-aarch64.so.1, BuildID[sha1]=4b9fdda535291f3fcc28047e5742308464205706, for GNU/Linux 3.7.0, not stripped
```

**Gotcha:** a laptop may need a different executable. ELF is Linux's executable format; dynamically linked means libraries supply code at startup. BuildID identifies this build.

### 3. Measure types with `sizeof`

`sizeof` reports storage in bytes; its result has type `size_t`, an unsigned integer type used for sizes. **Unsigned** means it represents nonnegative values.
**Command [run on the Spark]:** `work/day0/c/sizes`
**Output [run on the Spark]:**

```text
type      bytes
char      1
int       4
float     4
double    8
size_t    8
pointer   8
```

**Gotcha:** this is a measurement of this platform, not a universal C table. `char` occupies one C byte; `int` stores whole numbers; `float` and `double` store floating-point approximations of real numbers. Pointer size does not tell you the pointed-to object's size.

### 4. Recognise half-precision storage

`float16` and `bfloat16` are library dtype names, not portable built-in C type keywords. A **dtype** describes an array element's representation. Libraries use wrapper types, compiler extensions, or integer storage plus conversion routines.
**Command [run on the Spark]:** `work/day0/c/basics | tail -n 1`
**Output [run on the Spark]:**

```text
half storage=2 bytes; integer bits are not half arithmetic
```

**Gotcha:** `uint16_t`, an integer type with a specified bit width, can hold a half-format bit pattern, but adding two such integers does not add two half-precision numbers. CUDA's half wrappers supply different semantics. Chapter 31 §31.14 names the libraries; Chapter 40 handles numerical representation deeply.

### 5. Arrays and pointers

An **array** stores consecutive elements; a **pointer** stores an address. In [pointers.c](../code/day0/pointers.c), `int a[4] = {10,20,30,40}; int *p = a;` makes `p` point to the first element. `*p` reads that element; `&a[1]` obtains the second element's address.
**Command [run on the Spark]:** `work/day0/c/pointers`
**Output [run on the Spark]:**

```text
a=0xfffffd6266a0 p=0xfffffd6266a0
p[1]=20 *(p+1)=20 equal=1
element stride=4 bytes, array=16 bytes, pointer=8 bytes
after p[1]=21: a[1]=21
```

**Gotcha:** indexes start at zero. `p+1` advances an element, not a byte. Arrays often convert to pointers, but `sizeof(a)` measures this array; `sizeof(p)` measures the pointer. Addresses vary.

### 6. Stack versus heap: follow the lifetime

**Lifetime** means the interval during which an object exists. Local automatic objects commonly use the **stack**, storage managed around function calls; `malloc` requests storage from the **heap**, the allocation area managed by library routines. [memory.c](../code/day0/memory.c) copies a local array into allocated storage.
**Command [run on the Spark]:** `work/day0/c/memory`
**Output [run on the Spark]:**

```text
automatic local[1]=20, allocated heap[1]=20
free(heap) done; do not dereference heap now
```

**Gotcha:** the local pointer variable and the allocation it points to have separate lifetimes. Check `malloc` for `NULL`, the null pointer meaning no usable object, before using the result. `free` releases the allocation; it does not automatically erase every pointer to it.

### 7. A leak is a missing release

**Ownership** is the responsibility for releasing a resource. A **leak** occurs when allocated storage is never released after the program stops needing it, often because the last pointer to it was lost. This program deliberately omits `free` in one mode.
**Command [run on the Spark]:** `work/day0/c/memory --leak`
**Output [run on the Spark]:**

```text
automatic local[1]=20, allocated heap[1]=20
intentional leak: skipped free(heap)
```

**Gotcha:** this message proves the branch ran, not that a leak detector examined it. Valgrind is absent (`command -v valgrind` failed). **[expected] (unverified):** if already installed, `valgrind --leak-check=full work/day0/c/memory --leak` should report an unreleased allocation; the normal run should release it. Process exit reclaims this example's storage; long-running jobs accumulate leaks.

### 8. Structs group related fields

A **struct** is a type containing named fields. Here `struct Shape { size_t rows; size_t cols; };` groups dimensions; `shape.rows` reads a field. For a pointer to the struct, `ptr->rows` is shorthand for `(*ptr).rows`.
**Command [run on the Spark]:** `work/day0/c/basics | sed -n '1p'`
**Output [run on the Spark]:**

```text
struct: rows=2 cols=3
```

**Gotcha:** a struct may contain padding, unused bytes inserted to satisfy alignment requirements. **Alignment** describes acceptable address boundaries for stored values. Do not assume raw struct bytes are a portable file format.

### 9. Functions describe a call contract

A **function** is named reusable work. `static int square(int x) { return x * x; }` takes an integer and returns an integer. Here `static` keeps the function's name private to this source file.
**Command [run on the Spark]:** `work/day0/c/basics | sed -n '2p'`
**Output [run on the Spark]:**

```text
function: square(3)=9
```

**Gotcha:** C arguments are passed by value: the function receives a copy. Copying a pointer copies an address, so a function can still modify the original pointed-to object.

### 10. Loops repeat work

`for (int i = 0; i < COUNT; ++i) sum += square(i);` initializes a counter, checks a condition, executes the body, then increments the counter. `+=` adds into an existing value.
**Command [run on the Spark]:** `work/day0/c/basics | sed -n '3p'`
**Output [run on the Spark]:**

```text
loop: sum of squares=14
```

**Gotcha:** `< COUNT` excludes the endpoint; `<= COUNT` includes it and often creates an out-of-bounds access. Braces group multiple statements into one body. Python indentation alone does not group C statements.

### 11. `printf` needs matching formats

`printf` writes formatted text. `%d` expects an `int`; `%zu` expects `size_t`; `%f` prints a floating-point argument, and `%.2f` requests digits after the decimal point. `%p` expects an address cast to `void *`, a pointer without a specified pointed-to type.
**Command [run on the Spark]:** `work/day0/c/basics | sed -n '4p'`
**Output [run on the Spark]:**

```text
formats: int=7 float=1.25 size_t=16
```

**Gotcha:** a mismatched format can cause undefined behaviour. A `float` argument is promoted to `double` for this call ([from docs](https://en.cppreference.com/w/c/io/fprintf)). Compile with `-Wall -Wextra` to enable useful warnings; a warning deserves investigation even when an executable was produced.

### 12. Headers declare shared names

A **header** supplies declarations: descriptions of names and their types. `#include <stdio.h>` supplies the standard printing declarations. `#include "add.h"` includes our header, which declares `int add(int x, int y);`.
**Command [run on the Spark]:** `gcc -E -P code/day0/add.c`
**Output [run on the Spark]:**

```text
int add(int x, int y);
int add(int x, int y) { return x + y; }
```

**Gotcha:** a declaration describes a function; its **definition** supplies the body. Including a declaration does not supply the implementation. The header's `#ifndef`/`#define`/`#endif` guard prevents repeated inclusion from repeating its contents in one compilation.

### 13. The preprocessor acts before compilation

The **preprocessor** handles directives beginning with `#`. `#define COUNT 4` makes a macro: a text-substitution rule. `-E` in the previous command stops after preprocessing; `-P` removes source-location markers from that output.
**Command [run on the Spark]:** `work/day0/c/basics | sed -n '5p'`
**Output [run on the Spark]:**

```text
macro: COUNT=4
```

**Gotcha:** a macro is not a typed variable. Function-like macros can evaluate an argument more than once; prefer a function when reading or writing ordinary arithmetic. Today's `COUNT` is a simple constant replacement.

### 14. Compile multiple files together

The **linker** connects compiled definitions to the names that use them. Our `use_add.c` calls `add`; `add.c` supplies its body.
**Command [run on the Spark]:** `gcc -O2 code/day0/use_add.c code/day0/add.c -o work/day0/c/add && work/day0/c/add`
**Output [run on the Spark]:**

```text
add(2, 3)=5
```

**Gotcha:** omitting `add.c` leaves an unresolved name. `&&` runs the second command only if the first succeeds. Larger projects compile intermediate **object files**, then link them.

### 15. Make records a build recipe

A **Makefile** names outputs, their dependencies, and recipes to build them. This is the entire eight-line [Makefile](../code/day0/Makefile), used from the repository root:

```makefile
CC = gcc
CFLAGS = -O2 -Wall -Wextra
OUT = work/day0/c
$(OUT)/add: code/day0/use_add.c code/day0/add.c code/day0/add.h
	mkdir -p $(OUT)
	$(CC) $(CFLAGS) code/day0/use_add.c code/day0/add.c -o $@
.PHONY: show
show: ; @echo "target: $(OUT)/add"
```

**Command [run on the Spark]:** `make -B -f code/day0/Makefile`
**Output [run on the Spark]:**

```text
mkdir -p work/day0/c
gcc -O2 -Wall -Wextra code/day0/use_add.c code/day0/add.c -o work/day0/c/add
```

**Gotcha:** recipes require tabs ([from docs](https://www.gnu.org/software/make/manual/html_node/Rule-Syntax.html)). `$@` means the target's name ([from docs](https://www.gnu.org/software/make/manual/html_node/Automatic-Variables.html)); `-f` selects this Makefile; `-B` forces rebuilding. Normally Make checks modification times. `show` names an action, not a file.

### 16. Undefined behaviour has no promised result

**Undefined behaviour** means the C rules impose no requirements on what the program does. Our [out_of_bounds.c](../code/day0/out_of_bounds.c) reads `a[4]` from an array whose valid indexes end before that. A **sanitizer** adds runtime checks; this one stops at the detected error. `-fsanitize=undefined` turns on GCC's UndefinedBehaviorSanitizer, which includes the array-bounds check, and `-fno-sanitize-recover=all` makes the program exit non-zero at the first report ([from docs](https://gcc.gnu.org/onlinedocs/gcc/Instrumentation-Options.html)).
**Commands [run on the Spark]:**

```bash
gcc -std=c11 -O0 -g -fsanitize=undefined -fno-sanitize-recover=all code/day0/out_of_bounds.c -o work/day0/c/oob
work/day0/c/oob
```

**Output [run on the Spark], exit status 1:**

```text
code/day0/out_of_bounds.c:5:35: runtime error: index 4 out of bounds for type 'int [4]'
```

**Gotcha:** without the check it could print something plausible, crash, or change after optimisation. There is no correct out-of-bounds answer. Signed integer overflow and use after `free` are other common examples ([from docs](https://en.cppreference.com/w/c/language/behavior); that page lists out-of-bounds access and signed overflow, and shows the closely related use of a pointer after `realloc`).

### 17. `ctypes` crosses from Python into C

A **shared library**, here `matmul.so`, is compiled code another process can load. Python's `ctypes` module calls its functions. The bridge specifies argument types, return type, buffer layout, and ownership; see [the Python documentation](https://docs.python.org/3/library/ctypes.html).
**Command [run on the Spark]:** `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python code/day0/ctypes_demo.py`
**Output [run on the Spark]:**

```text
ctypes result:
[[19. 22.]
 [43. 50.]]
checked against hand calculation: PASS
```

**Gotcha:** Python cannot make a wrong native pointer safe. The harness requires nonoverlapping, writable output and matching square, contiguous `float32` arrays. **Contiguous** means stored without gaps in the specified order. It keeps Python's arrays alive for the call; C borrows their storage and does not free it.

### 18. GDB makes execution inspectable

A **debugger** pauses a program and inspects state. `-g` includes source information; `-O0` eases source stepping. **Command [run on the Spark]:** this batch invocation runs six debugger commands:

```bash
DEBUGINFOD_URLS= gdb -nx -q -batch \
  -ex 'break code/day0/debug.c:7' -ex run -ex 'print total' \
  -ex 'x/4dw a' -ex bt -ex continue work/day0/c/debug
```

**Output [run on the Spark], excerpt:**

```text
Breakpoint 1, main () at code/day0/debug.c:7
7	    printf("total=%d\n", total);
$1 = 100
0xfffffffff7a8:	10	20	30	40
#0  main () at code/day0/debug.c:7
total=100
```

**Gotcha:** `break` sets a stopping point; `run` starts; `print` evaluates; `x/4dw` examines four words (four bytes each) as decimal ([from docs](https://sourceware.org/gdb/current/onlinedocs/gdb.html/Memory.html)); `bt` shows the call stack, the active function-call chain; `continue` resumes. `-nx` skips debugger startup files; the empty environment setting disables debug-file downloads. If debugging is restricted, mark GDB **[expected] (unverified)**; do not change system security settings.

### 19. Read a CUDA kernel as one thread's work

A **kernel** is a function launched across GPU threads; a **thread** is one execution of that function. A **block** groups threads; a **grid** groups blocks. These lines from [vector_add.cu](../code/day0/vector_add.cu) assign an element to each thread:

```cpp
__global__ void vector_add(const float *x, const float *y, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + y[i];
}
```

**Commands [run on the Spark]:**

```bash
/usr/local/cuda/bin/nvcc -arch=sm_121 -O2 code/day0/vector_add.cu -o work/day0/c/vector_add
flock ~/file.transformer/.gpu.lock timeout 30 ~/file.transformer/work/day0/c/vector_add
```

**Output [run on the Spark]:**

```text
vector_add: n=1000 grid=4 block=256 wrong=0 first=2.0 last=1001.0
```

**Gotcha:** `__global__` marks a GPU kernel; `blockIdx` and `threadIdx` identify its block and thread. `vector_add<<<grid, block>>>(...)` launches it from CPU code. The final block has spare threads, so the bounds check matters. `cudaMalloc` allocates GPU-accessible buffers, `cudaMemcpy` copies values with an explicit direction, and `cudaFree` releases them. The file checks allocation, copy, launch, and completion errors. Launching is asynchronous: CPU control can return before GPU work finishes. See [NVIDIA's kernel guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) and Chapter 31 §31.13.

### 20. Recognise C++ without learning it all today

C++ is a separate language with C-like syntax plus facilities for types, ownership, and abstraction. CUDA's host code and much of PyTorch/llama.cpp use it. Compile our recognition examples with `g++`, the C++ compiler.
**Commands [run on the Spark]:**

```bash
g++ -std=c++17 -O2 -Wall -Wextra code/day0/cpp_reading.cpp -o work/day0/c/cpp_reading
work/day0/c/cpp_reading
```

**Output [run on the Spark]:**

```text
template=6
scope=5
reference=5
auto=5
vector size=3
```

**Gotcha:** recognise the syntax before pursuing framework abstractions. These five ten-line excerpts are our own runnable examples, not quotations from either project's internals.

**Templates** describe code parameterised by a type. Here the compiler generates the version selected by `int`:

```cpp
#include <iostream>
template <typename T>
T twice(T x) {
    return x + x;
}
void template_demo() {
    int answer = twice<int>(3);
    std::cout << "template=" << answer << '\n';
}
// T is chosen during compilation, here int.
```

`std::cout` writes output; `<<` sends a value to that output stream. **Scope** means the region or named collection in which a name belongs. `::` selects a name within a namespace or class:

```cpp
#include <iostream>
namespace demo {
int add(int x, int y) {
    return x + y;
}
}
void scope_demo() {
    std::cout << "scope=" << demo::add(2, 3) << '\n';
}
// :: selects a name from its scope.
```

A **reference** is an alias for an existing object. Contrast `int &x` in this declaration with C's address-taking expression `&x`:

```cpp
#include <iostream>
void increment(int &x) {
    x += 1;
}
void reference_demo() {
    int count = 4;
    increment(count);
    std::cout << "reference=" << count << '\n';
}
// & in a declaration creates a reference, an alias.
```

`auto` asks the compiler to infer the type from the initializer, the expression supplying the starting value:

```cpp
#include <iostream>
void auto_demo() {
    auto value = 1.25;
    auto count = 4;
    auto answer = value * count;
    std::cout << "auto=" << answer << '\n';
}
// value has type double, count has type int.
// Types stay fixed after inference.
// auto is not Python's dynamic typing.
```

`std::vector` is a standard-library container owning a resizable sequence. Destruction releases its storage automatically:

```cpp
#include <iostream>
#include <vector>
void vector_demo() {
    std::vector<float> values = {1.0f, 2.0f};
    values.push_back(3.0f);
    std::cout << "vector size=" << values.size() << '\n';
}
// vector owns storage and frees it on destruction.
// Indexing with [] does not check bounds.
// Growth can invalidate saved pointers/references.
```

Ask: does this describe work, allocate storage, or execute arithmetic? Chapter 45 §45.4 separates these in llama.cpp. PyTorch's tensor wrappers also hide native work. A **backend** is the library/device implementation chosen to execute an operation; familiar mathematics does not identify the backend.

## 3. Do it now: a 30-minute sequence

**Minutes 0–5: choose the right machine.** From your laptop, **[run here]**:

```bash
ssh -o BatchMode=yes learner@192.0.2.11
```

We authored directly on the Spark; your laptop's SSH key is **(unverified)**. **SSH** is encrypted remote login; `BatchMode=yes` prevents password prompts. For authentication failures, see Chapter 27. Already on the Spark? Keep that terminal. **[run on the Spark]** `hostname` printed `example-gpu-host`; `uname -m` printed `aarch64`. Check both, then `cd ~/file.transformer`. `pwd` prints the working directory used for relative paths.

**Minutes 5–10: build and inspect.** Run Section 1's preparation command, then entry 1's compile–run cycle. Run `file work/day0/c/hello`, `work/day0/c/sizes`, and `work/day0/c/pointers`. Read [sizes.c](../code/day0/sizes.c) and [pointers.c](../code/day0/pointers.c). Predict how `p+1` advances; afterward explain why writing `p[1]` changes `a[1]`. Your first visible result is hello, the size table, and pointer equality.

**Minutes 10–20: compare C and NumPy.** **Matrix multiplication** combines rows with columns; see Chapter 2 §2.6 if unfamiliar. Read [matmul.c](../code/day0/matmul.c): outer loops select an output row and column; the inner loop sums products of matching elements. **Row-major** storage keeps a row's elements adjacent. `a[i*n+k]` selects row `i`, column `k` in a flat buffer.

Run **[run on the Spark]**:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python code/day0/c_vs_numpy.py
```

**Output [run on the Spark]:**

```text
host=example-gpu-host machine=aarch64 numpy=2.5.2
n=512 dtype=float32 seed=0 repeats=3 warmup=1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
NumPy median=2.456 ms
C -O2 median=73.398 ms range=73.394..73.452 ms C/NumPy=29.9x max_abs_error=3.433e-05 PASS
saved work/day0/c/comparison.json
```

The harness compiles `matmul.c` with `-shared -fPIC` into `work/day0/c/matmul.so`. Position-independent code, selected by `-fPIC`, can be loaded at different addresses. `ctypes.CDLL` loads it. `argtypes` specifies three float pointers and a `size_t`; `restype` specifies the integer status. This is part of the **ABI**, the binary calling contract between separately compiled components. The wrapper rejects unsuitable arrays before C sees them.

Both methods use matching inputs, shape, and precision. A **seed** fixes the pseudorandom generator's starting state. Allocation and compilation are untimed; both methods receive a warm-up and repeated calls. The **median** is the middle duration. Timing includes the Python-to-C call overhead. The tolerance allows floating-point accumulation differences; `PASS` means that comparison passed, not bit-for-bit identity.

Why can there be a thirtyfold gap, and more than a hundredfold without optimisation? **BLAS**, Basic Linear Algebra Subprograms, provides tuned numerical routines. NumPy's build configuration here reports OpenBLAS, and [NumPy documents optimised BLAS use](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html). These routines reuse blocks of values in **cache**, smaller faster storage near the processor, and use **SIMD**, instructions operating on multiple values together. Our inner loop walks a column of `b` with a large stride, the distance between accessed elements. It does no explicit blocking or parallel work. These mechanisms explain why language names alone do not predict speed.

Here optimised serial C is about thirtyfold slower. Unoptimised C shows a larger gap below. With `OPENBLAS_NUM_THREADS=4`, NumPy measured `1.603 ms` and C `73.663 ms`, a `45.9x` ratio; transcript (local/historical artifact omitted). That separate condition does not isolate each BLAS optimisation's contribution. `-O3` does not turn this source into a BLAS kernel.

Read this comparison as a research answer. The question was how much of the gap between a Python call and a C loop is the language and how much is the library. The measurement that answers part of it is the pair above: the same arithmetic, inputs and thread setting, 73 ms in plain C against 2.5 ms in OpenBLAS. What it rules out is "C is automatically fast"; what it leaves open is how much the compiler contributes and whether one run is enough to say so. The 🔬 experiment in section 4 measures exactly those two things.

**Minutes 20–25: call the library.** Run entry 17. In [ctypes_demo.py](../code/day0/ctypes_demo.py), identify inputs, output storage, and the call. Verify the first output by hand. Python owns the arrays; C writes into borrowed output. A different element type would violate the contract even with the right shape.

**Minutes 25–30: add on the GPU.** Check `uptime` and `nvidia-smi` before GPU work. If a compute job is active, wait. A desktop graphics process alone is not a training job. Compile and run entry 19 exactly, keeping the lock and timeout. In our restricted authoring shell, `nvidia-smi` initially failed because GPU device nodes were hidden; with hardware access it reported GB10 and no compute process. We ran the demo with that access. A permission-limited shell's failure does not establish a broken driver; do not reinstall anything from this symptom alone.

Your visible finish is `wrong=0` plus the CPU comparison's `PASS`. Keep transcripts and JSON. Without hardware access, mark GPU execution **(unverified)** and finish the CPU steps; compilation alone does not verify execution. For scheduling and memory depth, see Chapter 31 §31.1–31.2 and §31.13.

## 4. Research practice

### 🔬 Do: change the compiler optimisation

**Question.** Does asking GCC for more optimisation make this particular matrix loop faster, and is the difference between `-O2` and `-O3` larger than the noise of the measurement?

**Research move: a replication with a stated tolerance.** One run with three repeats tells you the spread *within* a run. Running the identical command three times tells you whether the ordering *survives* a fresh process, a fresh compile and a different moment on the machine. A difference counts only if it is larger than both spreads.

**Hypothesis and prediction (write both in your log before running).** Write an ordering of `-O0`, `-O2` and `-O3` from slowest to fastest, and a yes/no prediction with a threshold: "`-O3` is faster than `-O2` by more than the run-to-run spread of the `-O2` medians, in all three runs."

**Design.** Change only the optimisation level. Held fixed: source, input seed (`0`), matrix size (`n=512`), `float32`, `OPENBLAS_NUM_THREADS=1`, one warm-up, three timed repeats. **Baseline** means the comparison condition: `-O0`. Compiler flags select groups of transformations, not promised speedups; see [GCC's optimisation reference](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html). Do not silently add a fast-math flag: it can change floating-point assumptions.

**Metric.** Median milliseconds per level per run, and the `max_abs_error` correctness check (`PASS` required).

**Variance source (the error bar).** Two layers: the `range=` inside each run (three repeats) and the spread of the three run medians for the same level. Machine load and processor frequency are the likely causes of both.

**Command [run on the Spark]** (about 10 seconds of machine time; each run overwrites `work/day0/c/optimizations.json`; the `tee` files keep all three):

```bash
mkdir -p work/day0/c
for i in 1 2 3; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python code/day0/c_vs_numpy.py --optimizations \
    | tee work/day0/c/opt_run$i.txt
done
grep -h median work/day0/c/opt_run*.txt
```

**Results table** (copy into your log):

| Level | Run 1 median ms | Run 2 | Run 3 | Spread of medians | Correct? |
|---|---|---|---|---|---|
| `-O0` | | | | | |
| `-O2` | | | | | |
| `-O3` | | | | | |

<details><summary>Author's reference outputs (open after you have written your prediction and run yours)</summary>

The archived single run on the Spark, 2026-10-06:

```text
host=example-gpu-host machine=aarch64 numpy=2.5.2
n=512 dtype=float32 seed=0 repeats=3 warmup=1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
NumPy median=2.461 ms
C -O0 median=306.189 ms range=306.050..306.221 ms C/NumPy=124.4x max_abs_error=3.433e-05 PASS
C -O2 median=72.450 ms range=72.421..72.469 ms C/NumPy=29.4x max_abs_error=3.433e-05 PASS
C -O3 median=72.429 ms range=72.420..72.445 ms C/NumPy=29.4x max_abs_error=3.433e-05 PASS
saved work/day0/c/optimizations.json
```

The same three-run loop **[run here]** on the author's x86_64 laptop (a different machine, so a replication across hardware, not of the Spark numbers), 2026-10-06, `grep` lines only:

```text
NumPy median=0.983 ms
C -O0 median=290.062 ms range=288.521..292.691 ms C/NumPy=295.0x max_abs_error=1.049e-05 PASS
C -O2 median=115.468 ms range=115.110..115.671 ms C/NumPy=117.4x max_abs_error=1.049e-05 PASS
C -O3 median=117.342 ms range=117.027..118.144 ms C/NumPy=119.3x max_abs_error=1.049e-05 PASS
NumPy median=1.051 ms
C -O0 median=293.108 ms range=290.692..297.657 ms C/NumPy=278.8x max_abs_error=1.049e-05 PASS
C -O2 median=115.592 ms range=115.214..115.654 ms C/NumPy=109.9x max_abs_error=1.049e-05 PASS
C -O3 median=118.729 ms range=117.010..118.953 ms C/NumPy=112.9x max_abs_error=1.049e-05 PASS
NumPy median=1.469 ms
C -O0 median=288.376 ms range=286.969..289.163 ms C/NumPy=196.3x max_abs_error=1.049e-05 PASS
C -O2 median=114.131 ms range=114.104..114.189 ms C/NumPy=77.7x max_abs_error=1.049e-05 PASS
C -O3 median=117.316 ms range=116.142..121.789 ms C/NumPy=79.8x max_abs_error=1.049e-05 PASS
```

On the Spark the `-O2` and `-O3` ranges overlap: no measurable advantage for `-O3`. On the laptop `-O3` was *slower* than `-O2` in all three runs, by 2–3 ms against a spread of the `-O2` medians of about 1.5 ms. Note also which column is noisy: the C medians move by about 1%, but the NumPy median moved from 0.98 to 1.47 ms, so the `C/NumPy` ratio swung from 78× to 117×. A ratio is only as stable as its smaller term.

</details>

**Analysis questions.** Is your `-O2`/`-O3` gap larger than the spread of the `-O2` medians? Which column of the output varies most between runs, and why does that make the `C/NumPy` ratio a poor headline number? Did every run print `PASS`?

**What would change your mind.** If `-O3` beats `-O2` by more than the spread in all three runs, "`-O3` buys nothing here" is wrong for your machine. If the ordering flips between runs, neither claim is supported and the next step is more runs, not a bigger matrix. If any run fails the correctness check, discard its timing: a fast wrong answer is not a result.

**What this does not show.** Why `-O3` helps or hurts (that needs the generated assembly or a profiler, Chapter 32); anything about other matrix sizes, other compilers, or BLAS; or a claim beyond these two machines.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0000 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
day0-c1 (exit 0):
host=example-gpu-host machine=aarch64 numpy=2.5.2
n=512 dtype=float32 seed=0 repeats=3 warmup=1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
NumPy median=2.473 ms
C -O0 median=306.603 ms range=305.890..306.904 ms C/NumPy=124.0x max_abs_error=3.433e-05 PASS
C -O2 median=72.548 ms range=72.428..72.622 ms C/NumPy=29.3x max_abs_error=3.433e-05 PASS
C -O3 median=72.838 ms range=72.739..72.852 ms C/NumPy=29.5x max_abs_error=3.433e-05 PASS
saved runs/research/reference/ch00/primer_c/trial1/optimizations.json
day0-c2 (exit 0):
host=example-gpu-host machine=aarch64 numpy=2.5.2
n=512 dtype=float32 seed=0 repeats=3 warmup=1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
NumPy median=2.457 ms
C -O0 median=306.006 ms range=305.916..306.566 ms C/NumPy=124.6x max_abs_error=3.433e-05 PASS
C -O2 median=74.412 ms range=74.385..74.453 ms C/NumPy=30.3x max_abs_error=3.433e-05 PASS
C -O3 median=74.334 ms range=74.277..74.436 ms C/NumPy=30.3x max_abs_error=3.433e-05 PASS
saved runs/research/reference/ch00/primer_c/trial2/optimizations.json
day0-c3 (exit 0):
host=example-gpu-host machine=aarch64 numpy=2.5.2
n=512 dtype=float32 seed=0 repeats=3 warmup=1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
NumPy median=2.465 ms
C -O0 median=305.989 ms range=305.906..306.001 ms C/NumPy=124.2x max_abs_error=3.433e-05 PASS
C -O2 median=73.069 ms range=72.982..73.154 ms C/NumPy=29.6x max_abs_error=3.433e-05 PASS
C -O3 median=73.058 ms range=73.051..73.073 ms C/NumPy=29.6x max_abs_error=3.433e-05 PASS
saved runs/research/reference/ch00/primer_c/trial3/optimizations.json
```

### 📓 Act: the researcher's log

Append an entry to your **one Day 0 log, on the laptop**, `work/day0/log.md` (create the directory if needed), in the [research log format](../code/research/research_log_template.md). Bring the Spark's raw files home first with the [Linux primer's copy step](00_primer_linux_bash.md): `rsync -ai learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/`.

```text
### Day 0: C primer, compiler optimisation
Date (with timezone):
Question: does -O3 beat -O2 on this loop by more than the run-to-run spread?
Prediction (written before running): order ____ ; -O3 faster than -O2 beyond the spread in 3/3 runs: yes / no
Result: -O0 medians ____ ; -O2 medians ____ ; -O3 medians ____ ms; all PASS: ____ ; raw: work/day0/from-spark/c/opt_run{1,2,3}.txt
Surprise:
Prediction score (hit = ordering and yes/no both right; near = one right; miss = neither): ____
Next (one controlled change, e.g. a larger n or a second compiler, with what stays fixed):
Critique and my response:
```

**Score the prediction** against what you wrote before running; do not edit the prediction line afterwards. A miss with a clear reason is a good entry.

**Open questions** (answer each in one line; each links forward):

1. Where does BLAS get the other factor of 30 that `-O2` did not? [Chapter 31 §31.1–31.2](31_cuda_for_pytorch_users.md) and [Chapter 32](32_profiling_and_optimization.md) introduce the memory-hierarchy and profiling tools that answer it.
2. Why might `-O3` make a loop slower (code size, vectorisation choices)? [Chapter 45 §45.4](45_reading_real_code.md) shows how to read what a compiler or library actually ran.
3. How many repeats would you need to call a 2% difference real? [Chapter 36](36_experiments_one_gpu_to_many.md) treats seeds and repeats for training runs.

**Submit for critique.** Render the Day 0 critique prompt with your entry and one raw file, then replace its `TASK:` line with the "Day 0 variant" line from [critique_prompt.md](../code/research/critique_prompt.md) (scored on [rubric.md](../code/research/rubric.md) dimensions 1 and 5):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: C primer/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/from-spark/c/opt_run1.txt > work/day0/c_critique_prompt.txt
```

Paste it into Claude or Codex, then record the critique and a three-line response (agree / disagree with evidence / next step) in the entry's last line. Ask especially whether your claim exceeds two machines and three runs.

**Done when** this prints `ok` (it fails on a fresh clone and passes only after your run and your scored entry):

```bash
test -s work/day0/from-spark/c/opt_run3.txt && test -s work/day0/c_critique_prompt.txt \
  && sed -n '/^### Day 0: C primer/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | Likely cause | Smallest useful action |
|---|---|---|
| `gcc: command not found` | Compiler unavailable on this surface | Check host and `command -v gcc`; record the blocker. Do not install system packages here. |
| `No such file or directory` for source | Wrong working directory or filename | Run `pwd`; return to `~/file.transformer`; inspect `code/day0`. |
| `Exec format error` | Executable targets another architecture | Run `file` and `uname -m`; rebuild the source on the Spark. |
| `undefined reference to add` | Link lacks the implementation | Compile both `use_add.c` and `add.c` as entry 14 shows. |
| Make reports `missing separator` | Spaces replaced a recipe tab | Inspect the Makefile's recipe indentation; preserve literal tabs. |
| Crash, corruption, or bounds report | Invalid memory access or lifetime | Reproduce only your program with the sanitizer command; inspect the reported source line. |
| NumPy/C comparison fails | Shape, dtype, layout, aliasing, or arithmetic mismatch | Read the first error; use the supplied float32 contiguous inputs; inspect the maximum error. |
| CUDA cannot initialise or launch | Missing hardware access or incompatible runtime/target | Inspect `nvidia-smi` on the actual Spark surface; preserve the error; use `sm_121` here and retain the lock. |

## 6. Go deeper

| Next question | Reading |
|---|---|
| What arithmetic is matmul implementing? | [Chapter 2 §2.6](02_math_from_zero.md); [prereq's chapter map](../prereq/README.md) for deeper array algebra. |
| How do GPU threads and storage relate? | [Chapter 31 §31.1–31.2](31_cuda_for_pytorch_users.md). |
| How does CUDA connect to Python and native libraries? | [Chapter 31 §31.13–31.14](31_cuda_for_pytorch_users.md). |
| How should I read a real implementation? | [Chapter 45 §45.1 and §45.4](45_reading_real_code.md), especially the C++ recognition kit and graph/storage/execution distinction. |
| Where is the imported C/AArch64/GDB course? | [prereq/COURSE_MAP.md, supporting memory/C/AArch64/GDB](../prereq/COURSE_MAP.md); BUILD_STATUS, remaining work (not included in public edition). These lessons are **planned, not delivered** in this copy. |
| What does the Linux course already teach more deeply? | [prereq/linux/README.md](../prereq/linux/README.md): shell arguments, process ownership, descriptors, and terminal behaviour. Its [course map §7](../prereq/linux/COURSE_MAP.md) specifies the future C track; [prereq/research](../prereq/research/) currently contains ML and neural-network tracks. |

The imported [teaching standard](../prereq/linux/references/TEACHING_STANDARD.md) separates automation from mastery. Tests check implementations; explaining pointers and ownership is your learning checkpoint.

## 7. ✅ Check yourself

1. **Does `int *p = a` copy the array?** No. In this initializer the array supplies its first element's address. `p[1]` and `*(p+1)` select the same element; the measured write changes `a[1]`.
2. **Why can `sizeof(a)` and `sizeof(p)` differ?** `a` is the actual array in this scope; `p` is an address-bearing variable. A function receiving only a pointer needs the length separately.
3. **Who frees the matmul input and output buffers?** Python owns these NumPy arrays. C borrows them for the call. The separate allocation in `memory.c` must instead be released by its C owner with `free`.
4. **Does a plausible result from an invalid read make the code correct?** No. Undefined behaviour has no promised result. Our sanitizer catches the bounds error; uninstrumented behaviour cannot establish validity.
5. **Why can NumPy beat a loop written in C, and what did we actually measure?** Its native BLAS implementation uses tuned data reuse and processor operations. Here optimised serial C was about thirtyfold slower; unoptimised C was more than a hundredfold slower. Those observations do not promise the same ratios on other machines, shapes, or thread settings.

## Sources

Accessed 2026-12-08. The CPU entries (1–18, 20) and both `c_vs_numpy.py` commands were re-run that day on the x86-64 laptop with GCC 14.2, GNU Make 4.4.1 and GDB; the transcript is `runs/review_20261208/aud-primers/py_c_net/c_primer_laptop.txt`. The `[run on the Spark]` outputs were not re-run.

**Primary sources**

1. *Using the GNU Compiler Collection*, “Options That Control Optimization”, Free Software Foundation, <https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html>. `-O0`, `-O2`, `-O3`; only `-Ofast` turns on `-ffast-math`. Used in entry 1 and section 4.
2. *Using the GNU Compiler Collection*, “Program Instrumentation Options”, Free Software Foundation, <https://gcc.gnu.org/onlinedocs/gcc/Instrumentation-Options.html>. `-fsanitize=undefined`, `-fsanitize=bounds`, `-fno-sanitize-recover`. Used in entry 16.
3. *GNU Make Manual*, “Rule Syntax” and “Automatic Variables”, Free Software Foundation, <https://www.gnu.org/software/make/manual/html_node/Rule-Syntax.html>, <https://www.gnu.org/software/make/manual/html_node/Automatic-Variables.html>; `-B` from the local `man make`. Used in entry 15.
4. *Debugging with GDB*, “Examining Memory”, Free Software Foundation, <https://sourceware.org/gdb/current/onlinedocs/gdb.html/Memory.html>. The `x/nfu` command. Used in entry 18.
5. *ctypes — A foreign function library for Python*, Python Software Foundation, <https://docs.python.org/3/library/ctypes.html>. `argtypes`, `restype`, and the default `int` return type. Used in entry 17 and section 3.
6. *numpy.matmul*, NumPy Developers, <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>. “It uses an optimized BLAS library when possible.” Used in section 3.
7. *CUDA Programming Guide*, “Writing SIMT Kernels”, NVIDIA, <https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html>. `threadIdx`, `blockIdx`, `blockDim`, the triple-chevron launch. Used in entry 19.
8. cppreference.com, “fprintf” and “Undefined behavior” (a community reference that tracks the ISO C standard), <https://en.cppreference.com/w/c/io/fprintf>, <https://en.cppreference.com/w/c/language/behavior>. Used in entries 11 and 16.

**Secondary sources to expand with**

- ISO/IEC 9899 (the C standard; the free C11 draft is N1570): the authority behind every statement about types, promotions and undefined behaviour.
- Brian Kernighan and Dennis Ritchie, *The C Programming Language*, 2nd edition: the classic short text.
- Randal Bryant and David O'Hallaron, *Computer Systems: A Programmer's Perspective*: memory, linking and the machine model.
- Ulrich Drepper, “What Every Programmer Should Know About Memory”: caches and why a blocked matrix product is fast.

**Unverified claims**

- Kernel launches are asynchronous (entry 19): the NVIDIA page above refers to “the asynchronous nature of GPU kernel execution” but does not state the launch rule in one sentence. (unverified against a single quotable sentence)
- Use after `free` is undefined behaviour (entry 16): true in the C standard (§7.22.3 of C11), which was not opened for this check. (unverified)
- The Valgrind expectation in entry 7 stays `[expected] (unverified)`: Valgrind is not installed on either machine.
