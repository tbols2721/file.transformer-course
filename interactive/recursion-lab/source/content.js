const lessons = [
  {
    "name": "Definitions",
    "title": "Build a definition that stops.",
    "subtitle": "A base case gives an answer. A smaller input brings us to it.",
    "kind": "definitions",
    "n": 4,
    "max": 8,
    "equation": "T(0) = 0; T(n) = n + T(n − 1) for n ≥ 1",
    "reading": "We say: T of zero is zero; T of n is n plus T of n minus one.",
    "rail": "Descent and return",
    "mental": "Think of a chain of promises. Each promise asks for one smaller answer before it can finish. The analogy describes dependencies; it does not prove they stop.",
    "prediction": "For T(3), what value reaches the base case, and which addition finishes last?",
    "answer": "The input reaches 0. The last addition is 3 + 3 = 6. The caller for 3 waits while T(2) returns 3.",
    "sections": [
      [
        "Read the definition",
        "A function assigns an output to an allowed input. Here n is a nonnegative integer: 0, 1, 2, and so on. T(n) means the sum of the integers from 1 through n. T(0) is the empty sum, defined as 0. A recursive definition describes one value using values of the same function at smaller inputs. A base case supplies a value without referring to another value. The recursive case gives the rule for the remaining inputs. Both cases are part of the definition. The symbol ≥ means “greater than or equal to.” n − 1 means subtract one from the input, not from the returned answer."
      ],
      [
        "Work a small example",
        "T(3) = 3 + T(2). Replace T(2) with 2 + T(1), then T(1) with 1 + T(0). The descent exposes unanswered questions: 3 + (2 + (1 + 0)). The unwinding resolves them in the opposite order: 1 + 0 = 1, then 2 + 1 = 3, then 3 + 3 = 6. We say: T of three equals six. The visible trace starts before any call; Step enters one call or resolves one event. The input controls choose a fresh problem. They do not change a half-finished trace."
      ],
      [
        "Why this stops",
        "Every recursive call reduces a nonnegative integer by one. Such an integer cannot decrease forever while staying nonnegative. After n reductions it reaches 0, where the base case returns. This is a termination argument: an explanation that the computation finishes. A base case alone is insufficient. A rule T(n) = n + T(n + 1) moves away from 0. A rule T(n) = n + T(n) makes no progress. Neither argument reaches the base case for positive n. Negative inputs are excluded because subtracting one would move farther from 0."
      ],
      [
        "A definition is not a program",
        "The recurrence is a mathematical relationship among values. It does not require a particular execution order, language, call stack, or algorithm. You could calculate T(n) with a loop or the formula n(n + 1)/2. The Python here deliberately implements the recurrence using calls so we can study descent and unwinding. Within 0 through 8 all values are exact integers in both Python and this browser model. This small display range is a teaching bound, not a mathematical restriction on the definition."
      ],
      [
        "Prove the closed formula by induction",
        "A triangular number counts dots in rows of lengths 1 through n. The diagram removes the last row on each descent; each return assembles its row with the smaller triangle. The formula T(n) = n(n + 1)/2 gives the same result without following calls. We say: n times the quantity n plus one, divided by two. Mathematical induction proves a claim for all nonnegative integers. First check the base: T(0) = 0 = 0(0 + 1)/2. Next assume T(n) = n(n + 1)/2 for some n. Then T(n + 1) = (n + 1) + T(n) = (n + 1) + n(n + 1)/2 = [2(n + 1) + n(n + 1)]/2 = (n + 1)(n + 2)/2. This is the formula with n + 1 in place of n. We proved a base and an implication from any case to its successor. Induction proves a property of the values. Descent to the base proves termination of this implementation. They answer different questions."
      ],
      [
        "Read the Python syntax",
        "def triangle(n): defines a function named triangle with a parameter n. A parameter is the local name for the argument supplied by a call such as triangle(4). Indentation groups instructions inside the function and inside the if statement. if n == 0: tests whether n equals zero. The double equals sign tests equality; a single equals sign assigns a value to a variable. return 0 sends zero to the caller and ends this call immediately. Otherwise Python evaluates n + triangle(n - 1) before returning it. A function calling itself is recursion. require_n is a separate outer-input guard. type(n) is not int rejects inputs whose type is not exactly an integer; the chained comparison checks both bounds. raise ValueError stops with an explicit invalid-input error. The recursive helper receives only checked inputs and their smaller integer subproblems."
      ]
    ]
  },
  {
    "name": "Call frames",
    "title": "Keep each waiting call distinct.",
    "subtitle": "A call has its own input and a place to receive an answer.",
    "kind": "frames",
    "n": 4,
    "max": 8,
    "equation": "0! = 1; n! = n × (n − 1)! for n ≥ 1",
    "reading": "We say: zero factorial is one; n factorial is n times the factorial of the quantity n minus one.",
    "rail": "One frame per call",
    "mental": "Think of a stack of unfinished worksheets. The top worksheet must finish before the sheet beneath it can use the answer. Real Python frames contain more than the inputs drawn here.",
    "prediction": "If factorial(0) returned 0 instead of 1, what would factorial(4) return?",
    "answer": "Every pending multiplication would receive a zero: 1 × 0, 2 × 0, 3 × 0, 4 × 0. The result would be 0. The correct empty product is 1, so factorial(4) returns 24.",
    "sections": [
      [
        "Define factorial and the empty product",
        "The exclamation mark in n! reads “n factorial.” For positive integer n, it means multiply all integers from 1 through n. For example 4! = 4 × 3 × 2 × 1 = 24. The empty product at 0 contains no factors and is defined as 1. One is the multiplicative identity: multiplying by it leaves a value unchanged. Compare the empty sum 0, the additive identity. These choices let the same recursive rules work at the boundary. Factorial counts ways to order distinct items; here we focus on its evaluation."
      ],
      [
        "Define a call frame",
        "A call frame records one active execution’s local values and where it will resume. Local means belonging to this call. factorial(4) and factorial(3) are different calls with different values of n. The call stack is the sequence of active frames. The most recent unfinished call is its top. The diagram indents newer frames beneath their callers, so the last visible row is the top of the stack. Unique call IDs identify executions, even if two calls have the same argument."
      ],
      [
        "Separate descent and unwinding",
        "return n * factorial(n - 1) must evaluate the right-hand call before multiplication finishes. The frame retains its own n and a pending multiplication. The descent enters 4, 3, 2, 1, 0. At 0 the base supplies 1. On the return path, 1 × 1 = 1, 2 × 1 = 2, 3 × 2 = 6, 4 × 6 = 24. A combine event shows the calculation with its frame still active. The return event then pops that exact frame. Snapshots show state after each event. Returned results are outputs, not renamed inputs. At input 0 there is one frame and no child calls."
      ],
      [
        "Know the model’s limits",
        "This animation models the Python shown below. It does not run Python. JavaScript creates deterministic snapshots; the displayed Python can be run in a local terminal. QA checks real Python output and instrumented traces against the snapshots. Back restores an earlier snapshot, rather than executing Python backward. The drawing omits bytecode, addresses, exceptions and internal interpreter frames. It explains logical calls and returns. Python limits recursion depth. A mathematically terminating function can exhaust a machine’s stack at a large input. Do not change the recursion limit. The displayed 0–8 range keeps both arithmetic and depth small."
      ]
    ]
  },
  {
    "name": "Iteration",
    "title": "Trade waiting calls for a running total.",
    "subtitle": "The same sum can follow two different execution paths.",
    "kind": "iteration",
    "n": 4,
    "max": 8,
    "equation": "total + T(remaining) = T(original)",
    "reading": "We say: total plus the triangle of the remaining input equals the triangle of the original input.",
    "rail": "Same answer, different work",
    "mental": "Recursion holds unfinished additions. Iteration carries a completed subtotal forward. This comparison fits this sum; it does not mean every recursive algorithm becomes one simple loop.",
    "prediction": "For n = 4, will the loop add four numbers or enter five recursive calls?",
    "answer": "The loop adds four numbers in order: 4, 3, 2, 1. The recursive version enters five calls, including triangle(0). Both perform four additions and return 10.",
    "sections": [
      [
        "Define iteration and accumulation",
        "Iteration repeats instructions. The displayed while loop continues while n > 0. The accumulator total stores the sum already processed. total += n means add the current n and assign the result to total. Then n -= 1 reduces the remaining input by one. Assignment changes a variable; it is not an equation equating its old and new values. For original input 0 the condition is false immediately. The function returns the initial total 0."
      ],
      [
        "Work through the loop",
        "At original input 4, states (remaining, total) are (4, 0), (3, 4), (2, 7), (1, 9), (0, 10). The arithmetic is 0 + 4 = 4, 4 + 3 = 7, 7 + 2 = 9, 9 + 1 = 10. Recursion assembled the sum in the order 1, 2, 3, 4 during unwinding. This loop accumulates in the order 4, 3, 2, 1. Integer addition gives the same answer. Do not infer that arbitrary numerical calculations can always be reordered without effects, especially with floating-point rounding."
      ],
      [
        "State a loop invariant",
        "A loop invariant is a claim true before and after each iteration. Here total + T(remaining) = T(original). Initially total = 0 and remaining = original, so the claim holds. Assume it holds with remaining k > 0. One iteration changes total to total + k and remaining to k − 1. Since T(k) = k + T(k − 1), the new total + T(k − 1) equals the old total + T(k). The invariant is preserved. On exit remaining = 0, and T(0) = 0, so total = T(original). Progress to zero proves termination; the invariant proves the answer."
      ],
      [
        "Compare work and frames",
        "We count the initial function invocation and base calls. Recursion at n enters n + 1 calls, with maximum depth n + 1 including the root. The loop enters one function call with depth 1 and performs n iterations. Both perform n additions, so both use O(n) arithmetic operations under a unit-cost model. We say: order n, meaning a bound proportional to input n. A loop iteration is not a whole call-and-return pair. UI events and animation speed are not time measurements. Recursive frames grow with n; loop variable count stays constant. Arbitrarily large exact integers need more bits, so constant variable count does not guarantee constant bytes. Ordinary Python does not remove these calls through tail-call optimization."
      ]
    ]
  },
  {
    "name": "Branching",
    "title": "See repeated questions in a call tree.",
    "subtitle": "Fibonacci branches. Memoization keeps answers to repeated inputs.",
    "kind": "branching",
    "n": 5,
    "max": 8,
    "equation": "F(0) = 0; F(1) = 1; F(n) = F(n − 1) + F(n − 2)",
    "reading": "We say: F of n equals F of n minus one plus F of n minus two.",
    "rail": "Calls, hits, and cache state",
    "mental": "A call tree is a family of questions: each parent asks children. A cache is a notebook of finished answers. Sharing answers changes the work, not the recurrence.",
    "prediction": "Does fib(5) ask for fib(3) just once? How would remembering fib(3) help?",
    "answer": "Naive fib(5) reaches fib(3) twice. A memoized run computes its answer once, then returns the saved 2 on its next entry. A cache hit still counts as a function entry.",
    "sections": [
      [
        "Build the sequence",
        "Fibonacci starts with two base values because each recursive case needs two smaller inputs. F(2) = F(1) + F(0) = 1 + 0 = 1. F(3) = F(2) + F(1) = 1 + 1 = 2. F(4) = 2 + 1 = 3. F(5) = 3 + 2 = 5. These equalities define a sequence. They do not demand exponential recomputation. Naive means the particular implementation that recomputes every requested value. Python evaluates the left recursive call before the right one in the displayed addition. The trace uses that order."
      ],
      [
        "Define the counting convention",
        "A call is one entry into fib, including the initial call, base cases, and cache hits. An addition is one executed addition combining two returned Fibonacci values. A hit is a call whose input is already in the cache. Trace events include entry, cache miss, base, addition, cache reuse, store, and return; event counts are deliberately separate. For naive input 5 the executed Python reports 15 calls, 7 additions, and 0 hits. Its answer is 5. The recurrence for its call count is C(0) = C(1) = 1 and C(n) = 1 + C(n − 1) + C(n − 2). We say: count this call, then count both child subtrees."
      ],
      [
        "Cold and warm memoization",
        "Memoization stores a finished result under its input. The displayed cache begins with {0: 0, 1: 1} for Cold memo. The base values are seeded before the measured call. On entry, the function checks the cache before the base cases. A cold run at 5 reports 9 calls, 4 additions, and 5 hits, returning 5. The cache then has inputs 0 through 5. Warm memo starts by computing the same n with a fresh seeded cache, excludes that preparation from the shown counters, and makes one further call with the filled cache. That measured call reports 1 call, 0 additions, and 1 hit. Changing n or mode constructs a fresh comparison; no cache survives between experiments."
      ],
      [
        "Why branching still terminates",
        "Each child has a smaller nonnegative input when n ≥ 2. Every path eventually reaches 0 or 1. A branching tree can therefore be finite while very costly. The naive call count grows rapidly because the same inputs recur on separate paths. Cold memo computes each distinct input at most once, so additions grow linearly with n; it keeps a cache and nested call frames that also grow with n. Warm performance depends on what was prepared. Never compare it to a cold algorithm without stating that preparation. Naive input is bounded at 8 here, and all displayed values remain exact integers. No wall-clock benchmark is claimed."
      ],
      [
        "Read cache misses and depth",
        "A miss is a completed cache lookup that finds the input absent; this call must compute its answer. The entry event increments calls before the lookup event increments either hits or misses. An entered call awaiting lookup is not yet classified. Hits and misses are cumulative decision counts, so neither decreases as Step advances. Cold memo at 5 has 9 entries: 5, 4, 3, 2, 1, 0, 1, 2, 3. Hits occur for 1, 0, 1, 2, 3; misses occur for 5, 4, 3, 2. New stores occur for 2 = 1, 3 = 2, 4 = 3, 5 = 5. Maximum active depth is 5, including the initial frame. Fresh inputs 0 or 1 make one seeded hit at depth 1. Warm input 5 makes one hit at depth 1. Calls so far refer to the selected snapshot. Total calls refer to the completed trace and appear only after its final return. Distinguish both from the number of distinct inputs. Memoization still uses recursive frames."
      ],
      [
        "Read the Python cache",
        "A Python dictionary associates keys with values. Here keys are integer inputs and values are their computed Fibonacci answers. The expression {0: 0, 1: 1} constructs the two seeded key-value pairs. n in cache tests whether the key n is present. cache[n] reads the value for that key. cache[n] = expression stores the expression’s result under that key; it does not recursively evaluate a key. The dictionary is passed to both child calls so they share the same remembered answers. Each call still has its own local n. A store happens only after both children return. Keeping a separate dictionary for each top-level experiment makes the cold comparison reproducible. Reusing that same dictionary for the next identical top-level call creates the explicitly warm comparison."
      ]
    ]
  },
  {
    "name": "Trees",
    "title": "Total a fictional tree from its leaves.",
    "subtitle": "Each node contributes a weight. Each subtree returns a total.",
    "kind": "trees",
    "n": 0,
    "max": 20,
    "equation": "S(v) = w(v) + Σ S(child)",
    "reading": "We say: the total at node v is its weight plus the sum of each child’s total.",
    "rail": "Structure supplies progress",
    "mental": "Treat each subtree as a smaller copy of the problem. The picture is a finite fictional tree, not a view of any folders or files.",
    "prediction": "In the original tree, does A return only its own weight 2, or all six weights?",
    "answer": "A returns all six weights: 2 + 3 + 7 + 11 + 5 + 13 = 41. B returns 21 and C returns 18, so A returns 2 + 21 + 18 = 41.",
    "sections": [
      [
        "Define a weighted tree",
        "A node is an item with a weight and an ordered list of children. An edge connects a parent to a child. The root has no parent. A leaf has no children. A subtree consists of a node and all descendants reached by following child links. This lab uses only fictional data. Labels A through G are names, not filesystem paths. It never reads folders. S(v) names a subtree total; w(v) names the weight of its root. Σ means sum. The empty sum of child totals is 0, so a leaf returns its own weight. The base case is implicit in an empty child loop."
      ],
      [
        "Work the original tree",
        "The root A has weight 2 and children B and C. B has weight 3 with children D:7 and E:11. C has weight 5 with child F:13. The visit order is A, B, D, E, C, F. This is depth-first traversal: finish a child’s entire subtree before entering its next sibling. D returns 7 and E returns 11; B adds 3 + 7 + 11 = 21. F returns 13; C returns 5 + 13 = 18. Finally A adds 2 + 21 + 18 = 41. Six calls visit six nodes, with maximum depth 3 counting root as level 1."
      ],
      [
        "Change one controlled feature",
        "The preset E = 4 changes one weight in the original tree. B becomes 3 + 7 + 4 = 14 and A becomes 2 + 14 + 18 = 34. Calls and depth stay 6 and 3. Add G:4 after F under C: C becomes 5 + 13 + 4 = 22 and A becomes 45, with 7 calls. Remove B and its descendants from the original: A becomes 2 + 18 = 20 with 3 calls. Single Z:7 returns 7 in one call at depth 1. Every preset starts from the original or its named single-node alternative; presets do not accumulate edits. Weight editing changes E within 0–20 and rebuilds the trace."
      ],
      [
        "Prove termination and understand work",
        "Weights do not control termination. Child subtrees are strictly smaller in a finite acyclic tree. Acyclic means no chain of child edges returns to an ancestor. This ensures progress to leaves. The model validates node uniqueness, at most 12 nodes, and at most 4 active levels before tracing. Presets never reparent nodes; there is no control that can introduce a cycle. Each visited node makes one call. Each child edge triggers one addition after return. Stack depth follows a single path, not the total number of nodes. A broad shallow tree can have many calls but few simultaneously active frames."
      ],
      [
        "Connect divide, solve, combine",
        "Divide-and-conquer solves smaller pieces and combines answers. Here a parent delegates each subtree and adds its answer. Definitions give the recurrence; frames keep a local subtotal; ordered traversal determines which child runs first. A correctness argument says each child returns its complete subtree total and the parent adds those totals to its own weight exactly once. The termination argument is separate: finite smaller subtrees end at leaves. Unlike naive Fibonacci, these subtrees contain distinct nodes. Equal weights do not make them the same subproblem. A cache by weight would be incorrect because children could differ. Your final explanation should identify the base case, progress measure, returned value and counting convention before discussing efficiency."
      ]
    ]
  }
];
