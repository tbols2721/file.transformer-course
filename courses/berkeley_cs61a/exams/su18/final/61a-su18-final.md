# 61a-su18-final

> [from docs] [Source PDF](https://cs61a.org/resources/su18/final/61a-su18-final.pdf); [offline PDF](61a-su18-final.pdf). Extracted with pdftotext -layout; diagrams and positioning require the PDF. Source wording retained.

```text
CS 61A      Structure and Interpretation of Computer Programs
Summer 2018                                               Final


INSTRUCTIONS

  • You have 3 hours to complete the exam individually.
  • The exam is closed book, closed notes, closed computer, and closed calculator, except for two hand-written
    8.5" × 11" crib sheets of your own creation.
  • Mark your answers on the exam itself. We will not grade answers written on scratch paper.


      Last (Family) Name


      First (Given) Name


      Student ID Number


      Berkeley Email


                                          # Alex Stennet   # Christina Zhang             # Jennifer Tsui
                                          # Alex Wang      # Derek Wan                   # Jenny Wang
      Teaching Assistant                  # Cameron Malloy # Erica Kong                  # Kevin Li
                                          # Chae Park      # Griffin Prechter            # Nancy Shaw
                                          # Chris Allsman # Jemin Desai
      Exam Room and Seat

      Name of the person to your left

      Name of the person to your right

      All the work on this exam is my
      own. (please sign)


POLICIES & CLARIFICATIONS

  • You may use built-in Python functions that do not require import, such as min, max, pow, and abs.
  • For fill-in-the blank coding problems, we will only grade work written in the provided blanks. You may only
    write one Python statement per blank line, and it must be indented to the level that the blank is indented.
  • Unless otherwise specified, you are allowed to reference functions defined in previous parts of the same question.


     2


     1. (11 points)     Jennifer and Chae’s Cat Cafe
     For each of the expressions in the table below, write the output displayed by the interactive Python interpreter when
     the expression is evaluated. The output may have multiple lines. Each expression has at least one line of output.

         • If an error occurs, write Error, but include all output displayed before the error.
         • To display a function value, write Function.
         • If an expression would take forever to evaluate, write Forever.

     Assume that you have started python3 (not ipython or other variants) and executed the code shown on the left
     first, then you evaluate each expression on the right in the order shown.


 1   class Animal:
 2       def __init__(self, parent):
 3           self.parent = parent
 4           is_alive = False                            Expression                              Interactive Output
 5       def __repr__(self):                                                                     45
                                                         print(4, 5) + 1
 6           return 'cookie'                                                                     Error
 7       def __str__(self):
 8           return 'I am an animal'
                                                         print(aaron)
 9
10   class Cat(Animal):
11       is_alive = True
12
13         def meow(self):                               CalicoCat.meow(rachel)
14             def meower(self):
15                 if self.is_alive:
16                     return 'meower'
17                 return 'I am a ghost!'
18             print('meow')                             Animal.meow(aaron)
19             return meower
20
21         def curiosity(self, cat):
22             print('adventure')                        aaron.parent.curiosity(amy)
23             cat.is_alive = not self.is_alive
24             return cat
25
26   class CalicoCat(Cat):
27       def __repr__(self):                             Cat.meow = rachel.meow()
28           return 'brownie'
29
30         def meow(self):
31             print('purr')
32             return Cat.meow(self)                     amy.meow()
33
34   rachel = Cat(None)
35   aaron = CalicoCat(rachel)
36   amy = Cat(None)


Name:                                                                                                              3

                                                                      1        fa = 0
2. (8 points) Jemin Watches Some Soccer                               2
                                                                      3        def fi(fa):
Fill in the environment diagram that results from executing the code
                                                                      4            def world(cup):
to the right until the entire program is finished, an error occurs, or all
                                                                      5                nonlocal fa
frames are filled. You may not need to use all of the spaces or frames.
                                                                      6                fa = lambda fi: world or fa or fi
A complete answer will:                                               7                world = 0
                                                                      8                if (not cup) or fa:
    • Add all missing names and parent annotations to all local 9                          fa(2022)
     frames.                                                         10                    fa, cup = world + 4, fa
                                                                     11                    return cup(fa)
    • Add all missing values created or referenced during execution.
                                                                     12                return fa(cup)
    • Show the return value for each local frame.                    13            return world
                                                                     14
                                                                     15        won = lambda opponent, x: opponent(x)
 Global frame                                                        16        france = won(fi(fa), 2018)

                          fa

                          fi                                           func fi(fa) [parent=Global]

                         won

                     france

 f1:               [parent:          ]




              Return Value

 f2:               [parent:          ]




              Return Value

 f3:               [parent:          ]




              Return Value

 f4:               [parent:          ]




              Return Value

 f5:               [parent:          ]




              Return Value


     4


     3. (11 points)     While You Evaluate These Function Calls-man, Don’t Make An Error-ca
     (a) (8 pt) For each of the expressions in the table below, write the output displayed by the interactive Scheme
         interpreter when the expression is evaluated. The output may have multiple lines. Each expression has at least
         one line of output.
           • If an error occurs, write Error, but include all output displayed before the error.
           • To display a procedure value, write Procedure.
           • If an expression would take forever to evaluate, write Forever.
         Assume that you have executed the code shown on the left first, then you evaluate each expression on the right
         in the order shown.

 1    (define b 7)
 2
 3    (define hermish '(1 (* 2 3) b (+ 4 5)))              Expression                   Interactive Output
 4                                                         (+ (length '(3 4)) 1)        3
 5    (define (shide x y)
 6      (lambda (z) (print z) (if x y z)))                 ((shide 0 b) 'amy)
 7
 8    (define jericho
 9      (lambda (a) (set! b a) (+ a b)))
10                                                         (jericho 5)
11    (define asli hermish)
12
13    (define (jacob lst)
14      (cond                                              (jacob hermish)
15        ((null? lst) lst)
16        ((eq? (car lst) 5)
17          (print 'hello)
18          (list (+ 1 2)))                                asli
19        (else
20          (set-car! lst (eval (car lst)))
21          (jacob (cdr lst)))))

     (b) (3 pt) Draw a box-and-pointer diagram for the state of the Scheme pairs after executing the block of code
         below. Please erase or cross out any boxes or pointers that are not part of a final diagram. This code does not
         error. We’ve provided the diagram for ex as an example. The built-in procedure length returns the length of
         a Scheme list.


 1       (define ex '(1 2 3))                       ex                 1            2            3
 2
 3       (define (f x)
 4         (if (= x 0)
 5             5
 6             (list x (f (- x 1)))))
                                                  kate
 7
 8       (define kate (f 3))
 9
10       (define (g x)
11         (if (list? x) (length x) x))
12
13       (define ajan (map g '(1 (2 (3)))))

                                                  ajan


Name:                                                                                                           5


4. (3 points)       BSTs
The following questions reference the BST class and diagrams provided below.



  class BST:

      # Other methods not shown

      def __contains__(self, e):
          if self.label == e:
              return True
          elif e > self.label and self.right is not BST.empty:
              return e in self.right
          elif self.left is not BST.empty:
              return e in self.left
          return False




           tree1                                     tree2                                  tree3

                     2                           2                                              5

                3                                    3                                  3               7

           4                                             4                          2       4       6       8

       5                                                     5




(a) (1 pt) Of tree1 and tree2, which are valid BSTs?
    # Both             # tree1 only              # tree2 only                  # Neither



(b) (1 pt) What is the runtime of the __contains__ method of the BST class with respect to n, the number of
    nodes in tree3?
                                             √
    # Θ(1)          # Θ(log n)          # Θ( n)          # Θ(n)            # Θ(n2 )           # Θ(2n )



(c) (1 pt) What is the runtime of the __contains__ method of the BST class with respect to h, the height of
    tree3?
                                             √
    # Θ(1)          # Θ(log h)          # Θ( h)         # Θ(h)            # Θ(h2 )          # Θ(2h )


6


5. (9 points)   Kevin and Griffin’s Lunch Order
Kevin and Griffin are getting lunch before their sections. They each want to buy a main item, a snack, and a soft
drink while staying within their budget.

(a) (2 pt) We represent the various lunch items with the Food class and its subclasses. There’s a sale on snacks
    right now, so all snacks cost 40% less than their listed price. Berkeley charges a 5% tax on soft drinks, so those
    cost more than their base cost. Fill in the cost method for the Snack and SoftDrink classes.
    For full credit, you must not hard-code the snack discount or the soda tax, in case they change in the future.

class Food:
    def __init__(self, name, base_cost):
        self.name = name
        self.base_cost = base_cost

    def cost(self):
        return self.base_cost


class Main(Food):
    type = "main"


class Snack(Food):
    type = "snack"
    discount = 0.4

    def cost(self):
        """
        >>> chips = Snack("chips", 1)
        >>> chips.cost()
        0.6
        """
        return ______________________________________________________________________________


class SoftDrink(Food):
    type = "softdrink"
    sugar_tax = 0.05

    def cost(self):
        """
        >>> cola = SoftDrink("cola", 2)
        >>> cola.cost()
        2.1
        """
        return ______________________________________________________________________________


Name:                                                                                                             7


(b) (5 pt) Write three_sum_budget, which takes in three nonempty lists of positive numbers and a number n.
    This function should return the maximum sum less than or equal to n of one element from each of lst1, lst2,
    and lst3. If staying less than or equal to n is not possible, return 0.
def three_sum_budget(lst1, lst2, lst3, n):
    """Find the maximum sum <= n of one element from each of lst1, lst2, and lst3.
    >>> three_sum_budget([1, 2, 3], [6, 8, 10], [4], 100)
    17
    >>> three_sum_budget([1, 2, 4], [6, 8, 10], [2], 15)
    14
    >>> three_sum_budget([1, 2, 3], [4, 5, 6], [1, 2, 4], 6)
    6
    """
    def helper(lst1, lst2, lst3, total):

         if __________________________________________________________________________________:

              return 0

         elif lst1 == "done":

              return __________________________________________________________________________

         options = []
         for item in lst1:
             options.append(__________________________________________________________________)

         return ______________________________________________________________________________

    return helper(lst1, lst2, lst3, 0)


(c) (2 pt) Now let’s put it all together. Implement lunch_cost, which takes in a list of foods (each one is either a
    Main, a Snack, or a SoftDrink) and a budget. Return the maximum you’ll spend if you buy one of each item
    and your total cost does not exceed your budget. Use the functions and classes you wrote in parts (a) and (b).
def lunch_cost(foods, budget):
    """
    >>> lobster = Main('Lobster Tail', 25)
    >>> hotdog = Main('Hotdog', 5)
    >>> cider = SoftDrink('Sparkling Cider', 10)
    >>> cola = SoftDrink('Cola', 3)
    >>> fries = Snack('French Fries', 3)
    >>> lunch_cost([lobster, hotdog, cider, cola, fries], 100)
    37.3
    >>> lunch_cost([lobster, hotdog, cider, cola, fries], 25)
    17.3
    """
    def costs_by_type(type):

        return ______________________________________________________________________________
    mains = costs_by_type("main")
    snacks = costs_by_type("snack")
    drinks = costs_by_type("softdrink")

    return __________________________________________________________________________________


8


6. (8 points)   Christreena Finds Longer Paths
On HW 5, you wrote long_paths, which found all paths of a certain length that extend from the root to a leaf.
Now, write longer_paths, which removes the restrictions that paths must begin at the root and end at a leaf.
The length of a path is the number of edges in the path (i.e. one less than the number of nodes in the path). A
path may begin and end at any node. Paths must always go from one node to one of its branches; they may not go
upwards. You do not need to worry about the order of the different paths.
The Tree class is provided below.
class Tree:
    def __init__(self, label, branches=[]):                    def is_leaf(self):
        self.label = label                                         return not self.branches
        self.branches = list(branches)

def longer_paths(t, n):
    """Return a list of all paths in T with length at least N.
    >>> left = Tree(1, [Tree(2), Tree(3, [Tree(4)])])
    >>> longer_paths(left, 1)                                                           whole
    [[1, 2], [1, 3], [1, 3, 4], [3, 4]]
    >>> right = Tree(5, [Tree(6, [Tree(7)])])                                             0
    >>> whole = Tree(0, [left, Tree(8), right])                              left               right
    >>> for path in longer_paths(whole, 2):
    ...     print(path)                                                       1           8       5
    [0, 1, 2]
    [0, 1, 3]
    [0, 1, 3, 4]                                                         2          3             6
    [1, 3, 4]
    [0, 5, 6]
                                                                              4                   7
    [0, 5, 6, 7]
    [5, 6, 7]
    """
    def helper(t, n, can_start_path):
        paths = []

         if _________________________________________________________________________________:


              paths.append(___________________________________________________________________)

         for b in t.branches:

              for subpath in _________________________________________________________________:


                  paths.append(_______________________________________________________________)


              if _____________________________________________________________________________:


                  paths.extend(_______________________________________________________________)


         return _____________________________________________________________________________

    return helper(t, n, True)


Name:                                                                                                     9


7. (7 points)    Streams and Jennyrators

(a) (1 pt) Write generate_constant, a generator function that repeatedly yields the same value forever.



def generate_constant(x):
    """A generator function that repeats the same value X forever.
    >>> two = generate_constant(2)
    >>> next(two)
    2
    >>> next(two)
    2
    >>> sum([next(two) for _ in range(100)])
    200
    """


    _________________________________________________________________________________________


    _________________________________________________________________________________________



(b) (3 pt) Now implement black_hole, a generator that yields items in seq until one of them matches trap, in
    which case that value should be repeated yielded forever. You may assume that generate_constant works.
    You may not index into or slice seq.



def black_hole(seq, trap):
    """A generator that yields items in SEQ until one of them matches TRAP, in
    which case that value should be repeatedly yielded forever.
    >>> trapped = black_hole([1, 2, 3], 2)
    >>> [next(trapped) for _ in range(6)]
    [1, 2, 2, 2, 2, 2]
    >>> list(black_hole(range(5), 7))
    [0, 1, 2, 3, 4]
    """


    _________________________________________________________________________________________:


         if __________________________________________________________________________________:


                _________________________________________________________________________________

         else:

                _________________________________________________________________________________


10


(c) (3 pt) Now let’s implement this in Scheme using streams. black-hole takes in an infinite stream of numbers
    and a value trap. It should return a stream that contains the items of stream until one of its elements matches
    trap, in which case the stream should repeat that value forever.
 scm> (define (prefix s k) (if (= k 0) nil (cons (car s) (prefix (cdr-stream s) (- k 1)))))
 prefix
 scm> (define (naturals start) (cons-stream start (naturals (+ start 1))))
 naturals
 scm> (prefix (black-hole (naturals 1) 3) 8)
 (1 2 3 3 3 3 3 3)
 scm> (prefix (black-hole (naturals 5) 3) 5)
 (5 6 7 8 9)


(define (black-hole stream trap)

     (cons-stream


      _________________________________________________________________________________________


      (if _____________________________________________________________________________________


           _____________________________________________________________________________________


           _____________________________________________________________________________________)))


8. (10 points)      Nan-scheme Writes Cam-acros
In Python, we can do arithmetic using infix notation, where the operator goes between two operands, e.g. 3 + 4.
In Scheme, we have to use prefix notation for all call expressions, e.g. (+ 3 4).
Let’s add support for infix notation in Scheme!

(a) (2 pt) First, write the helper function skip, which skips the first n items in a list, returning the rest. For full
    credit, your solution must be tail recursive. You may assume that n is non-negative.

scm> (skip 2 '(1 2 3 4))
(3 4)
scm> (skip 10 '(1 2 3 4))
()

(define (skip n lst)


     (if ______________________________________________________________________________________


         ______________________________________________________________________________________


         ______________________________________________________________________________________))


Name:                                                                                                          11


(b) (6 pt) Now let’s write infix, which takes in a list containing some arithmetic in infix notation and evaluates
    it. You only need to support addition and multiplication, but you do need to take the order of operations and
    parentheses into account. You may use skip, as well as cadr and caddr.
    scm> (infix '(5))                    scm> (infix '(2 + 3))                     scm> (infix '(2 * (3 + 6)))
    5                                    5                                         18
    scm> (infix '(2 * 3))                scm> (infix '(2 * 3 + 6))                 scm> (infix '(2 + 3 * 6))
    6                                    12                                        20

1 (define (infix expr)
2 (cond
3     ((not (pair? expr)) expr) ; a single value
4     ((or (equal? (car expr) '*) (equal? (car expr) '+)) (eval expr)) ; already in prefix form

5       ((null? (cdr expr)) ___________________________________________________________________)

6       (else
7         (define left (infix _________________________________________________________________))


8        (define right (infix _________________________________________________________________))


9        (define operator ____________________________________________________________________)

10       (cond
11         ((equal? operator '+) (+ left _____________________________________________________))


12          ((equal? operator '*) (infix (cons ________________________________________________


13                                                    ________________________________________________)))))))
(c) (2 pt) infix is great, but it only works on number literals. If we try to reference names, it errors.
scm> (define x 4)
x
scm> (infix '(x + 3))
Error: x is not a number
We can fix this by making a macro instead. Let’s say we define infix-macro as:
(define-macro (infix-macro . expr) (infix expr))
Unfortunately, this doesn’t quite work. What changes would need to be made to the code in part (b) so that
infix-macro works like the tests below?
scm> (infix-macro x + 3)                                                  scm> (infix-macro 4 + (x + 3) * 5)
7                                                                         39
Please describe the specific changes you’d make and why you’d make them, mentioning line numbers.


12


9. (6 points)    Birthday Query Language
Tiffany’s birthday is coming up and the CS 61A staff wants to throw her a party! She’s put the times she’s available
in a SQL table called party_times. The party will last 2 hours. Unfortunately, all of the times Tiffany is available
conflict with some staff member’s section. Each staff member’s section is listed in sections.
The time column of both tables refers to the number of hours after noon that a section or party starts at. The
length column refers to the length of a section in hours. The tables below are not complete.

        party_times                                                          sections
           time                                         staff_member                     time             length
              2                                           "Daniel"                        4.5                1
              4                                           "Jemmy"                          3                 1
            5.5                                           "Lauren"                        2.5                1
              7                                          "Wenyuan"                         1                 2
             ...                                             ...                          ...               ...

(a) (3 pt) First, let’s make a table called available which has a row for every combination of a staff member and
    a time slot for which that staff member is available. Note that a staff member can be available for multiple
    times and there can be multiple staff members available for a given time.
    A staff member is available for a timeslot if their section does not conflict with any part of it. If their section
    ends at the same time the party starts (or vice versa), the staff member can still attend the party. You may
    assume that each staff member only has 1 section on the day of the party.
    For example, Lauren could attend a party at 4, since her section ends at 3.5, but could not attend a party at
    2, since her section would overlap with it.

CREATE TABLE available AS

     SELECT staff_member AS staff_member, _________________________________________________ AS time


      FROM   ______________________________________________________________________________


      WHERE ______________________________________________________________________________ OR


             ______________________________________________________________________________;

(b) (1 pt) Uh, oh! Tiffany can no longer make the party time starting at 2. Write a single SQL statement that
    will mutate the available table to remove any availabilities listed for this time.


_____________________________________________________________________________________________;

(c) (2 pt) Now let’s find out what time the most staff members can make. Create a table called best_times that
    lists each party time and the number of staff members that can make it in descending order.

CREATE TABLE best_times


     SELECT _______________________________________________ FROM _____________________________


      GROUP BY __________________________________ ORDER BY __________________________________;


Name:                                                                                                              13


10. (2 points)    Alex-tra Lectures
There are three problems here: one for each of the extra lectures. Each problem is worth 1 points, but you can only
earn a maximum of 2 points on this problem, so you only need to know two answers.



(a) (1 pt) Logic Programming
     Why are logic programming languages (like Logic or Prolog) less efficient than SQL?
     Limit your response to 15 words or less.




(b) (1 pt) Dynamic Programming
     What is the main goal of memoization and dynamic programming? Limit your response to 10 words or less.




(c) (1 pt) Natural Language Processing
     What does a leaf represent in a natural language syntax tree?

     # a single word # a noun phrase # a verb phrase # a subordinate clause # a sentence


11. (0 points)    Perfectly Balanced, As All Things Should Be
In this extra credit problem, you may choose one of the four instructors for the course. Your goal as a class is to
evenly distribute your selections across the four options. If each instructor receives at least 20% of the votes, then
everyone who properly marked an instructor for this problem will receive one (1) extra credit point.
You will not receive extra credit if you leave this problem blank, mark more than one bubble, or your selection is
not clear.

                                            # James Uejio
                                            # Jen Thakar
                                            # Mitas Ray
                                            # Tammy Nguyen


12. (0 points)    Wan More Thing
Thank you all for a fantastic summer!
We’ve hidden the names of all the instructors, TAs, and tutors somewhere within the exam. Can you find them all?
This isn’t worth extra credit or anything. Obviously don’t do this until you’ve finished the exam.


14


     No more questions.



```
