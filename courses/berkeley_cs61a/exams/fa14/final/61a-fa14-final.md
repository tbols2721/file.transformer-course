# 61a-fa14-final

> [from docs] [Source PDF](https://cs61a.org/resources/fa14/final/61a-fa14-final.pdf); [offline PDF](61a-fa14-final.pdf). Extracted with pdftotext -layout; diagrams and positioning require the PDF. Source wording retained.

```text
CS 61A                   Structure and Interpretation of Computer Programs
Fall 2014                                                                                           Final Exam


INSTRUCTIONS

  • You have 3 hours to complete the exam.

  • The exam is closed book, closed notes, closed computer, closed calculator, except one hand-written 8.5” ⇥ 11”
    crib sheet of your own creation and the 3 official 61A midterm study guides attached to the back of this exam.
  • Mark your answers ON THE EXAM ITSELF. If you are not sure of your answer you may wish to provide a
    brief explanation.



               Last name


               First name


               SID


               Login


               TA & section time


               Name of the person to
               your left

               Name of the person to
               your right

               All the work on this exam
               is my own. (please sign)




                                              For sta↵ use only
                     Q. 1      Q. 2        Q. 3      Q. 4       Q. 5 Q. 6             Total

                       /14      /16        /12        /12        /18        /8          /80


2


    Blank Page


                                                                                                                       3


     1. (14 points)   Representing Scheme Lists
       For each row below, write the output displayed by the interactive Python interpreter when the expression is
       evaluated. Expressions are evaluated in order, and expressions may a↵ect later expressions.
       Whenever the interpreter would report an error, write Error. You should include any lines displayed before
       an error. Reminder : The interactive interpreter displays the repr string of the value of a successfully evaluated
       expression, unless it is None.
       The Pair class from Project 4 is described on your final study guide. Recall that its __str__ method returns
       a Scheme expression, and its __repr__ method returns a Python expression. The full implementation of Pair
       and nil appear at the end of the exam as an appendix. Assume that you have started Python 3, loaded Pair
       and nil from scheme reader.py, then executed the following:
        blue = Pair (3 , Pair (4 , nil ))
        gold = Pair ( Pair (6 , 7) , Pair (8 , 9))

       def process ( s ):
           cal = s
           while isinstance ( cal , Pair ):
                cal . bear = s
                cal = cal . second
           if cal is s :
                return cal
           else :
                return Pair ( cal , Pair ( s . first , process ( s . second )))

       def display (f , s ):
           if isinstance (s , Pair ):
               print ( s . first , f (f , s . second ))

       y = lambda f : lambda x : f (f , x )


Expression                          Output                 Expression                         Output
Pair(1, nil)                     Pair(1, nil)              process(blue.second)
print(Pair(1, nil))                  (1)
1/0                                 Error

                                                           print(process(gold))
print(print(3), 1/0)



                                                           gold.second.bear.first
print(Pair(2, blue))



                                                           y(display)(gold)
print(gold)


        4


            2. (16 points)   Environments

            (a) (8 pt) Fill in the environment diagram that results from executing the code below until the entire program
                is finished, an error occurs, or all frames are filled. You may not need to use all of the spaces or frames.
                A complete answer will:
                  • Add all missing names and parent annotations to all local frames.
                  • Add all missing values created during execution.
                  • Show the return value for each local frame.



1   def tattoo(heart):                       Global frame      tattoo
2       def mom():                                                                            func tattoo(heart) [parent=Global]
3           nonlocal mom
4           mom = lambda: heart(2) + 1
5           return 3                         f1: ___________ [parent=____________]
6       return mom() + mom() + 4
7
8   tattoo(lambda ink: ink + 0.5)




                                                                Return Value



                                             f2: ___________ [parent=____________]




                                                                Return Value



                                             f3: ___________ [parent=____________]




                                                                Return Value



                                             f4: ___________ [parent=____________]




                                                                Return Value


                                                                                                                         5


       (b) (6 pt) For the six-line program below, fill in the three environment diagrams that would result after executing
           each pair of lines in order. You must use box-and-pointer diagrams to represent list values. You
           do not need to write the word “list” or write index numbers.
           Important: All six lines of code are executed in order! Line 3 is executed after line 2 and line 5 after line 4.



1 meow = [1, 2]
2 cat = [meow, [4, 5]]
                                    Global frame    meow                      1 2

                                                    cat




3 cat[0][1] = cat[1][0]             Global frame    meow
4 cat[meow[0]][0] = meow

                                                    cat




5 meow[0] = [cat.pop(0)]            Global frame    meow
6 cat.extend(cat[0][1:])

                                                    cat




        (c) (2 pt) Circle the value, True or False, of each expression below when evaluated in the environment created
            by executing all six lines above. If you leave this question blank, you will receive 1 point.
            Circle True or False: meow is cat[0]
            Circle True or False: meow[0][0] is cat[0][0]


6


    3. (12 points)     Expression Trees
      Your partner has created an interpreter for a language that can add or multiply positive integers. Expressions
      are represented as instances of the Tree class and must have one of the following three forms:

         • (Primitive) A positive integer entry and no branches, representing an integer
         • (Combination) The entry ’+’, representing the sum of the values of its branches
         • (Combination) The entry ’*’, representing the product of the values of its branches

      The Tree class is on the Midterm 2 Study Guide. The sum of no values is 0. The product of no values is 1.

    (a) (6 pt) Unfortunately, multiplication in Python is broken on your computer. Implement eval_with_add,
        which evaluates an expression without using multiplication. You may fill the blanks with names or call
        expressions, but the only way you are allowed to combine two numbers is using addition.
         def eval_with_add ( t ):
             """ Evaluate an expression tree of * and + using only addition .

              >>> plus = Tree ( ’+ ’ , [ Tree (2) , Tree (3)])
              >>> eval_with_add ( plus )
              5
              >>> times = Tree ( ’* ’ , [ Tree (2) , Tree (3)])
              >>> eval_with_add ( times )
              6
              >>> deep = Tree ( ’* ’ , [ Tree (2) , plus , times ])
              >>> eval_with_add ( deep )
              60
              >>> eval_with_add ( Tree ( ’* ’))
              1
              """
              if t . entry == ’+ ’:

                     return sum ( _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ )

              elif t . entry == ’* ’:


                     total = _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


                     for b in t . branches :


                            total , term = 0 , _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


                            for ___________ in _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ :


                                   total = total + term

                     return total

              else :

                     return t . entry


                                                                                                                                                 7


(b) (6 pt) A TA suggests an alternative representation of an expression, in which the entry is the value of the
    expression. For combinations, the operator appears in the left-most (index 0) branch as a leaf.

                              Original format:         +                           Alternative:      7



                                            *                     1                       +          6          1



                                 2                     3                                  *          2          3



    Implement transform, which takes an expression and mutates all combinations so that their entries are values
    and their first branches are operators. In addition, transform should return the value of its argument. You
    may use the calc_apply function defined below.
    def calc_apply ( operator , args ):
        if operator == ’+ ’:
            return sum ( args )
        elif operator == ’* ’:
            return product ( args )

    def product ( vals ):
        total = 1
        for v in vals :
            total *= v
        return total

    def transform ( t ):
        """ Transform expression tree t to have value entries and operator leaves .

          >>> seven = Tree ( ’+ ’ , [ Tree ( ’* ’ , [ Tree (2) , Tree (3)]) , Tree (1)])
          >>> transform ( seven )
          7
          >>> seven
          Tree (7 , [ Tree (+) , Tree (6 , [ Tree (*) , Tree (2) , Tree (3)]) , Tree (1)])
          """

          if t . branches :

                 args = []

                 for b in t . branches :


                         args . append ( _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ )


                 t . branches = _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


                 t . entry = _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


          return _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


8


    4. (12 points)    Lazy Sunday

    (a) (4 pt) A flat-map operation maps a function over a sequence and flattens the result. Implement the flat_map
        method of the FlatMapper class. You may use at most 3 lines of code, indented however you choose.
         class FlatMapper :

              """ A FlatMapper takes a function fn that returns an iterable value . The
              flat_map method takes an iterable s and returns a generator over all values
              in the iterables returned by calling fn on each element of s .

              >>> stutter = lambda x : [x , x ]
              >>> m = FlatMapper ( stutter )
              >>> g = m . flat_map ((2 , 3 , 4 , 5))
              >>> type ( g )
              < class ’ generator ’>
              >>> list ( g )
              [2 , 2 , 3 , 3 , 4 , 4 , 5 , 5]
              """

              def __init__ ( self , fn ):


                     self . fn = fn


              def flat_map ( self , s ):


                     ______________________________________________________________________


                     ______________________________________________________________________


                     ______________________________________________________________________



    (b) (2 pt) Define cycle that returns a Stream repeating the digits 1, 3, 0, 2, and 4. Hint: (3+2)%5 equals 0.
         def cycle ( start =1):
             """ Return a stream repeating 1 , 3 , 0 , 2 , 4 forever .

              >>> first_k ( cycle () , 12) # Return the first 12 elements as a list
              [1 , 3 , 0 , 2 , 4 , 1 , 3 , 0 , 2 , 4 , 1 , 3]
              """

              def compute_rest ():


                     return _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


              return Stream ( _____________________________ , _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ )


                                                                                                                                               9


(c) (4 pt) Implement the Scheme procedure directions, which takes a number n and a symbol sym that is
    bound to a nested list of numbers. It returns a Scheme expression that evaluates to n by repeatedly applying
    car and cdr to the nested list. Assume that n appears exactly once in the nested list bound to sym.
    Hint: The implementation searches for the number n in the nested list s that is bound to sym. The returned
    expression is built during the search. See the tests at the bottom of the page for usage examples.
    ( define ( directions n sym )

          ( define ( search s exp )

               ; Search an expression s for n and return an expression based on exp .


               ( cond (( number ? s ) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ )


                          (( null ? s ) nil )


                          ( else ( search - list s exp ))))


          ( define ( search - list s exp )

               ; Search a nested list s for n and return an expression based on exp .


               ( let (( first _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ )


                          ( rest       _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ))


                        ( if ( null ? first ) rest first )))


          ( search ( eval sym ) sym ))

    ( define a ’ (1 (2 3) ((4))))
    ( directions 1 ’a )
    ; expect ( car a )
    ( directions 2 ’a )
    ; expect ( car ( car ( cdr a )))
    ( define b ’ ((3 4) 5))
    ( directions 4 ’b )
    ; expect ( car ( cdr ( car b )))




(d) (2 pt) What expression will (directions 4 ’a) evaluate to?


10


     5. (18 points)     Basis Loaded
       Ben Bitdiddle notices that any positive integer can be expressed as a sum of powers of 2. Some examples:
                                             11 = 8 + 2 + 1
                                             23 = 16 + 4 + 2 + 1
                                             24 = 16 + 8
                                             45 = 32 + 8 + 4 + 1
                                          2014 = 1024 + 512 + 256 + 128 + 64 + 16 + 8 + 4 + 2
       A basis is a linked list of decreasing integers (such as powers of 2) with the property that any positive integer
       n can be expressed as the sum of elements in the basis, starting with the largest element that is less than or
       equal to n.
     (a) (4 pt) Implement sum_to, which takes a positive integer n and a linked list of decreasing integers basis. It
         returns a linked list of elements of the basis that sum to n, starting with the largest element of basis that
         is less than or equal to n. If no such sum exists, raise an ArithmeticError. Each number in basis can
         only be used once (or not at all). The Link class is described on your Midterm 2 Study Guide.
          def sum_to (n , basis ):
              """ Return elements of linked list basis that sum to n .

               >>> twos = Link (32 , Link (16 , Link (8 , Link (4 , Link (2 , Link (1))))))
               >>> sum_to (11 , twos )
               Link (8 , Link (2 , Link (1)))
               >>> sum_to (23 , twos )
               Link (16 , Link (4 , Link (2 , Link (1))))
               >>> sum_to (24 , twos )
               Link (16 , Link (8))
               >>> sum_to (45 , twos )
               Link (32 , Link (8 , Link (4 , Link (1))))
               """


               if _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ :


                      return Link . empty


               elif _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ :


                      raise ArithmeticError


               elif basis . first > n :


                      return sum_to (n , basis . rest )


               else :


                      return _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


                                                                                                             11


(b) (6 pt) Cross out as many lines as possible in the implementation of the FibLink class so that all doctests
    pass. A FibLink is a subclass of Link that contains decreasing Fibonacci numbers. The up_to method
    returns a FibLink instance whose first element is the largest Fibonacci number that is less than or equal to
    positive integer n.
    class FibLink ( Link ):
        """ Linked list of Fibonacci numbers .

          >>> ten = FibLink (2 , FibLink (1)). up_to (10)
          >>> ten
          Link (8 , Link (5 , Link (3 , Link (2 , Link (1)))))
          >>> ten . up_to (1)
          Link (1)
          >>> six , thirteen = ten . up_to (6) , ten . up_to (13)
          >>> six
          Link (5 , Link (3 , Link (2 , Link (1))))
          >>> thirteen
          Link (13 , Link (8 , Link (5 , Link (3 , Link (2 , Link (1))))))
          """
          successor = self . first + self . rest
          @property
          def successor ():
          def successor ( self ):
               return first + rest . first
               return self . first + self . rest . first

          def up_to ( n ):
          def up_to ( self , n ):
              while self . first > n :
                   self = self . rest . first
                   self = rest
                   self . first = self . rest . first
              if self . first == n :
                   return self
              elif self . first > n :
                   return self . up_to ( n )
                   return self . rest . up_to ( n )
              elif self . successor > n :
              elif self . first < n :
                   return self
              else :
                   return FibLink ( self . successor ( self ) , self ). up_to ( n )
                   return FibLink ( self . successor , self ). up_to ( n )
                   return FibLink ( self . successor ( self ) , self . rest ). up_to ( n )
                   return FibLink ( self . successor , self . rest ). up_to ( n )


(c) (2 pt) Circle the ⇥ expression below that describes the number of p
                                                                      calls made to FibLink.up_to when
    evaluating FibLink(2, FibLink(1)).up_to(n). The constant is 1+2 5 = 1.618...


                       ⇥(1)          ⇥(log n)           ⇥(n)           ⇥(n2 )          ⇥( n )


                        2                                 3                                                       *               2                 3
12


     (d) (2 pt) Alyssa P. Hacker remarks that Fibonacci numbers also form a basis. How many total calls to
         FibLink.up_to will be made while evaluating all the doctests of the fib_basis function below? Assume
         that sum_to and FibLink are implemented correctly. Write your answer in the box.
         def fib_basis ():
             """ Fibonacci basis with caching .

               >>> r = fib_basis ()
               >>> r (11)
               Link (8 , Link (3))
               >>> r (23)
               Link (21 , Link (2))
               >>> r (24)
               Link (21 , Link (3))
               >>> r (45)
               Link (34 , Link (8 , Link (3)))
               """
               fibs = FibLink (2 , FibLink (1))
               def represent ( n ):
                    nonlocal fibs
                    fibs = fibs . up_to ( n )
                    return sum_to (n , fibs )
               return represent
     (e) (4 pt) Implement fib_sums, a function that takes positive integer n and returns the number of ways that n
         can be expressed as a sum of unique Fibonacci numbers. Assume that FibLink is implemented correctly.
         def fib_sums ( n ):
             """ The number of ways n can be expressed as a sum of unique Fibonacci numbers .

              >>>   fib_sums (9)            # 8+1 , 5+3+1
              2
              >>>   fib_sums (12) # 8+3+1
              1
              >>>   fib_sums (13) # 13 , 8+5 , 8+3+2
              3
              """
              def   sums (n , fibs ):
                    """ Ways n can be expressed as a sum of elements in fibs . """

                    if n == 0:

                            return 1

                    elif _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ :

                            return 0

                    a = __________________________________________________________________


                    b = __________________________________________________________________

                    return a + b

               return sums (n , FibLink (2 , FibLink (1)). up_to ( n ))


                                                                                                                                              13


6. (8 points)    Sequels
  Assume that the following table of movie ratings has been created.
   create table ratings as
     select " The Matrix " as title ,                             9 as rating union                           Correct output
     select " The Matrix Reloaded " ,                             7           union                            Judgment Day
     select " The Matrix Revolutions " ,                          5           union                             Terminator
     select " Toy Story " ,                                       8           union                             The Matrix
     select " Toy Story 2 " ,                                     8           union                              Toy Story
     select " Toy Story 3 " ,                                     9           union                             Toy Story 2
     select " Terminator " ,                                      8           union                             Toy Story 3
     select " Judgment Day " ,                                    9           union
     select " Rise of the Machines " ,                            5;

  The correct output table for both questions below happens to be the same. It appears above to the right for
  your reference. Do not hard code your solution to work only with this table! Your implementations
  should work correctly even if the contents of the ratings table were to change.

   (a) (2 pt) Select the titles of all movies that have a rating greater than 7 in alphabetical order.




   (b) (6 pt) Select the titles of all movies for which at least 2 other movies have the same rating. The results
       should appear in alphabetical order. Repeated results are acceptable. You may only use the SQL features
       introduced in this course.
       with

          groups ( name , score , n ) as (


              select _____________ , _________________ , ___________ from ratings union


              select _____________ , _________________ , ________ from groups , ratings


                 where _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

          )


       select title from _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


          where _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


          order by _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ;


14


     Appendix: Pair and nil Implementations
     This page does not contain a question. These classes were originally defined in scheme reader.py.
     class Pair :
         """ A pair has two instance attributes : first and second . For a Pair to be
         a well - formed list , second is either a well - formed list or nil . Some
         methods only apply to well - formed lists .

          >>> s = Pair (1 , Pair (2 , nil ))
          >>> s
          Pair (1 , Pair (2 , nil ))
          >>> print ( s )
          (1 2)
          """
          def __init__ ( self , first , second ):
               self . first = first
               self . second = second

          def __repr__ ( self ):
              return " Pair ({0} , {1}) " . format ( repr ( self . first ) , repr ( self . second ))

          def __str__ ( self ):
              s = " ( " + str ( self . first )
              second = self . second
              while isinstance ( second , Pair ):
                  s += " " + str ( second . first )
                  second = second . second
              if second is not nil :
                  s += " . " + str ( second )
              return s + " ) "

     class nil :
         """ The empty list """

          def __repr__ ( self ):
              return " nil "

          def __str__ ( self ):
              return " () "

          def __len__ ( self ):
              return 0

          def __getitem__ ( self , k ):
              if k < 0:
                  raise IndexError ( " negative index into list " )
              raise IndexError ( " list index out of bounds " )

          def map ( self , fn ):
              return self

     nil = nil () # Assignment hides the nil class ; there is only one instance


                15


Scratch Paper


16


     Scratch Paper


                17


Scratch Paper


18


     Scratch Paper


CS 61A Midterm 1 Study Guide – Page 1
                                                                                                                                        Pure Functions
                                                                                                          208
       Import statement
                                                                                mul(add(2, mul(4, 6)), add(3, 5))                           -2     abs(number):
                                                                                                                                                                                                                        2
                                       Name               Value
                                                                        mul                26                                 8          2, 10     pow(x, y):
     Assignment statement                     Binding                           add(2, mul(4, 6))                       add(3, 5)                                                                                       1024

Code (left):                           Frames (right):                                                                                  Non-Pure Functions
                                                                        add     2               24                add         3     5
Statements and expressions             A name is bound to a value
Red arrow points to next line.                                                            mul(4, 6)                                         -2     print(...):
Gray arrow points to the line          In a frame, there is at most                                                                                                                                                     None
just executed                          one binding per name
                                                                                    mul         4           6                                       display “-2”



                                                                                      Formal parameter                                    Compound statement
                                              Built-in function                                                            Return                                                       Clause
                                                                       Defining:
                                                                                                                         expression
                                                                                    >>> def square( x ):
                                                                                                                                          <header>:
                                                                            Def                          return mul(x, x)                     <statement>
 Intrinsic name of                                                                                                                                            Suite
                                                                         statement                                                            <statement>
  function called
                                                                                                     Body (return statement)                  ...
                                                        User-defined                                                                      <separating header>:
                                    Local frame           function                                                                            <statement>
                                                                       Call expression:         square(2+2) operand: 2+2                      <statement>
   Formal parameter                                                                                                                           ...
                                                                                                            argument: 4
       bound to                    Return value is                                                                                        ...
       argument                                                        operator: square
                                   not a binding!                      function: func square(x)
                                                                                                                                                        def abs_value(x):
                                                                       Calling/Applying:                                                         !
                                                                                                     4     square( x ):                  1 statement,
                                                                                                                                                            if x > 0:
                                                                                                                                         3 clauses,
                                                                                 Argument                                                                       return x
                                   2                                                                            return mul(x, x) 16      3 headers,
                                                                                                                                                            elif x == 0:
                                                                                                                                         3 suites,
                                                                                 Intrinsic name                                                                 return 0
                                                                                                                     Return value        2 boolean
                                                                                                                                                            else:
                                                                                                                                           contexts
  A name evaluates to                                                                                                                                           return -x
  the value bound to
  that name in the                                                                                          “y” is
  earliest frame of                                                                                       not found
  the current                      1
  environment in which                                                                                               2
  that name is found.                                                                                       Error


Evaluation rule for call expressions:
                                                                                                                                             • An environment is a
                                                                                                                                                 sequence of frames
 1.Evaluate the operator and operand subexpressions.
 2.Apply the function that is the value of the operator                                                                                      • An environment for a
   subexpression to the arguments that are the values of the                                                                                     non-nested function
   operand subexpressions.                                                                                                                       (no def within def)
                                                                                                                     1
                                                                                                                                                 consists of one local
Applying user-defined functions:                                                                                                                 frame, followed by the
                                                                                                           “y” is                                global frame
 1.Create a new local frame with the same parent as the
                                                                                                         not found
   function that was applied.
 2.Bind the arguments to the function's formal parameter
   names in that frame.
 3.Execute the body of the function in the environment                                                                    1
   beginning at that frame.                                                                                               A
Execution rule for def statements:
 1.Create a new function value with the specified name,                                              B                    2
   formal parameters, and function body.                                        A                                         B
 2.Its parent is the first frame of the current environment.                                                              1
 3.Bind the name of the function to the function value in the




                                                                                                                                                                                                                        argument value or returns a function as a return value
                                                                                                                                                                                                                        Higher-order function: A function that takes a function as an
                                                                        A call expression and the body

                                                                                                                                                                function bodies are bound to names in the local frame
                                                                                                                                                                Nested def statements: Functions defined within other
   first frame of the current environment.                              of the function being called
Execution rule for assignment statements:                               are evaluated in different
 1.Evaluate the expression(s) on the right of the equal sign.           environments
 2.Simultaneously bind the names on the left to those values,
   in the first frame of the current environment.
                                                                       def fib(n):
Execution rule for conditional statements:                             hof.py
                                                                           """Compute the nth Fibonacci number, for N >= 1."""
 Each clause is considered in order.                                       pred, curr = 0, 1   # Zeroth and first Fibonacci numbers
                                                                           k = 1               # curr is the kth Fibonacci number
 1.Evaluate the header's expression.                                          return total
                                                                           while k < n:
 2.If it is a true value, execute the suite, then skip the                     pred, curr = curr, pred + curr
 remaining clauses in the statement.                                   def identity(k):
                                                                               k = k + 1
Evaluation rule for or expressions:                                        return curr
                                                                           return k
 1.Evaluate the subexpression <left>.
 2.If the result is a true value v, then the expression                                                                     Function of a single
   evaluates to v.                                                     def cube(k):                                      argument (not called term)
 3.Otherwise, the expression evaluates to the value of the                 return pow(k, 3)
   subexpression <right>.                                                                                                 A formal parameter that
Evaluation rule for and expressions:                                   def summation(n, term):will be bound to a function
 1.Evaluate the subexpression <left>.                                      """Sum the first n terms of a sequence.
 2.If the result is a false value v, then the expression
   evaluates to v.
 3.Otherwise, the expression evaluates to the value of the
                                                                              >>> summation(5, cube)
   subexpression <right>.                                                     225
                                                                              """               The cube function is passed
Evaluation rule for not expressions:                                                               as an argument value
 1.Evaluate <exp>; The value is True if the result is a false                 total, k = 0, 1
   value, and False otherwise.                                                while k <= n:
Execution rule for while statements:                                              total, k = total + term(k), k + 1
 1. Evaluate the header’s expression.                                         return total
 2. If it is a true value, execute the (whole) suite, then                                                               The function bound to term
                                                                          0 + 13 + 23 + 33 + 43 + 55
 return to step 1.                                                     def pi_term(k):            gets called here
                                                                           return 8 / (k * 4 − 3) / (k * 4 − 1)

                                                                       # Local function definitions; returning functions


CS 61A Midterm 1 Study Guide – Page 2
                                                                                                                            def square(x):
square = lambda x,y: x * y
                                                                                    square = lambda x: x * x       VS           return x * x
                                  Evaluates to a function.
                                    No "return" keyword!                           • Both create a function with the same domain, range, and behavior.
         A function
             with formal parameters x and y                                        • Both functions have as their parent the environment in which they
                  that returns the value of "x * y"                                  were defined.

                Must be a single expression                                        • Both bind that function to the name square.

                                                                                   • Only the def statement gives the function an intrinsic name.
                      A function that returns a function
def make_adder(n):
    """Return a function that takes one argument k and returns k + n.
!                                                                                  When a function is defined:
    >>> add_three = make_adder(3)     The name add_three is                        1. Create a function value: func <name>(<formal parameters>)
    >>> add_three(4)                   bound to a function                         2. Its parent is the current frame.
    7
    """                    A local
    def adder(k):       def statement
        return k + n                                                               3. Bind <name> to the function value in the current frame
    return adder        Can refer to names in                                         (which is the first frame of the current environment).
                        the enclosing function                                     When a function is called:
                                                                                    1. Add a local frame, titled with the <name> of the function being
• Every user-defined function has                                                      called.
 a parent frame (often global)                                                      2. Copy the parent of the function to the local frame: [parent=<label>]
• The parent of a function is the                                                   3. Bind the <formal parameters> to the arguments in the local frame.
 frame in which it was defined                                                      4. Execute the body of the function in the environment that starts with
                                                 A function’s signature
• Every local frame has a parent                 has all the information               the local frame.
  frame (often global)
                                                 to create a local frame
• The parent of a frame is the
  parent of the function called
                              3




Nested
 def
                              2




                              1
                                                                                                                            •w
def curry2(f):!
    """Returns a function g such that g(x)(y) returns f(x, y)."""!
    def g(x):!
        def h(y):!
             return f(x, y)! Currying: Transforming a multi-argument
        return h!            function into a single-argument,
    return g                 higher-order function.

Anatomy of a recursive function:
• The def statement header is similar to other functions
• Conditional statements check for base cases
• Base cases are evaluated without recursive calls
• Recursive cases are evaluated with recursive calls
def sum_digits(n):!
  """Return the sum of the digits of positive integer n."""!
  if n < 10:!
      return n!                                                                               Is fact implemented correctly?
  else:!                                                                                      1.   Verify the base case.
      all_but_last, last = n // 10, n % 10!                                                   2.   Treat fact as a functional abstraction!
      return sum_digits(all_but_last) + last                                                  3.   Assume that fact(n-1) is correct.
                                                                                              4.   Verify that fact(n) is correct,
                                                                                                   assuming that fact(n-1) correct.



                                                  • Each cascade frame is
                                                    from a different call
                                                    to cascade.
                                                                                   • Recursive decomposition:      def count_partitions(n, m):!
                                                  • Until the Return value           finding simpler instances of      if n == 0:!
                                                    appears, that call has           a problem.                            return 1!
                                                    not completed.                 • E.g., count_partitions(6, 4)      elif n < 0:!
                                                                                   • Explore two possibilities:            return 0!
                                                  • Any statement can                • Use at least one 4              elif m == 0:!
                                                    appear before or after           • Don't use any 4                     return 0!
                                                    the recursive call.            • Solve two simpler problems:       else:!
                                                                                     • count_partitions(2, 4)              with_m = count_partitions(n-m, m) !
                                                                                     • count_partitions(6, 3)              without_m = count_partitions(n, m-1)!
                                                                                   • Tree recursion often involves         return with_m + without_m
                                                                                     exploring different choices.
                                            n:    0, 1, 2, 3, 4, 5, 6,   7,   8,
         def inverse_cascade(n):
1            grow(n)
                                       fib(n):    0, 1, 1, 2, 3, 5, 8, 13, 21,
                                                                                   from operator import floordiv, mod
12           print(n)
                                      def fib(n):!                                 def divide_exact(n, d):
             shrink(n)
123                                       if n == 0:!
                                              return 0!                            !
                                                                                       """Return the quotient and remainder of dividing N by D.

1234     def f_then_g(f, g, n):
             if n:
                                          elif n == 1:!
                                              return 1!
                                                                                       >>> q, r = divide_exact(2012, 10)   Multiple assignment
                                                                                       >>> q                                   to two names
123              f(n)                     else:!
                                              return fib(n-2) + fib(n-1)               201
                 g(n)
12                                                                                     >>> r
                                                                                       2
1        grow =   lambda n: f_then_g(grow, print, n//10)
         shrink = lambda n: f_then_g(print, shrink, n//10)
                                                                                       """                                  Multiple return values,
                                                                                                                              separated by commas
                                                                                       return floordiv(n, d), mod(n, d)


    CS 61A Midterm 2 Study Guide — Page 1

    Numeric types in Python:                        List comprehensions:                                                                                                                                List & dictionary mutation:
    !
    >>> type(2)            Represents                          [<map exp> for <name> in <iter exp> if <filter exp>]                                                                                     >>> a = [10]             >>> a = [10]
    <class 'int'>           integers                                                                                                                                                                    >>> b = a                >>> b = [10]
                                                                   Short version: [<map exp> for <name> in <iter exp>]
    !                       exactly                                                                                                                                                                     >>> a == b               >>> a == b
    >>> type(1.5)                                   A combined expression that evaluates to a list using this                                                                                           True                     True
    <class 'float'>                                 evaluation procedure:                                                                                                                               >>> a.append(20)         >>> b.append(20)
                         Represents real
    !                                               1. Add a new frame with the current frame as its parent                                                                                             >>> a == b               >>> a
                             numbers
    >>> type(1+1j)                                  2. Create an empty result list that is the value of the                                                                                             True                     [10]
                          approximately
    <class 'complex'>                                  expression                                                                                                                                       >>> a                    >>> b
                                                                                                                                                                                                        [10, 20]                 [10, 20]
                                                    3. For each element in the iterable value of <iter exp>:
    Functional pair implementation:                                                                                                                                                                     >>> b                    >>> a == b
                                                      A. Bind <name> to that element in the new frame from step 1
                                                                                                                                                                                                        [10, 20]                 False
                                                      B. If <filter exp> evaluates to a true value, then add
    def pair(x, y):                                      the value of <map exp> to the result list                                                                                                      >>> nums = {'I': 1.0, 'V': 5, 'X': 10}
        """Return a functional pair."""                                                                                                                                                                 >>> nums['X']
        def get(index):                              def apply_to_all(map_fn, s):                                                                                                                       10
            if index == 0:     This function             """Apply map_fn to each element of s.                                                                                0, 1, 2, 3, 4             >>> nums['I'] = 1
                return x        represents a         !                                                                                                                                                  >>> nums['L'] = 50
            elif index == 1:        pair                                    >>> apply_to_all(lambda x: x*3, range(5))                                                              λx: x*3              >>> nums
                return y                                                    [0, 3, 6, 9, 12]                                                                                                            {'X': 10, 'L': 50, 'V': 5, 'I': 1}
        return get                                                          """                                                                                                                         >>> sum(nums.values())
                                                                            return [map_fn(x) for x in s]                                                                     0, 3, 6, 9, 12            66
                            Constructor is a                                                                                                                                                            >>> dict([(3, 9), (4, 16), (5, 25)])
                          higher-order function      def keep_if(filter_fn, s):                                                                                                                         {3: 9, 4: 16, 5: 25}
    def select(p, i):
                                                         """List elements x of s for which                                                                                    0, 1, 2, 3, 4,            >>> nums.get('A', 0)
        """Return element i of pair p."""
                                                         filter_fn(x) is true.                                                                                                5, 6, 7, 8, 9             0
        return p(i)
                                                     !
                         Selector defers to                                                                                                                                                             >>> nums.get('V', 0)
                                                                            >>> keep_if(lambda x: x>5, range(10))                                                                  λx: x>5              5
    >>> p = pair(1, 2)    the object itself
                                                                            [6, 7, 8, 9]                                                                                                                >>> {x: x*x for x in range(3,6)}
    >>> select(p, 0)                                                        """
                                                                                                                                                                                  6, 7, 8, 9            {3: 9, 4: 16, 5: 25}
    1                                                                       return [x for x in s if filter_fn(x)]
    >>> select(p, 1)                                                                                                                                                                                    >>> suits = ['coin', 'string', 'myriad']
    2                                                def reduce(reduce_fn, s, initial):                                                                                                                 >>> original_suits = suits
                                                         """Combine elements of s pairwise using reduce_fn,                                                                                             >>> suits.pop()
Lists:                                                   starting with initial.                                                                                                                         'myriad'
                                                                                          16,777,216                                                                                                    >>> suits.remove('string')
>>> digits = [1, 8, 2, 8]                                """




                                                                                                                                                                                               [
>>> len(digits)                                          r = initial                                                                                                                                    >>> suits.append('cup')
4                                                        for x in s:                pow       64                                                                                             4          >>> suits.extend(['sword', 'club'])
                digits                                       r = reduce_fn(r, x)                                                                                                                        >>> suits[2] = 'spade'
>>> digits[3]
8                                                        return r                    pow       4            3                                                                                           >>> suits
                                                                                                                                                                                                        ['coin', 'cup', 'spade', 'club']
>>> [2, 7] + digits * 2                                                                                                                                                                                 >>> suits[0:2] = ['heart', 'diamond']
[2, 7, 1, 8, 2, 8, 1, 8, 2, 8]                       reduce(pow, [1, 2, 3, 4], 2)                                                                           pow       2             2
                                                                                                                                                                                                        >>> suits
>>> pairs = [[10, 20], [30, 40]]                                                                                                                                                                        ['heart', 'diamond', 'spade', 'club']
                                                                                                                                                              pow     2       1
>>> pairs[1]                                                                                                                                                                                            >>> original_suits
                                                                                                                                                                                                        ['heart', 'diamond', 'spade', 'club']
                                                                                                                                                                       [
[30, 40]
                pairs
>>> pairs[1][0]                                   Type dispatching: Look up a cross-type implementation of an
                                                                                                                                                                                                        Identity:
30                                                operation based on the types of its arguments
                                                                                                                                                                                                        <exp0> is <exp1>
                                                  Type coercion: Look up a function for converting one type to
                                                                                                                                                                                                        evaluates to True if both <exp0> and
Executing a for statement:                        another, then apply a type-specific implementation.
                                                                                                                                                                                                        <exp1> evaluate to the same object
for <name> in <expression>:                                                                                                         (bn )   Exponential growth.        Recursive fib takes              Equality:
                                                            means that there are positive




    <suite>
                                                            constants k1 and k2 such that




                                                                                                                                                                                                        <exp0> == <exp1>
                                                                                                   for all n larger than some m




                                                                                                                                                                              1+ 5
                                                                                            k2 · f (n)




1. Evaluate the header <expression>,                                                                                                             n                        =              1.61828        evaluates to True if both <exp0> and
                                                                                                                                             (       ) steps, where
   which must yield an iterable value                                                                                                                                           2                       <exp1> evaluate to equal values
   (a sequence)                                                                                                                             Incrementing the problem scales R(n)
                                                                                                                                                                                                        Identical objects are always equal values
2. For each element in that sequence,                                                                                                       by a factor
                                                                                                                                  ⇥(n2 )    Quadratic growth. E.g., overlap                             You can copy a list by calling the list
   in order:
                                                                                                                                            Incrementing n increases R(n) by the                        constructor or slicing the list from the
  A. Bind <name> to that element in
                                                                                            R(n)
                                                  (f (n))




                                                                                                                                            problem size n                                              beginning to the end.
     the current frame
  B. Execute the <suite>                                                                                                                                                                               Constants: Constant terms do not affect
                                                                                                                                     (n)    Linear growth.        E.g., factors or exp                 the order of growth of a process
    Unpacking in a                                                                                                                                                                                                                         1
                                                                                            k1 · f (n)




                            A sequence of                                                                                         (log n)   Logarithmic growth. E.g., exp_fast                          ⇥(n)        ⇥(500 · n)       ⇥(       · n)
                                                  R(n) =




    for statement:      fixed-length sequences                                                                                                                                                                                            500
                                                                                                                                            Doubling the problem only increments R(n)                  Logarithms: The base of a logarithm does
                                                                                                                                     (1)    Constant. The problem size doesn't matter                  not affect the order of growth of a process
>>> pairs=[[1, 2], [2, 2], [3, 2], [4, 4]]
>>> same_count = 0                                                                                                                                                                                      ⇥(log2 n)   ⇥(log10 n)       ⇥(ln n)
                                                                                                                                                                                            Nesting: When an inner process is repeated
          A name for each element in a                                                                                                                                                      for each step in an outer process,multiply
             fixed-length sequence                                                                                                                                                          the steps in the outer and inner processes
>>> for x, y in pairs:                                                                                                                                                                      to find the total number of steps
                                                                                                                                                         >>> withdraw = make_withdraw(100)
...     if x == y:                                                                                                                                                                          def overlap(a, b):
                                                                                                                                                         >>> withdraw(25)
...         same_count = same_count + 1                                                                                                                  75                                      count = 0
                                                                                                                                                                                                                      Outer: length of a
!                                                                                                                                                        >>> withdraw(25)                        for item in a:
                                                           The parent                                                                                                                                if item in b:
>>> same_count                                           frame contains                                                                                  50
2                                                                                                                                                        def make_withdraw(balance):                      count += 1 Inner: length of b
                                                         the balance of                                                                                                                          return count
                                                            withdraw                                                                                        def withdraw(amount):
        ..., -3, -2, -1, 0, 1, 2, 3, 4, ...                                                                                                                      nonlocal balance           If a and b are both length n,
                                                                                                                                                                 if amount > balance:       then overlap takes ⇥(n2 ) steps
                                                                                                                                                                     return 'No funds'      Lower-order terms: The fastest-growing part
                                                          Every call
                                                                                                                                                                 balance = balance - amount of the computation dominates the total
                                                         decreases the
                range(-2, 2)                                                                                                                                     return balance              ⇥(n2 ) ⇥(n2 + n) ⇥(n2 + 500 · n + log2 n + 1000)
                                                         same balance
                                                                                                                                                             return withdraw
    Length: ending value - starting value
    Element selection: starting value + index                                                                                                               Status                   x = 2         Effect
                                                                                                                                                          •No nonlocal statement                 Create a new binding from name "x" to number 2
    >>> list(range(-2, 2))
                                                                                                                                                          •"x" is not bound locally              in the first frame of the current environment
                               List constructor
    [-2, -1, 0, 1]                                                                                                                                        •No nonlocal statement                 Re-bind name "x" to object 2 in the first frame
    !                                               Strings as sequences:                                                                                 •"x" is bound locally                  of the current environment
    >>> list(range(4))      Range with a 0          >>> city = 'Berkeley'
                            starting value          >>> len(city)
                                                                                                                                                          •nonlocal x                            Re-bind "x" to 2 in the first non-local frame of
    [0, 1, 2, 3]
                                                    8
                                                                                                                                                          •"x" is bound in a                     the current environment in which "x" is bound
Membership:               Slicing:                                                                                                                         non-local frame
                                                    >>> city[3]
>>> digits = [1, 8, 2, 8] >>> digits[0:2]           'k'                                                                                                   •nonlocal x
>>> 2 in digits           [1, 8]                                                                                                                          •"x" is not bound in                   SyntaxError: no binding for nonlocal 'x' found
                                                    >>> 'here' in "Where's Waldo?"
True                      >>> digits[1:]                                                                                                                   a non-local frame
                                                    True
>>> 1828 not in digits    [8, 2, 8]                                                                                                                       •nonlocal x
                                                    >>> 234 in [1, 2, 3, 4, 5]
True
                           Slicing creates          False                                                                                                 •"x" is bound in a                     SyntaxError: name 'x' is parameter and nonlocal
                                                    >>> [2, 3, 4] in [1, 2, 3, 4]                                                                          non-local frame
                             a new object
                                                    False                                                                                                 •"x" also bound locally


CS 61A Midterm 2 Study Guide — Page 2

Linked list data abstraction:                                                 Python object system:
 empty = 'empty'           def partitions(n, m):                              Idea: All bank accounts have a balance and an account holder;
 !                             """Return a linked list of partitions          the Account class should add those attributes to each of its instances
 def link(first, rest):        of n using parts of up to m.                     A new instance is      >>> a = Account('Jim')
     return [first, rest]      Each partition is a linked list.                created by calling a    >>> a.holder
 !                             """                                                    class            'Jim'
 def first(s):                 if n == 0:                                                              >>> a.balance           An account instance
     return s[0]                   return link(empty, empty)                                           0
 !                             elif n < 0:                                    When a class is called:                     balance: 0     holder: 'Jim'
 def rest(s):                      return empty                               1.A new instance of that class is created:
     return s[1]               elif m == 0:                                   2.The __init__ method of the class is called with the new object as its first
 !                                 return empty                                 argument (named self), along with any additional arguments provided in the
 def len_link(s):              else:                                            call expression.
     x = 0                         # Do I use at least one m?                                     class Account:
     while s != empty:             yes = partitions(n-m, m)                                           def __init__(self, account_holder):
         s, x = rest(s), x+1       no = partitions(n, m-1)                     __init__ is called a       self.balance = 0
     return x                      add_m = lambda s: link(m, s)                    constructor            self.holder = account_holder
 !                                 yes = apply_to_all_link(add_m, yes)                                def deposit(self, amount):
 def getitem_link(s, i):           return extend(yes, no)                                                 self.balance = self.balance + amount
     while i > 0:                                                                                         return self.balance
                                                                               self should always be
         s, i = rest(s), i - 1                                                                        def withdraw(self, amount):
                                                                              bound to an instance of
     return first(s)                                                                                      if amount > self.balance:
                                                                              the Account class or a
 !                                                                                                            return 'Insufficient funds'
                                                                                subclass of Account
 def extend(s, t):                                                                                        self.balance = self.balance - amount
     assert is_link(s) and is_link(t)                                                                     return self.balance
     if s == empty:
         return t                                                                                     >>> type(Account.deposit)
     else:                                                                     Function call: all     <class 'function'>
         return link(first(s), extend(rest(s), t))                              arguments within      >>> type(a.deposit)
 !                                                                                parentheses         <class 'method'>
 def apply_to_all_link(f, s):
     if s == empty:                                                                                   >>> Account.deposit(a, 5)
                                                                               Method invokation:
         return s                                                                                     10
                                                                               One object before
     else:                                                                                            >>> a.deposit(2)
                                                                               the dot and other                                     Call expression
         return link(f(first(s)), apply_to_all_link(f, rest(s)))                                      12
                                                                                arguments within
                                                                                  parentheses
                            link(1, link(2, link(3, link(4, empty)                                         Dot expression
           A linked list           represents the sequence
             is a pair                  1   2   3   4          "empty"
                                                              represents                                <expression> . <name>
                                                              the empty       The <expression> can be any valid Python expression.
                                                                 list         The <name> must be a simple name.
                                                                              Evaluates to the value of the attribute looked up by <name> in the object
                                                                              that is the value of the <expression>.
                                                                              To evaluate a dot expression:
                                                                              1. Evaluate the <expression> to the left of the dot, which yields
                                                                                  the object of the dot expression
       The 0-indexed element of the        The 1-indexed element              2. <name> is matched against the instance attributes of that object;
       pair is the first element of       of the pair is the rest                 if an attribute with that name exists, its value is returned
             the linked list                of the linked list                3. If not, <name> is looked up in the class, which yields a class
                                                                                  attribute value
The result of calling repr on a value is     Memoization:                     4. That value is returned unless it is a function, in which case a
what Python prints in an interactive session                                      bound method is returned instead
                                             def memo(f):
The result of calling str on a value is          cache = {}                    Assignment statements with a dot expression on their left-hand side affect
what Python prints using the print function      def memoized(n):              attributes for the object of that dot expression
 >>> 12e12                                           if n not in cache:        • If the object is an instance, then assignment sets an instance attribute
                          >>> print(today)                cache[n] = f(n)      • If the object is a class, then assignment sets a class attribute
 12000000000000.0         2014-10-13
 >>> print(repr(12e12))                              return cache[n]
                                                 return memoized                        Account class        interest: 0.02 0.04 0.05
 12000000000000.0
                                                                                         attributes          (withdraw, deposit, __init__)
str and repr are both polymorphic; they apply to any object
repr invokes a zero-argument method __repr__ on its argument                      Instance          balance: 0               Instance      balance:    0
                                                                                attributes of       holder:   'Jim'        attributes of   holder:     'Tom'
>>> today.__repr__()                 >>> today.__str__()                         jim_account        interest: 0.08          tom_account
'datetime.date(2014, 10, 13)'        '2014-10-13'
                                                                               >>> jim_account = Account('Jim')              >>> jim_account.interest = 0.08
class Link:           Some zero                                                                                              >>> jim_account.interest
                                                                               >>> tom_account = Account('Tom')
    empty = ()     length sequence                                                                                           0.08
                                                                               >>> tom_account.interest
     def __init__(self, first, rest=empty):                                    0.02                                          >>> tom_account.interest
         self.first = first                                                    >>> jim_account.interest                      0.04
         self.rest = rest           Sequence abstraction special names:        0.02                                          >>> Account.interest = 0.05
     def __getitem__(self, i):                                                 >>> Account.interest = 0.04                   >>> tom_account.interest
         if i == 0:                  __getitem__ Element selection []          >>> tom_account.interest                      0.05
             return self.first                                                 0.04                                          >>> jim_account.interest
         else:                       __len__      Built-in len function        >>> jim_account.interest                      0.08
             return self.rest[i-1]                                             0.04
     def __len__(self):
         return 1 + len(self.rest)     Yes, this call is recursive            class CheckingAccount(Account):
                                                                                  """A bank account that charges for withdrawals."""
class Tree:                                                                       withdraw_fee = 1
    def __init__(self, entry, branches=()):          Built-in isinstance          interest = 0.01
        self.entry = entry                        function: returns True if       def withdraw(self, amount):
        for branch in branches:                    branch has a class that            return Account.withdraw(self, amount + self.withdraw_fee)
            assert isinstance(branch, Tree)       is or inherits from Tree
                                                                                                                      or
        self.branches = list(branches)
                                                                                      return super().withdraw(             amount + self.withdraw_fee)
                                          E: An empty tree
                                                             3
class BinaryTree(Tree):
    empty = Tree(None)                                                         To look up a name in a class:
    empty.is_empty = True                                                      1. If it names an attribute in the class, return the attribute value.
    def __init__(self, entry, left=empty, right=empty): 1        7             2. Otherwise, look up the name in the base class, if there is one.
        Tree.__init__(self, entry, (left, right))                              >>> ch = CheckingAccount('Tom') # Calls Account.__init__
        self.is_empty = False                            E E                   >>> ch.interest     # Found in CheckingAccount
    @property                                                 5      9         0.01
    def left(self):             Bin = BinaryTree                               >>> ch.deposit(20) # Found in Account
                                                            E E    E
        return self.branches[0] t = Bin(3, Bin(1),                             20
    @property                              Bin(7, Bin(5),              11      >>> ch.withdraw(5) # Found in CheckingAccount
    def right(self):                               Bin(9, Bin.empty,           14
        return self.branches[1]                            Bin(11)))) E E


CS 61A Final Exam Study Guide – Page 1                                                      class LetterIter:!                                            >>> a_to_c = LetterIter('a', 'c')!
                                                                                                def __init__(self, start='a', end='e'):!                  >>> next(a_to_c)!
Exceptions are raised with a raise statement.                                                       self.next_letter = start!                             'a'!
                                                                                                    self.end = end!                                       >>> next(a_to_c)!
                            raise <expression>                                              !                                                             'b'!
<expression> must evaluate to a subclass of BaseException or                                           def __next__(self):!                               >>> next(a_to_c)!
an instance of one.                                                                                        if self.next_letter >= self.end:!              Traceback (most recent call last):!
                                                                                                               raise StopIteration!                            ...!
Exceptions are constructed like any other object.                    E.g.,                                 result = self.next_letter!                     StopIteration!
TypeError('Bad argument!')                                                                                 self.next_letter = chr(ord(result)+1)!         !
                                                                                                           return result!                     >>> b_to_k = Letters('b', 'k')!
 try:                                                                                       !                                                 >>> first_iterator =
     <try suite>                                  >>> try:
                                                                                            class Letters:!                                   b_to_k.__iter__()!
 except <exception class> as <name>:                         x = 1/0                            def __init__(self, start='a', end='e'):!      >>> next(first_iterator)!
     <except suite>                                                                                 self.start = start!                       'b'!
 ...                                                   except ZeroDivisionError as e:               self.end = end!                           >>> next(first_iterator)!
                                                             print('handling a', type(e))   !                                                 'c'!
The <try suite> is executed first.                                                               def __iter__(self):!                         >>> second_iterator = iter(b_to_k)!
If, during the course of executing the                       x = 0                                   return LetterIter(self.start, self.end)! >>> second_iterator.__next__()!
<try suite>, an exception is raised                                                         !                                                 'b'!
that is not handled otherwise, and                !                                         def letters_generator(next_letter, end):!         >>> first_iterator.__next__()!
If the class of the exception inherits            handling a <class 'ZeroDivisionError'>         while next_letter < end:!                    'd'!
from <exception class>, then                                                                         yield next_letter!                       !
                                                  >>> x                                              next_letter = chr(ord(next_letter)+1)    >>> for letter in
The <except suite> is executed, with                                                                                                          letters_generator('a', 'e'):!
<name> bound to the exception.                    0
                                                                                              • A generator is an iterator backed             ...     print(letter)!
                                                                                                by a generator function.                      a!
                                for <name> in <expression>:
                                    <suite>                                                   • Each time a generator function is             b!
                                                                                                called, it returns a generator.               c!
     1. Evaluate the header <expression>, which yields an iterable object.                                                                    d
     2. For each element in that sequence, in order:
        A. Bind <name> to that element in the first frame of the current
           environment.                                                                                A table has columns and rows              A column has a name and a type
        B. Execute the <suite>.
     An iterable object has a method __iter__ that returns an iterator.
         >>> counts = [1, 2, 3]!                >>> items = counts.__iter__()!
                                                                                                                  Latitude               Longitude               Name
         >>> for item in counts:!               >>> try:!
                 print(item)!                           while True:!
                                                                                                                    38                     122                  Berkeley
         1!                                                  item = items.__next__()!
                                                                                                                    42                      71                 Cambridge
         2!                                                  print(item)!
         3                                          except StopIteration:!
                                                                                                                    45                      93                Minneapolis
                                                        pass

 class FibIter:!                        >>> fibs = FibIter()!                                                 A row has a value for each column
     def __init__(self):!               >>> [next(fibs) for _ in range(10)]!
         self._next = 0!                [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]                   select [expression] as [name], [expression] as [name], ... ;
         self._addend = 1!                                                                  select [columns] from [table] where [condition] order by [order];
 !
                     "Please don't reference these directly. They may change."
 !                                                                                          create table parents as
        def __next__(self):!                                                                   select "abraham" as parent, "barack" as child union
            result = self._next!                                                               select "abraham"          , "clinton"         union
            self._addend, self._next = self._next, self._addend + self._next!                  select "delano"           , "herbert"         union        E
            return result                                                                      select "fillmore"         , "abraham"         union
                                                                                               select "fillmore"         , "delano"          union
 A stream is a linked list, but the rest
 of the list is computed on demand.
                                                                Streams are lazily             select "fillmore"         , "grover"          union        F
                                                               computed linked lists           select "eisenhower"       , "fillmore";
 Once created, Streams and Rlists can be                                                    create table dogs as
 used interchangeably using first and rest.                                                   select "abraham" as name, "long" as fur union
     class Stream:                                                                            select "barack"         , "short"        union      A        D        G
         """A lazily computed linked list."""                                                 select "clinton"        , "long"         union
         class empty:                                             first      rest             select "delano"         , "long"         union
             def __repr__(self):                                 Stored   Evaluated           select "eisenhower"     , "short"        union
                 return 'Stream.empty'                         explicitly  lazily             select "fillmore"       , "curly"        union   B      C    H
         empty = empty()
                                                                                              select "grover"         , "short"        union
         def __init__(self, first, compute_rest=lambda: Stream.empty):                        select "herbert"        , "curly";
             assert callable(compute_rest), 'compute_rest must be callable.'
                                                                                                                                                    First      Second
             self.first = first                                                             select a.child as first, b.child as second
             self._compute_rest = compute_rest                                                                                                     barack       clinton
                                                                                              from parents as a, parents as b
                                                                                              where a.parent = b.parent and a.child < b.child;    abraham      delano
         @property
         def rest(self):                                                                                                                          abraham       grover
             """Return the rest of the stream, computing it if necessary."""                with                                                   delano       grover
             if self._compute_rest is not None:                                               ancestors(ancestor, descendent) as (
                 self._rest = self._compute_rest()                                              select parent, child from parents union                       ancestor
                 self._compute_rest = None                                                      select ancestor, child                                          delano
             return self._rest                                                                         from ancestors, parents                                 fillmore
     def integer_stream(first=1):
                                                                                                       where parent = descendent
                                                                                              )                                                              eisenhower
         def compute_rest():
             return integer_stream(first+1)                                                 select ancestor from ancestors where descendent="herbert";    a     b       c
         return Stream(first, compute_rest)
                                                                                                create table pythagorean_triples as                                          3          4     5
     def filter_stream(fn, s):                   def map_stream(fn, s):
         if s is Stream.empty:                       if s is Stream.empty:                        with                                                                       5       12       13
             return s                                    return s                                   i(n) as (
         def compute_rest():                         def compute_rest():                              select 1 union select n+1 from i where n < 20                          6          8     10
             return filter_stream(fn, s.rest)            return map_stream(fn, s.rest)              )                                                                        8       15       17
         if fn(s.first):                             return Stream(fn(s.first),                   select a.n as a, b.n as b, c.n as c
             return Stream(s.first, compute_rest)                  compute_rest)                                                                                             9       12       15
                                                                                                         from i as a, i as b, i as c
         else:
             return compute_rest()                                                                       where a.n < b.n and a.n*a.n + b.n*b.n = c.n*c.n;                   12       16       20

     def primes(positives):                                                                                                  Message sequence of a TCP connection
             def not_divisible(x):
                 return x % positives.first != 0
                                                                                                                         Acknowledgement & synchronization request
             def compute_rest():
                 return primes(filter_stream(not_divisible, positives.rest))
             return Stream(positives.first, compute_rest)                                                                              Acknowledgement
                                                                                                                                              ..




     The way in which names are looked up in Scheme and Python is
     called lexical scope (or static scope).                                                                                      Data message from A to B
                                                                                                 Computer A




                                                                                                                                                                                 Computer B




     Lexical scope: The parent of a frame is the environment in                                                                        Acknowledgement
     which a procedure was defined. (lambda ...)
                                                                                                                                              ..




     Dynamic scope: The parent of a frame is the environment in                                                                   Data message from B to A
     which a procedure was called. (mu ...)
                                                                                                                                       Acknowledgement
        > (define f (mu (x) (+ x y)))
                                                                                                                                              ..




        > (define g (lambda (x y) (f (+ x x))))
        > (g 3 7)                                                                                                                    Termination signal
        13
                                                                                                                             Acknowledgement & termination signal
                                                                                                                                       Acknowledgement


                                                                                                                  Expression Trees
                                                                                                                 A basic interpreter has two parts: a parser and an evaluator

                                                                                                                  A basic interpreter   has two parts: a parser and
                                                                                                                            scheme_reader.py                         an evaluator
                                                                                                                                                                 scalc.py
CS 61A Final Exam Study Guide – Page 2                                                                           A basic interpreter has two parts: a parser and an evaluator.
                                                                                                                                      scheme_reader.py                                scalc.py
      Scheme programs consist of expressions, which can be:
                                                                                                                          lines           Parser             expression               Evaluator         value
      • Primitive expressions: 2, 3.3, true, +, quotient, ...
      • Combinations: (quotient 10 2), (not true), ...                                                                     lines          Parser             expression           Evaluator          value
      Numbers are self-evaluating; symbols are bound to values.
      Call expressions have an operator and 0 or more operands.                                                       '(+ 2 2)'                  Pair('+', Pair(2, Pair(2, nil)))                           4

                                                                                                                          '(+ 2 2)'              Pair('+', Pair(2, Pair(2, nil)))                       4
      A combination that is not a call expression is a special form:
      • If expression: (if <predicate> <consequent> <alternative>)                                                '(* (+ 1'
                                                                                                                                                   Pair('*', Pair(Pair('+', ...)))
      • Binding names: (define <name> <expression>)                                                               ''(* (+ (-
                                                                                                                           1' 23)'                                                                          4
                                                                                                                                                              printed as
                                                                                                                                                   Pair('*', Pair(Pair('+', ...)))
      • New procedures: (define (<name> <formal parameters>) <body>)                                              ''          (*
                                                                                                                               (- 423)'
                                                                                                                                    5.6))'                                                              4
                                                                                                                                                    (* (+ 1 (-  23) (*
                                                                                                                                                             printed as 4 5.6)) 10)
                                                                                                                  ''       10)'(* 4 5.6))'
                   > (define pi 3.14)                       > (define (abs x)                                                                       (* (+ 1 (- 23) (* 4 5.6)) 10)
                                                                                                                      '     10)'
                   > (* pi 2)                                   (if (< x 0)
                   6.28                                             (- x)                                             Lines forming
                                                                                                                                                   A number or a Pair with an
                                                                    x))                                               aLines
                                                                                                                        Scheme
                                                                                                                             forming               operator  as aits first
                                                                                                                                                                                                     A number
                                                                                                                      expression                   A number or    Pair with element
                                                                                                                                                                             an
                                                            > (abs -3)                                                 a Scheme
                                                                                                                                                   operator as its first element
                                                                                                                                                                                                   A number
                                                                                                                       expression
                                                            3
                                                                                                                 A Scheme list is written as elements in parentheses:                                               6
      Lambda expressions evaluate to anonymous procedures.                                                                                                                                                      6

        (lambda (<formal-parameters>) <body>)                                                                    (<element0> <element1> ... <elementn>)                               A    Scheme list
      Two equivalent expressions:
        (define (plus4 x) (+ x 4))
        (define plus4 (lambda (x) (+ x 4)))
                                                                             λ                                   Each <element> can be a combination or atom (primitive).
                                                                                                                 (+ (* 3 (+ (* 2 4) (+ 3 5))) (+ (- 10 7) 6))
      An operator can be a combination too:                                                                      The task of parsing a language involves coercing a string
           ((lambda (x y z) (+ x y (square z))) 1 2 3)                                                           representation of an expression to the expression itself.
                                                                                                                 Parsers must validate that expressions are well-formed.
      In the late 1950s, computer scientists used confusing names.
      • cons: Two-argument procedure that creates a pair                                                         A Parser takes a sequence of lines and returns an expression.
      • car: Procedure that returns the first element of a pair
      • cdr: Procedure that returns the second element of a pair                                                                       Lexical                             Syntactic
      • nil: The empty list                                                                                      Lines                                       Tokens                              Expression
                                                                                                                                       analysis                            analysis
      They also used a non-obvious notation for linked lists.
      • A (linked) Scheme list is a pair in which the second element is
        nil or a Scheme list.                                                                                     '(+ 1'                       '(', '+', 1                                Pair('+', Pair(1, ...))
      • Scheme lists are written as space-separated combinations.                                                 '        (- 23)'             '(', '-', 23, ')'                                 printed as
      • A dotted list has an arbitrary value for the second element of the                                        '        (* 4 5.6))'         '(', '*', 4, 5.6, ')', ')'                  (+ 1 (- 23) (* 4 5.6))
        last pair. Dotted lists may not be well-formed lists.
          > (define x (cons 1 2))
          > x
                                                                                                                 • Iterative process                                       • Tree-recursive process
          (1 . 2)                                                                                                • Checks for malformed tokens                             • Balances parentheses
          > (car x)    Not a well-formed list!                                                                   • Determines types of tokens                              • Returns tree structure
          1                                                                                                      • Processes one line at a time                            • Processes multiple lines
          > (cdr x)
          2                                                                                                      Syntactic analysis identifies the hierarchical structure of an
          > (cons 1 (cons 2 (cons 3 (cons 4 nil))))                                                              expression, which may be nested.
          (1 2 3 4)
                                                                                                                 Each call to scheme_read consumes the input tokens for exactly
      Symbols normally refer to values; how do we refer to symbols?                                              one expression.
            > (define a 1)
                                                                                                                 Base case: symbols and numbers
            > (define b 2)   No sign of “a” and “b” in                                                           Recursive call: scheme_read sub-expressions and combine them
            > (list a b)        the resulting value
            (1 2)                                                                                                                                                                                 The structure
                                                                                                                      Base cases:                                                         Eval
      Quotation is used to refer to symbols directly in Lisp.                                                                                                                                     of the Scheme
                                                                                                                      • Primitive values (numbers)
                                                                                                                                                                                                  interpreter
            > (list 'a 'b)                                                                                            • Look up values bound to symbols
            (a b)              Symbols are now values                                                                                                                                                     Creates a new
                                                                                                                      Recursive calls:
            > (list 'a b)                                                                                             • Eval(operator, operands) of call expressions                                    environment each
            (a 2)                                                                                                                                                                                         time a user-
                                                                                                                      • Apply(procedure, arguments)                                                     defined procedure
      Quotation can also be applied to combinations to form lists.                                                    • Eval(sub-expressions) of special forms                                             is applied
            > (car '(a b c))
            a
            > (cdr '(a b c))
            (b c)                                                                                               Requires an                           Base cases:                                           Apply
                                                                                                                environment                           • Built-in primitive procedures
      Dots can be used in a quoted list to specify the second
                                                                                                                 for name
      element of the final pair.                                                                                                                      Recursive calls:
                                                                                                                  lookup
            > (cdr (cdr '(1 2 . 3)))                                                                                                                  • Eval(body) of user-defined procedures
            3
      However, dots appear in the output only of ill-formed lists.
                                                                                                                To apply a user-defined procedure, create a new frame in which
                   > '(1 2 . 3)         1       2 3                                                             formal parameters are bound to argument values, whose parent
                   (1 2 . 3)                                                                                    is the env of the procedure, then evaluate the body of the
                   > '(1 2 . (3 4))     1       2                        3          4           nil             procedure in the environment that starts with this new frame.
                   (1 2 3 4)                                                                                     (define (f s) (if (null? s) '(3) (cons (car s) (f (cdr s)))))
                   > '(1 2 3 . nil)     1       2                        3          nil
                   (1 2 3)                                                                                       (f (list 1 2))
                   > (cdr '((1 2) . (3 4 . (5))))                                                                g: Global frame
                   (3 4 5)                                                                                                                            LambdaProcedure instance [parent=g]
                                                                                                                                      f
class Pair:!                                                             The Calculator language                                                      Pair         Pair
    """A Pair has first and second attributes.                          !has primitive expressions
                                                                                                                 [parent=g]           s                  1            2        nil
!                                                                        and call expressions
         For a Pair to be a well-formed list, !
         second is either a well-formed list or nil. !                                                           [parent=g]           s
                                                     Calculator Expression
         """!
         def __init__(self, first, second):!          (* 3                                                       [parent=g]           s
              self.first = first!                        (+ 4 5)
              self.second = second                       (* 6 7 8))                                             A procedure call that has not yet returned is active. Some
>>> s = Pair(1, Pair(2, Pair(3, nil)))!                                                                         procedure calls are tail calls. A Scheme interpreter should
>>> print(s)!                                                            Expression Tree                        support an unbounded number of active tail calls.
(1 2 3)!                                                                                *                       A tail call is a call expression in a tail context, which are:
>>> len(s)!                                                                                                     • The last body expression in a lambda expression
3!                                                                           3          +             *         • Expressions 2 & 3 (consequent & alternative) in a tail context
>>> print(Pair(1, 2))!                                                                                            if expression
(1 . 2)!                                                                          4         5    6    7     8
>>> print(Pair(1, Pair(2, 3)))!                                                                                 (define (factorial n k)                               (define (length s)
(1 2 . 3)                                                                                                         (if (= n 0) k                                           (if (null? s) 0
                                                                         Representation as Pairs
    first second     first second   first second   first second                                                           (factorial (- n 1)                                (+ 1 (length (cdr s)))))
     *                3                                  nil
                                                                                                                                          (* k n))))
                                                   first second   first second   first second   first second                                                   Not a tail call
                                                     *              6             7               8   nil       (define (length-tail s)
                                                                                                                  (define (length-iter s n)   Recursive call is a tail call
                                    first second   first second   first second                                      (if (null? s) n
                                     +              4              5    nil                                           (length-iter (cdr s) (+ 1 n)) ) )
                                                                                                                  (length-iter s 0) )



```
