# 61a-sp16-final

> [from docs] [Source PDF](https://cs61a.org/resources/sp16/final/61a-sp16-final.pdf); [offline PDF](61a-sp16-final.pdf). Extracted with pdftotext -layout; diagrams and positioning require the PDF. Source wording retained.

```text
CS 61A                  Structure and Interpretation of Computer Programs
Spring 2016                                                     Final Examination (with corrections)


INSTRUCTIONS

  • This exam should have 18 pages. You have 3 hours to complete the exam.
  • The exam is open book, open notes, closed computer, closed calculator. The official CS 61A midterm 1, 2,
    and final study guides will be provided.
  • Mark your answers on the exam itself. We will not grade answers written on scratch paper.




        Last name



        First name



        Student ID number


        BearFacts email (@berkeley.edu)



        If you took the HKN survey, your code.



        Room in which you are taking this
        exam


        TA



        Name of the person to your left



        Name of the person to your right

        I pledge my honor that during this
        examination I have neither given
        nor received assistance. (please
        sign)


2


Reference. Some questions make use of the following class definitions from labs and homework. There is one
difference: we have changed the definition of Link.empty so that it is a kind of Link instead of the empty tuple.

    class Link:
        def __init__(self, first, rest=None):
            # When called as Link(x), resets rest to empty
            if rest is None:
                rest = Link.empty
            self.first = first
            self.rest = rest
        def __repr__(self): ... # (Not shown)

    class EmptyLink(Link):
        def __init__(self):
            pass
    Link.empty = EmptyLink()        # This makes Link.empty a special kind of Link

    class Tree:
        def __init__(self, label, children=()):
            self.label = label
            self.children = list(children)

         def is_leaf(self):
             return not self.children

         def __repr__(self): ... # (Not shown)

    class BinTree:
        empty = ()

         def __init__(self, label, left=empty, right=empty):
             self.label = label
             self.left = left
             self.right = right

    class Stream:
        class empty:
            pass
        empty = empty()

         def __init__(self, first, compute_rest=lambda: Stream.empty):
             self.first, self._compute_rest = first, compute_rest

         @property
         def rest(self):
             if self._compute_rest is not None:
                 self._rest, self._compute_rest = self._compute_rest(), None
             return self._rest


Name:                                                                                                             3


 1. (8 points)    Silence of the Lambdas
    For each of the expressions in the table below, write the output displayed by the interactive Python interpreter
    when the expression is evaluated. The output may have multiple lines. If an error occurs, write “Error”. If
    an expression yields (or prints) a function, write “<Function>”. The first two rows have been provided as
    examples.
    Important: The statements in the table are cumulative—assume that all preceding statements in the table
    have been executed before each entry.
    Assume that python3 has executed the statements on the left initially:

                                                      Expression                             Interactive Output
                                                      pow(2, 3)                              8
                                                                                             4 5
                                                      print(4, 5) + 1
                                                                                             Error

                                                      levine, demme = f(5)
                                                      foster


                                                      demme


 foster = 1                                           tally = demme()
 def f(foster):                                       tally[0]
    hopkins = foster+1
    def g(glenn):
        nonlocal foster                               tally[1]
        foster = glenn
        hopkins = 2*glenn
    return (g, lambda: [foster, hopkins])             print(levine(9))



                                                      foster


                                                      tally = demme()
                                                      tally[0]


                                                      tally[1]


     4


          2. (8 points)      Point(er) of Order

         (a) (3 pt) Fill in code on the left that, when executed, yields the situation on the right. Assume that the objects
             are Python lists. Single boxes with labels to their left denote variables, not list objects.


                                                                                P:
             P = ______________________________________


             P_____________________ = _________________


                                                                                     1     2                      3   4
             P_____________________ = _________________


             P_____________________ = _________________


         (b) (1 pt) Why can’t the structure depicted in the diagram for part (a) be built from Python tuples, no matter
             what program is used on the left? Give a brief answer in a few sentences.




         (c) (4 pt) In the diagram below, the two-slot objects are Links (see page 2). There are N of these Link objects
             altogether, with each .first field pointing to the second Link following it (except for the last two, whose
             .first fields are Link.empty.) Fill in the blanks to produce such a list (for any non-negative value of N.)
                                                                                               ···

r:                                                                                         ···

                                                                                     ···       ···
             r = Link . empty
             p = Link . empty



             while _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ :



                    t = Link____________________________________



                    p , r , N = _________ , __________ , _ _ _ _ _ _ _ _ _ _ _


     Name:                                                                                                                5


       3. (8 points)     Environmentally Sound

      (a) (6 pt) Fill in the environment diagram that results from executing the code below until the entire program is
          finished. Fill in the function values (func ...[parent=...]) with all function values created during execution.
          As you can see from the numbering, some environment frames are not shown. Include only the environment
          frames for the functions indicated in the frames shown.

 1   def g ( x ):                           Global frame
 2       def h ():                                                                                 func g(x) [parent=Global]
 3              return   lambda : x                                  g
 4       def f ( x ):
 5              return   g(h)
 6       if x == 1:
 7              return   f (5)
 8       else :
 9              return   x                                                                         func        [parent=       ]
10   p = g (1)()
                                             f1: g [parent=              ]
11   x = p ()




                                                                                                   func        [parent=       ]
                                                                 Return value



                                             f3: g [parent=              ]

                                                                                                   func        [parent=       ]




                                                                 Return value

                                                                                                   func        [parent=       ]

                                             f4: h [parent=              ]
                                                                 Return value


                                                                                                   λ () <line 3> [parent=         ]


6


    (b) (3 pt)
        The diagram on the right below shows part of an environment diagram; various items are left blank, and various
        arrows are not shown. Fill in the blanks in the program on the left so as to create a situation consistent with
        the diagram on the right (you do not have to fill in any of the blanks in the environment diagram.) Assume
        that any variable or function is assigned or defined exactly once. Assume also that function values that start
        with func in the diagram are defined with def.

        1 def f ():                                        Global frame
                                                                                                 func f() [parent= Global]
        2     _______________________________                              f
                                                                           q
                                                                                                 func      [parent= f1]
        3     _______________________________                              x


        4     _______________________________                                                    func      [parent= f1]
                                                            f1:       [parent=      ]

        5     _______________________________                                                    λ () <line ?> [parent= f2]

        6     return p ()
                                                                  Return value
                                                                                                 λ () <line ?> [parent= f3]
        7 q = f ()

        8 x = q ()
                                                            f2:       [parent=f1]
                                                                  Return value



                                                            f3:       [parent=f2]
                                                                  Return value


Name:                                                                                                          7


 4. (10 points)     Tiptoe through the Links
    During the semester, we defined a __getitem__ method for the Link class. With a little revision, it allows us
    to use Python iteration:

        def __getitem__(self, k):
            if self is Link.empty:
                raise IndexError
            elif k == 0:
                return self.first
            else:
                return self.rest[k-1]

    (Here, we are making use of the definition of Link.empty on page 2, so that it works on empty lists.) If
    this definition is added to Link, Links become iterable: the Python iter function (used by for, and other
    constructs that deal with iterables) is able to create an iterator whose __next__ method calls __getitem__
    with k set to 0, 1, 2, . . . , until IndexError is raised.

(a) (1 pt) Assuming that Link.__getitem__ is defined as shown, what is the execution time of
         for i in L:
            print(i)
    if L is a Link that heads a linked list of length N ?

    A. Θ(1)

     B. Θ(log N )
          √
     C. Θ( N )

    D. Θ(N )

     E. Θ(N 2 )

     F. Θ(2N )


    Problem continues on next page.


8


    (b) (5 pt) Suppose that instead of defining Link.__getitem__, we instead want to define Link.__iter__ to
        return some kind of iterator whose __next__ method runs in constant time (so it won’t work to count from
        the beginning of the list each time). Fill in the definition of ListIter (whose instances are intended to be
        iterators over linked lists) and Link.__iter__ to make Link an iterable class whose iterators take constant
        time to perform a __next__ operation. Warning: The Link class in this exam does not include __len__, so
        the len function does not work.
        class L i s t I t e r:
            def _ _ i n i t _ _( self , lst ):


                      _____________________________________________________

              def _ _ n e x t _ _( self ):


                      _____________________________________________________


                      _____________________________________________________


                      _____________________________________________________


                      _____________________________________________________


                      return _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

        class Link :
            ...
            def _ _ i t e r _ _( self ):


                      return _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

    (c) (1 pt) For the revised Link class from part (b), what is the execution time of
             for i in L:
                print(i)
        if L is a Link that heads a linked list of length N ? (Assume your solution in (b) works as specified, regardless
        of what you wrote).

         A. Θ(1)

         B. Θ(log N )
              √
         C. Θ( N )

         D. Θ(N )

         E. Θ(N 2 )

         F. Θ(2N )


Name:                                                                                                                 9


(d) (3 pt) Now re-implement __iter__ from part (b) so that instead of using a separate iterator class, it creates
    a generator (so that from the user’s point of view, execution of for i in L does not change). (Not all lines
    need be used.)
    class Link :
        ...
        def _ _ i t e r _ _( self ):


                _____________________________________________________


                while _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


                       _________________________________________________


                       _________________________________________________


10


     5. (12 points)        Triangular!
       In a (lower) triangular array (which we represent as a Python list of lists), row r has length r + 1, like this:
            tri1 = [                                          # Boxed items give maximum sum
                 [ 1 ],
                 [ 2,      1],
                 [-2, -1 ,       1],
                 [ 3,      3,    1,    1]
            ]
       Suppose that we choose one item from each row of this triangle in such a way that if we choose item #k in row
       #r, we choose either item #k or #k + 1 from row #r + 1. Assuming our arrays contain integers, you are to
       write a program to find the maximum sum of a proper choice of selected items from all rows.
       In the example above, we can maximize our sum by choosing the boxed items: item 0 from row 0, item 0 from
       row 1, item 1 from row 2, and item 1 from row 3 (summing to 5). Choosing instead to take the last item (1)
       of the first three rows would only give us a sum of 4, since we could not then choose either of the 3’s from the
       last row.

 (a) (5 pt) Fill in the blanks in the following recursive program to find the maximum sum:
        def t r i a n g l e _ s u m ( tri ):
            """ Given that tri is a t r i a n g u l a r array , return the m a x i m u m
            sum a t t a i n a b l e by s e l e c t i n g one item from each row , where if
            item # k is s e l e c t e d from row #r , either item # k or item # k +1 is
            s e l e c t e d from row # r +1. """

                rows = len ( tri )

                def p a r t i a l _ s u m (r , k ):
                    """ The m a x i m u m p a r t i a l sum of items from rows # R , R +1 , ...
                    s t a r t i n g from s e l e c t i n g item # K in row # R . """

                       if _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ :

                            return _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
                       else :
                            return _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ \

                                        __________________________________________________
                                 # ( Use above line to C o n t i n u e if needed )

                return p a r t i a l _ s u m ( _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ )

 (b) (1 pt) As a function of the number of rows, R, of the input triangle, what is the running time of this program?

        A. Θ(R)

        B. Θ(R2 )
             √
        C. Θ( R)

        D. Θ(log R)

        E. Θ(2R )


Name:                                                                                                                              11


 (c) (5 pt) The program may be sped up by noticing that
        • When the inner function gets called with the same arguments multiple times, it always returns the same
          value.
        • The values of the inner function when called on a given row depend only on the values of the function on
          the row below it.
     Use these observations to create a faster, iterative version of the program.
     def t r i a n g l e _ s u m ( tri ):
         """ Given that tri is a t r i a n g u l a r array , return the m a x i m u m
         sum a t t a i n a b l e by s e l e c t i n g one item from each row , where if
         item k is s e l e c t e d from row r , either item k or item k +1 is
         s e l e c t e d from row r +1. """

           # Create a deep copy of tri to avoid d e s t r o y i n g the input data .
           tri = [ list ( row ) for row in tri ]

           rows = len ( tri )
           r = rows - 2

           while _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ :


                  for k in _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


                          _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ += _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


                    _________________________________________________________


           return _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

(d) (1 pt) As a function of the number of rows, R, of the input triangle, what is the running time of this program?

     A. Θ(R)

     B. Θ(R2 )
          √
     C. Θ( R)

     D. Θ(log R)

     E. Θ(2R )


12


     6. (8 points)      Six Degrees of Separation
       You’ve probably heard that we are all within “six degrees of separation.” That is, either we are friends (one
       degree), friends of friends (two degrees), friends of friends of friends (three degrees), etc. up to six degrees.
       We may, of course, be separated by several different distances, as when our friend is also a friend of a friend.
       Although there are obviously many different paths leading from you back to yourself, however, we won’t consider
       you as being connected with yourself.
       Suppose that friends is an SQL table with two columns, F1 and F2, where in each row, F1 and F2 are the
       names of two friends—i.e., two people with one degree of separation between them. To make life easier, we’ll
       assume that if (Peter, Paul) is in the table, then so is (Paul, Peter). We would like an SQL query that produces
       a two-column table named linked of people separated (by some chain of friends) by N or fewer degrees of
       separation, where N is some integer. In your solution, use ‘N’ as if it is an integer literal, like 6. (The idea of
       using ‘N’ instead of a specific number is to force your solution to be general.) Each pair in the resulting table
       should appear exactly once, with the name in the first column being first in alphabetical order.
       For example, suppose that N = 2, then given the friends table on the left, we should get the linked table
       on the right, in some order. (The column names don’t matter for linked, and so are not shown.)

                                               friends
                                                                                              linked
                                              F1      F2
                                                                                           Cindy Rose
                                            Peter    Paul
                                                                                           Cindy Jack
                                            Jack     Paul
                                                                                           Jack    Paul
                                            Rose     Jack
                                                                                           Jack    Rose
                                            Paul     Sam
                                                                                           Jack    Peter
                                            Cindy   Rose
                                                                                           Jack    Sam
                                            Paul    Peter
                                                                                           Paul    Peter
                                            Paul     Jack
                                                                                           Paul    Sam
                                            Jack    Rose
                                                                                           Paul    Rose
                                             Sam     Paul
                                                                                           Peter   Sam
                                            Rose    Cindy

        create table linked as

              with sep ( S1 , S2 , d e g r e e s) as (


                   select _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ union


                   select _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ from friends , sep


                          where _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
              )


        select _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ from _ _ _ _ _ _ _ _ _ _ _ where _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ;


Name:                                                                                                                                      13


 7. (4 points)       Tail Recursing the Dog
   Fill in the Scheme iota function so that (iota n) produces a list of the numbers from 1 to n (empty if n is
   not positive). The resulting add-iota function must be tail-recursive.

          scm> (iota 5)
          (1 2 3 4 5)
          scm> (iota 0)
          ()
          scm> (iota -5)
          ()

   ( define ( iota n )
      ( define ( add - iota lst m )


           ( if _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _


                  __________________________________________________________


                  _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ))


        ( add - iota ’ () _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ))




 8. (1 points)       Sum of Human Knowledge What may be recognized by the following characteristics?
        • A meager and hollow, but crisp, taste.
        • A habit of getting up late.                                              Answer:
        • A slowness in taking a jest.
        • A fondness for bathing machines.
        • Ambition.


14


     9. (8 points)     In the Trees
       If you are careful about how you draw a binary tree, its nodes will line up in columns. Here, for example, is a
       tree with six columns of nodes (indicated by dotted lines; the numbers at top are column numbers):
                                                        -3 -2 -1 0 1 2

                                                                     6

                                                                 3       4

                                                             5       1       0

                                                         9       2       8

                                                                     7

       Let’s designate the column containing the root as column 0. For any node in column k, we’ll says its left child
       is in column k − 1 and its right in column k + 1. In general, nodes will overlap when you do this, but we’ll
       ignore that possibility.
       Write a program to print all the nodes in a given column of a tree, given the tree and the column number. The
       type BinTree is as defined in the Reference section on page 2 of this test. (Don’t forget that the empty tree is
       a valid input to print_column.) You may not need all the lines.
        def p r i n t _ c o l u m n ( tree , col ):
            """ Print the labels of the nodes in column COL of B i n T r e e TREE ,
            in any order , one per line .
            >>> e = B i n T r e e. empty
            >>> tree = B i n T r e e(6 ,
            ...                              B i n T r e e(3 ,
            ...                                            B i n T r e e(5 , B i n T r e e (9) , B i n T r e e(2 , e , B i n T r e e (7))) ,
            ...                                            B i n T r e e (1)) ,
            ...                              B i n T r e e(4 , e , B i n T r e e(0 , B i n T r e e (8))))
            >>> p r i n t _ c o l u m n ( tree , -1)
            3
            2
            >>> p r i n t _ c o l u m n ( tree , 2)
            0 """

              _________________________________________________________

              _________________________________________________________

              _________________________________________________________

              _________________________________________________________

              _________________________________________________________

              _________________________________________________________

              _________________________________________________________

              _________________________________________________________


Name:                                                                                                                    15


10. (10 points)     Treebeard’s Revenge
    This problem combines Trees and Links (see the reference section on page 2). (Be careful not to confuse type
    Tree with type BinTree used earlier.)

(a) (5 pt) Fill in the tree_search function so that tree_search(tr, pred) returns a linked list of all labels in
    tr (of type Tree) that satisfy pred (that is, for which the one-argument function pred returns a true value).
    The order of the list is irrelevant.
    def t r e e _ s e a r c h ( tr , pred ):
        """ R e t u r n s a linked list ( type Link ) of labels in Tree tr that
        s a t i s f y PRED .
        >>> t = Tree (4 , [ Tree (5 , [ Tree (6 , [ Tree (5)])]) , Tree (1)])
        >>> t r e e _ s e a r c h (t , lambda x : x %2 == 1)
        Link (5 , Link (5 , Link (1)))
        """
        L = _____________________________________________________

          def s u b t r e e _ s e a r c h ( subtr ):

                _____________________________________________________

                if _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

                       L = _____________________________________________

                for _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

                       _________________________________________________

          _________________________________________________________

          return L


16


 (b) (5 pt) An Organizer is a kind of object that divides the labels in a tree into a sequence of disjoint lists, one for
     each of a given set of categories. To create an Organizer, one provides a sequence of predicates (one-argument
     functions) that define the categories. When this object is subsequently handed a Tree, it will return a sequence
     of linked lists of tree labels, one per category in the same order as the original sequence of category predicates.
     Once a tree label is included in one list, it must not appear again in that list, nor in any subsequent list. Fill
     in the class below to fulfill this specification. You may assume that labels are numbers or strings.
      class O r g a n i z e r:

            def _ _ i n i t _ _( self , c a t e g o r i e s ):
                """ Create a new O r g a n i z e r whose c a t e g o r i e s are d e f i n e d by the
                p r e d i c a t e s in C A T E G O R I E S ( an i t e r a b l e ). """
                self . _ c a t e g o r i e s = c a t e g o r i e s

            def c a t e g o r i z e ( self , tr ):
                """ Return a Python s e q u e n c e of linked lists , where the kth
                list c o n t a i n s tree labels from TR that s a t i s f y my kth
                c a t e g o r y. Each tree label a p p e a r s e x a c t l y once in the entire
                set of lists returned , r e g a r d l e s s of how often it occurs in TR .
                NOTE : The order of values in the linked lists in the e x a m p l e
                below is just one p o s s i b l e result .
                >>> tr = Tree (6 , [ Tree (3 , [ Tree (5 , [ Tree (9) , Tree (2 , [ Tree (9)])]) ,
                ...                                        Tree (1) ])
                ...                           Tree (4 , [ Tree (0 , [ Tree ( 4 ) ] ) ] ) ] )
                >>> or = O r g a n i z e r ([ lambda x : x > 4 , lambda x : x %2 == 0])
                >>> or . c a t e g o r i z e( tr )
                [ Link (6 , Link (5 , Link (9))) , Link (4 , Link (0 , Link (2)))]
                """
                result = []

                  labels_seen = __________________________________

                  def t a k e _ i t( x ):       # Hint : you can see pred from inside t a k e _ i t

                        if _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _:

                                 ________________________________________

                            return True
                        return False

                  for pred in _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ :
                      result . append ( t r e e _ s e a r c h( tr , t a k e _ i t ))

                  return result


Name:                                                                                                                                          17


11. (4 points)     Exstream!
    You may have seen the power series for computing the exponential function:
                                                     X xk                    x2   x3
                                              ex =              =1+x+           +    + ....
                                                           k!                2!   3!
                                                     k≥0

    By computing and adding one term at a time, one can get as close as desired to the value of ex , giving an
    infinite sequence of approximations:

                                                                  x2        x2  x3
                                          1, 1 + x, 1 + x +          , 1+x+    + ,....
                                                                  2!        2!  3!
    Fill in the blanks below so that e2x(x) creates a Python Stream (see page 2) consisting of this sequence of
    approximations. Do not introduce any additional lambda expressions or def statements than are already there.
    # The f o l l o w i n g all deal with i n f i n i t e s t r e a m s only ( don ’t work with finite
    # ones ).

    def c o n s t _ s t r e a m ( x ):
        r = Stream (x , lambda : r )
        return r

    def a d d _ s t r e a m s( s0 , s1 ):
        return Stream ( s0 . first + s1 . first ,
                                  lambda : a d d _ s t r e a m s ( s0 . rest , s1 . rest ))
    def m u l _ s t r e a m s( s0 , s1 ):
        return Stream ( s0 . first * s1 . first ,
                                  lambda : m u l _ s t r e a m s ( s0 . rest , s1 . rest ))
    def d i v _ s t r e a m s( s0 , s1 ):
        return Stream ( s0 . first / s1 . first ,
                                  lambda : d i v _ s t r e a m s ( s0 . rest , s1 . rest ))

    p o s i t i v e s = Stream (1 , lambda : a d d _ s t r e a m s( positives , c o n s t _ s t r e a m (1)))

    def e2x ( x ):
        p o w e r s _ o f _ x = Stream (x , lambda : m u l _ s t r e a m s ( c o n s t _ s t r e a m ( x ) , p o w e r s _ o f _ x ))
        f a c t o r i a l s = Stream (1 , lambda : m u l _ s t r e a m s ( p o s i t i v e s. rest , f a c t o r i a l s ))

          r = Stream (1 , lambda : _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

                                                _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
          return r


18



     Scheme Art Contest Winners
     Featherweight Division

             First Place                           Second Place (tie)                   Second Place (tie)
          Recursive Bleeding                      tree in early spring                      T.L.O.P
            Carson Trinh                              Matej Sebo                      Abraham Chen, Bill Cai




            Hilfinger in spring                                                           The Life of Pablo
         and then Hilfinger in fall                                                 Vote yes and we’ll love you like
                                                    tree in early spring
            Will it ever end?                                                             Kanye loves Kanye
                                              branches weaving up, sprouting
                                                    into myriad leaves

     Heavyweight Division

                        First Place                                            Second Place
                       Twisted Logic                                        Stairway to Heaven
                       Kyla Woyshner                                 Sharabesh Ramesh, Jared Gutierrez




                                                                                The one last project
                                                                               Alone it stands defeated
                                                                                    61A no more
                    What if you were lost,
                   An endless kaleidoscope,
                    No hope of square one



```
