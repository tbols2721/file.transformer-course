# 61a-su15-mt2_sol

> [from docs] [Source PDF](https://cs61a.org/resources/su15/mt2/61a-su15-mt2_sol.pdf); [offline PDF](61a-su15-mt2_sol.pdf). Extracted with pdftotext -layout; diagrams and positioning require the PDF. Source wording retained.

```text
CS 61A                   Structure and Interpretation of Computer Programs
Summer 2015                                                                             Midterm 2 Solutions


INSTRUCTIONS

  • You have 2 hours to complete the exam.
  • The exam is closed book, closed notes, closed computer, closed calculator, except one hand-written 8.5” × 11”
    crib sheet of your own creation and the official CS 61A midterm 1 study guide and official CS 61A midterm 2
    study guide.
  • Mark your answers on the exam itself. We will not grade answers written on scratch paper.




          Last name



          First name



          Student ID number



          BearFacts email (_@berkeley.edu)



          TA



          Name of the person to your left



          Name of the person to your right


          All the work on this exam is my own.
          (please sign)


    2


        1. (10 points)    Shut up and take my money
           For each of the expressions in the tables below, write the output displayed by the interactive Python interpreter
           when the expression is evaluated. The output may have multiple lines. If an error occurs, write “Error”.
           Recall: The interactive interpreter displays the value of a successfully evaluated expression, unless it is None.
           Assume that you have started python3 and executed the following statements:

        class Singer :                                          class Group ( Singer ):
          msg = ’ Shut up and ’                                   def __init__ ( self , s1 , s2 ):
          count = 1                                                 self . s1 = s1
          lst = []                                                  self . s2 = s2

          def __init__ ( self , name , x ):                        def sing ( self ):
            self . x = x                                             self . count = self . count + 1
                                                                     self . s1 . sing ()
          def sing ( self ):                                         self . s2 . sing ()
            Singer . count = Singer . count + 1                      self . s1 .x , self . s2 . x = self . s2 .x , self . s1 . x
            print ( self . msg + self . x )                          self . lst . append ( self . count )
            self . lst . append ( self . count )
                                                                w_moon = Singer ( ’ WALK THE MOON ’ , ’ dance ’)
                                                                rihanna = Singer ( ’ Rihanna ’ , ’ drive ’)
                                                                w_ri = Group ( w_moon , rihanna )
                                                                w_ri . lst = []

           For the following lines, assume they are executed in the same interactive session; the result of executing
           one line may affect the result of executing all following lines. The statements on the right are executed
           after the statements on the left.
                                                                 Expression                 Interactive Output
                                                                                            Shut up and drive
                                                                   w_ri.s2.sing()
Expression                    Interactive Output
pow(2, 3)                     8
                                                                                                Shut up and dance
                              45
print(4, 5) + 1                                                                                 Shut up and drive
                              Error
                                                                   w_ri.sing()
                              False
w_moon.lst is w_ri.lst
                                                                                                Error
                              Shut up and dance                    Group.sing(w_moon)
w_moon.sing()
                                                                                                Shut up and drive
                                                                                                Shut up and dance
                              2
                                                                   Group.sing(w_ri)
w_moon.count

                                                                                                7
                              2
                                                                   min(rihanna.lst,
Group.count                                                            key=lambda x: -x)

                                                                                                [4, 5]
                                                                   w_ri.lst


     Name:                                                                                                                        3


       2. (15 points)      Fly, you foos!

        (a) (7 pt) Fill in the environment diagram that results from executing the code below until the entire program
            is finished, an error occurs, or all frames are filled. You only need to show the final state of each frame. You
            may not need to use all of the spaces or frames.
            A complete answer will:
               • Add all missing names and parent annotations to all local frames.
               • Add all missing values created or referenced during execution.
               • Show the return value for each local frame.


 1   ex = [1 , 3 , 5]
                                             Global Frame
 2                                                                                  list
 3   def foo ( x ):                                                                  0     1           2
 4       bar [ x ] = x                                              ex                 1       3           5
 5       bar . append ( len ( bar ))
 6       return bar
 7                                                                 foo                 func foo(x) [parent=Global]
 8   bar = [1 , [2]]
 9                                                                 bar                         list
10   foo (0)                                                                                    0          1      2       3
11   foo (2)                                                                                       0                  2       3
12   foobar = bar [:]                                          foobar
13   foobar [1][0] = foobar

                                                                                                           list
                                             f1: foo       [parent= Global ]                                0

                                                                      x   0

                                                                                               list
                                                                                                0          1      2       3
                                                                                                   0                  2       3


                                                        Return Value


                                             f2: foo       [parent= Global ]

                                                                      x   2




                                                        Return Value


                                             f3:           [parent=           ]




                                                        Return Value


     4


         (b) (8 pt) Fill in the environment diagram that results from executing the code below until the entire program
             is finished, an error occurs, or all frames are filled. You only need to show the final state of each frame. You
             may not need to use all of the spaces or frames.
             A complete answer will:
               • Add all missing names and parent annotations to all local frames.
               • Add all missing values created or referenced during execution.
               • Show the return value for each local frame.


 1   def foo ( f ):
                                              Global Frame
 2       def bar ( x ):
 3             return f ( x ) + f ( x )
 4                                                                  foo                func foo(f) [parent=Global]
 5         def f ( x ):
 6             nonlocal f
 7             f = lambda x : x + 2
 8             return x - 1                   f1: foo       [parent= Global ]
 9
10         return bar                                                   f              func λ(x) (line 7) [parent=f3]
11
12   foo ( lambda x : 2* x )(2)
                                                                    bar                func bar(x) [parent=f1]




                                                         Return Value


                                              f2: bar       [parent=        f1 ]

                                                                        x   2




                                                         Return Value       5


                                              f3: f         [parent=        f1 ]

                                                                        x   2




                                                         Return Value       1


                                              f4: λ (line 7) [parent=       f3 ]

                                                                        x   2




                                                         Return Value       4


Name:                                                                                                            5


 3. (5 points)    Counter intuitive

  (a) (3 pt) Implement the __init__ method of the Counter class. The constructor for Counter takes in a list
      of strings and stores a dictionary called counts whose keys are elements of the list and whose values are the
      number of times each element appeared.
      See the doctests for an example. Your solution should not require more than 5 additional lines,
      and your solution does not need to use all 5 lines.
        class C o u n t e r:
            """
            >>> dog = C o u n t e r([ ’ this ’, ’ is ’, ’ spot ’, ’ see ’, ’ spot ’, ’ run ’])
            >>> dog . counts [ ’ this ’]
            1
            >>> dog . counts [ ’ spot ’]
            2
            >>> ’ catdog ’ in dog . counts
            False
            """

             def _ _ i n i t _ _( self , lst ):

                  self . counts = {}

                  for elem in lst :

                        if elem not in self . counts :

                              self . counts [ elem ] = 1

                        else :

                              self . counts [ elem ] += 1


6


    (b) (2 pt) It would be convenient if we could use indexing notation on our Counter objects instead of having
        to access its counts attribute:
        >>>   sappy = C o u n t e r ([ ’ romeo ’ , ’ romeo ’ , ’ w h e r e f o r e ’ , ’ art ’ , ’ thou ’ , ’ romeo ’ ])
        >>>   sappy [ ’ romeo ’]
        3
        >>>   sappy [ ’ thou ’]
        1
        >>>   sappy [ ’ paris ’]
        0
        Notice that, because ’paris’ did not appear as an element in the input to Counter, we get 0 when we use
        it as a key (instead of getting a KeyError).
        Implement the __getitem__ method to support this sort of behavior for Counter objects. You may assume
        that the __init__ method is implemented correctly.
        Your solution should not require more than 4 lines, and your solution does not need to use all
        4 lines.
        class C o u n t e r:
            # Code from p r e v i o u s q u e s t i o n

              def _ _ g e t i t e m _ _ ( self , key ):
                  """
                  >>> hamlet = C o u n t e r([ ’ to ’, ’ be ’, ’ or ’, ’ not ’, ’ to ’, ’ be ’])
                  >>> hamlet [ ’ be ’]
                  2
                  >>> hamlet [ ’ not ’]
                  1
                  >>> hamlet [ ’ whiny ’]
                  0
                  """

                   if key not in self . counts :

                         return 0

                   return self . counts [ key ]


Name:                                                                                                                 7


 4. (7 points)        Trees? What a reLEAF!

  (a) (4 pt) Implement find_and_replace(t, old, new), where t is an instance of the Tree class. The function
      find_and_replace mutates t such that every entry that is equal to old is replaced with new.

                                        3                                                     42

                          1             5              3                             1         5          42

                  3              8                     2                        42       8                2

                                 6                                                       6

                                                                       find_and_replace(t, 3, 42) mutates t to look
                         t, an instance of Tree                                         like this.

        The Tree class has been provided for you below. Your solution should not require more than 7 lines,
        and you do not need to use all 7 lines.
        class Tree :
            def _ _ i n i t _ _( self , entry , s u b t r e e s =[]):
                self . entry = entry
                self . s u b t r e e s = list ( s u b t r e e s)
            def i s _ l e a f( self ):
                return not self . s u b t r e e s

        def f i n d _ a n d _ r e p l a c e (t , old , new ):

              if t . entry == old :

                      t . entry = new

              for s u b t r e e in t . s u b t r e e s:

                      f i n d _ a n d _ r e p l a c e ( subtree , old , new )


8


    (b) (3 pt) Implement is_bst(b), which takes an instance of the BinaryTree class and returns True if it is a
        valid binary search tree. By definition, an empty BinaryTree is a valid binary search tree.
        You may use the provided tree_max function (which calculates the largest element in a BinaryTree) and
        tree_min function (which calculates the smallest element in a BinaryTree. The input tree to tree_max and
        tree_min is not allowed to be empty.
        The BinaryTree class has also been provided for you below.
        class B i n a r y T r e e :
            empty = ()
            def _ _ i n i t _ _( self , entry , left = empty , right = empty ):
                  self . entry = entry
                  self . left = left
                  self . right = right

        def t r e e _ m a x( b ):
            """ R e t u r n s the l a r g e s t e l e m e n t in a non - empty B i n a r y T r e e. """
            # I m p l e m e n t a t i o n o m i t t e d.

        def t r e e _ m i n( b ):
            """ R e t u r n s the s m a l l e s t e l e m e n t in a non - empty B i n a r y T r e e. """
            # I m p l e m e n t a t i o n o m i t t e d.

        def is_bst ( b ):

              if b is B i n a r y T r e e . empty :

                   return True

              elif b . left is not B i n a r y T r e e . empty and b . entry < t r e e _ m a x( b . left ):

                   return False

              elif b . right is not B i n a r y T r e e. empty and b . entry > t r e e _ m i n( b . right ):

                   return False

              return is_bst ( b . left ) and is_bst ( b . right )


Name:                                                                                                         9


 5. (13 points)      The weakest link

  (a) (2 pt) For the following questions, assume that the following generator function is defined:
        def n a t u r a l s ():
            i = 1
            while True :
                    yield i
                    i += 1
        Implement a generator function called filter(iterable, fn) that only yields elements of iterable for
        which fn returns True.
        See the doctests for expected behavior. You may not use the built-in filter function or list com-
        prehensions.
        Your solution should not require more than 3 lines, and you do not need to use all 3 lines.
        def filter ( iterable , fn ):
            """
            >>> i s _ e v e n = lambda x : x % 2 == 0
            >>> list ( filter ( range (5) , i s _ e v e n)
            [0 , 2 , 4]

              >>> a l l _ o d d = (2 * y - 1 for y in range (5))                 # G e n e r a t o r object
              >>> list ( filter ( all_odd , i s _ e v e n ))
              []

              >>> s = filter ( n a t u r a l s () , i s _ e v e n)
              >>> next ( s )
              2
              >>> next ( s )
              4
              """

              for elem in i t e r a b l e:

                    if fn ( elem ):

                          yield elem


10


     (b) (5 pt) Implement an iterator class called Filter. The __init__ method for Filter takes an iterable and
         a one-argument function that either returns True or False. The Filter iterator represents a sequence that
         only contains elements of the iterable for which the predicate function returns True.
         See the doctests for expected behavior. You may not use the built-in filter function or list com-
         prehensions.
         Your solution should not require more than 6 lines, and you do not need to use all 6 lines.

         class Filter :
             """
             >>> i s _ e v e n = lambda x : x % 2 == 0
             >>> for elem in Filter ( range (5) , i s _ e v e n ):
             ...         print ( elem )
             0
             2
             4

               >>> a l l _ o d d = (2 * y - 1 for y in range (5))             # G e n e r a t o r object
               >>> for elem in Filter ( all_odd , i s _ e v e n ):
               ...         print ( elem )     # No e l e m e n t s are even !

               >>> s = Filter ( n a t u r a l s () , i s _ e v e n)
               >>> next ( s )
               2
               >>> next ( s )
               4
               """

               def _ _ i n i t _ _( self , iterable , fn ):

                      self . i t e r a t o r = iter ( i t e r a b l e)

                      self . fn = fn

               def _ _ i t e r _ _( self ):

                      return self

               def _ _ n e x t _ _( self ):

                      c a n d i d a t e = next ( self . i t e r a t o r)

                      while not self . fn ( c a n d i d a t e ):

                             c a n d i d a t e = next ( self . i t e r a t o r)

                      return c a n d i d a t e

               # A l t e r n a t e i m p l e m e n t a t i o n of _ _ n e x t _ _

               def _ _ n e x t _ _( self ):

                      c a n d i d a t e = next ( self . i t e r a t o r)

                      if self . fn ( c a n d i d a t e ):


Name:                                                                         11



                     return c a n d i d a t e

              return next ( self )

        # A l t e r n a t e i m p l e m e n t a t i o n for _ _ n e x t _ _

        def _ _ n e x t _ _( self ):

              for elem in self . i t e r a t o r:

                     if fn ( elem ):

                            return elem


12


     (c) (4 pt) Implement trim(s, index), where s is an instance of the Link class and index is a non-negative
         integer. The trim function mutates s so that all elements that occur after the index are removed. The trim
         function should also return a linked list of all of the removed elements. If the index exceeds the linked list,
         raise an IndexError. Your solution must use recursion; you may not use iteration.
         You may NOT assume that __getitem__ and __len__ have been implemented.
         See the doctest for expected behavior. Your solution should not require more than 8 lines, and you
         do not need to use all 8 lines.
         class Link :
             empty = ()
             def _ _ i n i t _ _( self , first , rest = empty ):
                 self . first = first
                 self . rest = rest

         def trim (s , index ):
             """
             >>> s1 = Link (1 , Link (2 , Link (3)))
             >>> trim ( s1 , 0)
             Link (2 , Link (3))
             >>> s1
             Link (1)

               >>> s2 = Link (1 , Link (2 , Link (3)))
               >>> trim ( s2 , 2) == Link . empty      # No e l e m e n t s after index 2
               True
               >>> s2
               Link (1 , Link (2 , Link (3)))

               >>> s3 = Link (1 , Link (2 , Link (3)))
               >>> trim ( s3 , 3)           # s3 has no index 3
               T r a c e b a c k ( most recent call last ):
                   ...
               IndexError
               """

               if s is Link . empty :

                     raise I n d e x E r r o r

               elif index == 0:

                     result = s . rest

                     s . rest = Link . empty

                     return result

               else :

                     return trim ( s . rest , index - 1)


Name:                                                                                                           13


  (d) (2 pt) Consider the following linked list functions:
        def append ( link , value ):
            """ M u t a t e s link by adding value to the end of link . """
            if link . rest is Link . empty :
                  link . rest = Link ( value )
            else :
                  append ( link . rest , value )

        def extend ( link1 , link2 ):
            """ M u t a t e s link1 so that all e l e m e n t s of link2 are added to the end
            of link1 .
            """
            while link2 is not Link . empty :
                  append ( link1 , link2 . first )
                  link2 = link2 . rest
        Circle the order of growth that best describes the runtime of calling append, where n is the number of
        elements in the input link.

                           O(1)          O(log n)            O(n)         O(n2 )         O(2n )
        Assuming the two input linked lists to extend both contain n elements, circle the order of growth that best
        describes the runtime of calling extend.
                           O(1)          O(log n)            O(n)         O(n2 )         O(2n )

 6. (0 points)     A second chance
    In each of the two boxes below, write a positive integer. If one of the numbers you pick is the lowest unique
    integer in the class, you get one extra credit point. In other words, you get two chances to write the smallest
    positive integer that you think no one else will write.



```
