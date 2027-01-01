# 61a-sp16-mt2_sol

> [from docs] [Source PDF](https://cs61a.org/resources/sp16/mt2/61a-sp16-mt2_sol.pdf); [offline PDF](61a-sp16-mt2_sol.pdf). Extracted with pdftotext -layout; diagrams and positioning require the PDF. Source wording retained.

```text
CS 61A                  Structure and Interpretation of Computer Programs
Spring 2016                                                                 Test 2 Solutions (corrected)


INSTRUCTIONS

  • You have 2 hours to complete the exam.
  • The exam is open book, open notes, closed computer, closed calculator. The official CS 61A midterm 1 and 2
    study guides will be provided.
  • Mark your answers on the exam itself. We will not grade answers written on scratch paper.




          Last name



          First name



          Student ID number


          BearFacts email (@berkeley.edu)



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


Reference. Some questions make use of the following class definitions from labs and homework:

    class Link:
        empty = ()

         def __init__(self, first, rest=empty):
             assert rest is Link.empty or isinstance(rest, Link)
             self.first = first
             self.rest = rest

         def __repr__(self):
             if self.rest is not Link.empty:
                 rest_str = ’, ’ + repr(self.rest)
             else:
                 rest_str = ’’
             return ’Link({0}{1})’.format(repr(self.first), rest_str)

         def __len__(self):
             return 1 + len(self.rest)

         def __getitem__(self, i):
             if i == 0:
                 return self.first
             else:
                 return self.rest[i-1]

         def __str__(self):
             string = ’<’
             while self.rest is not Link.empty:
                 string += str(self.first) + ’, ’
                 self = self.rest
             return string + str(self.first) + ’>’

    class Tree:
        def __init__(self, label, children=()):
            self.label = label
            self.children = list(children)

         def __repr__(self):
             if self.children:
                 children_str = ’, ’ + repr(self.children)
             else:
                 children_str = ’’
             return ’Tree({0}{1})’.format(self.label, children_str)

         def is_leaf(self):
             return not self.children


Name:                                                                                                         3


 1. (12 points)   Pointers
   For each of the following code fragments, add arrows and values to the object skeletons to the right to show
   the final state of the program. Single boxes are variables that contain pointers. Double boxes are Links. Not
   all boxes need be used.

(a) (3 pt)
                                                                   1                  2



                                                 L:

    L = Link(1, Link(2))
    P = L
                                                 P:
    Q = Link(L, Link(P))
    P.rest.rest = Q

                                                Q:




(b) (3 pt)
                                                                   2                  1                   0


    L = Link.empty
    for i in range(3):                           L:
        L = Link(i, L)


4


    (c) (3 pt) For the next two problems, show the result of executing the code on the left on the initial conditions
        displayed on the right. We’ve done the first statement for you in each case, so that the diagrams on the right
        show the state at the point marked # START. Use the empty object skeletons only for newly created Link
        objects. If any pointer is modified, neatly cross out the original pointer and draw in the replacement. Show
        only the final state, not any intermediate states.
                                                                           0                   1                   2


        P = Link(0, Link(1, Link(2)))                    P:
        # START
        def crack1(L):
            if L is Link.empty:                          Q:                0                   2
                return (Link.empty, Link.empty)
            L1, L2 = crack1(L.rest)
            return (Link(L.first, L2), L1)
                                                         R:
        Q, R = crack1(P)


                                                                           1




    (d) (3 pt)

                                                                           0                   1                   2

        P = Link(0, Link(1, Link(2)))
                                                         P:
        # START
        def crack2(L):
            if L is Link.empty:
                return (Link.empty, Link.empty)          Q:
            L1, L2 = crack1(L.rest)
            L.rest = L2
            return (L, L1)
                                                         R:
        Q, R = crack1(P)


Name:                                                                                                             5


 2. (6 points)      Complexity
    As indicated in lecture, an assertion such as Θ(f (n)) ⊆ Θ(g(n)) means “any function that is in Θ(f (n)) is also
    in Θ(g(n)).”

(a) (1.5 pt) Circle each of the following that is true.

     A. Θ(f (n)) ⊆ O(f (n))

     B. Θ(2x2 + 1000x) ⊆ Θ(x2 )

     C. Θ(x2 ) 6= Θ(2x2 + 1000x)

     D. O(1/n) ⊆ O(1)

     E. Θ(1/n) ⊆ Θ(1)

(b) (1.5 pt) Assume that M is an N × N array (an N -long Python list of N -long lists). Consider the following
    program:
         def search(M, x):
             N = len(M)
             Li, Uj = 0, N-1
             while Li < N and Uj >= 0:
                 if M[Li][Uj] < x:
                    Li += 1
                 elif M[Li][Uj] > x:
                    Uj -= 1
                 else:
                    return True
             return False
    Circle the order of growth that best describes the worst-case execution time of a call to search as a function
    of N .

     A. Θ(N )

     B. Θ(N 2 )

     C. Θ(log N )

     D. Θ(2N 2 )

     E. Θ(2N )


6


    (c) (1.5 pt) Consider the following implementation of count, which takes in a linked list of numbers lst and an
        unordered Python list of numbers nums, and returns a count of the number of values in lst that appear in
        nums:
             def count(lst, nums):
                """The number of elements in linked list LST that appear
                appear in the unordered Python list NUMS.
                >>> L = Link(2, Link(4, Link(2, Link(3, Link(1)))))
                >>> count(L, [2, 1, 5])
                3"""
                curr = lst
                count = 0
                while curr != Link.empty:
                    if curr.first in nums:
                        count += 1
                    curr = curr.rest
                return count
        Circle the order of growth that best describes the worst-case execution time of count, as a function of n, the
        length of nums, and m, the length of lst. Since nums is a Python list, the in operator uses simple linear search.

         A. Θ(n)

         B. Θ(m)

         C. Θ(n2 )

         D. Θ(n + m)

         E. Θ(nm)

         F. Θ(mn2 )

    (d) (1.5 pt) Consider the following function for computing powers of a polynomial:
             def polypow(P, k):
                 """P ** k, where P is a polynomial and K is a
                 non-negative integer."""
                 result = Poly(1)
                 while k != 0:
                     if k % 2 == 1:
                         result = result.mult(P)
                     P = P.mult(P)
                     k = k // 2
        Circle the order of growth that best describes the worst-case execution time of polypow, as a function of k,
        where execution time is measured in the number of times that the .mult method is called.

         A. Θ(k)

         B. Θ(k 2 )
              √
         C. Θ( k)

         D. Θ(log k)

         E. Θ(2k )


Name:                                                                                                               7


 3. (8 points)   Seeing Double
   Fill in the functions below to produce linked lists in which each item of the original list is repeated immediately
   after that item. Your solutions should be iterative, not recursive.

    (a) (4 pt) The function double1 is non-destructive, and produces a new list without disturbing the old.
        def d o u b l e 1( L ):
            """ R e t u r n s a list in which each item in L a p p e a r s twice in s e q u e n c e.
            It is non - d e s t r u c t i v e .
            >>> Q = Link (3 , Link (4 , Link (1)))
            >>> d o u b l e 1( Q )
            Link (3 , Link (3 , Link (4 , Link (4 , Link (1 , Link ( 1 ) ) ) ) ) )
            >>> Q
            Link (3 , Link (4 , Link (1)))
            >>> d o u b l e 1( Link . empty )
            ()
            """

              result = Link . empty
              last = None
              while L is not Link . empty :
                  if last is None :
                       result = Link ( L . first , Link ( L . first ))
                       last = result . rest
                  else :
                       last . rest = Link ( L . first , Link ( L . first ))
                       last = last . rest . rest
                  L = L . rest
              return result

    (b) (4 pt) The function double2 is destructive, and reuses Link objects in the original list wherever possible.
        def d o u b l e 2( L ):
            """ D e s t r u c t i v e l y m o d i f i e s L to insert d u p l i c a t e s of each item i m m e d i a t e l y
            f o l l o w i n g the item , r e t u r n i n g the result .
            >>> Q = Link (3 , Link (4 , Link (1)))
            >>> d o u b l e 2( Q )
            Link (3 , Link (3 , Link (4 , Link (4 , Link (1 , Link ( 1 ) ) ) ) ) )
            >>> Q
            Link (3 , Link (3 , Link (4 , Link (4 , Link (1 , Link ( 1 ) ) ) ) ) )
            """

              result = L
              while L is not Link . empty :
                  L . rest = Link ( L . first , L . rest )
                  L = L . rest . rest
              return result


8


    4. (1 points)        Extra
        Last September, twin LIGO detectors observed gravitational waves that emanated from the merger of two black
        holes. In the process of this merger, three solar masses (roughly 6 × 1030 kg) were converted into gravitational
        energy. How many planets the size of earth (roughly 6 × 1024 kg) could this much energy accelerate to 1% of
        lightspeed (about 3000 km/sec)? Answer: About 20 billion earth-size planets.
    5. (8 points)        Heaps of Trouble
        A (min-)heap is a tree with the special property (the heap property) that every node has a label that is less
        than the labels of all its child nodes. This means that the minimum element of the heap is at the root, so it
        can be found in constant time. For example:


                                                                  2



                                                    4             30             20



                                           90       9        5              70        25

        Suppose we have a heap containing at least two values. To remove and return its smallest element, while
        maintaining the heap property, we use the following function:

        def remove_smallest(H):
            """Destructively remove and return the smallest value from heap H,
            restoring the heap property. Assumes H has at least two elements."""

              result = H.label
              H.label = remove_leaf(H)          # Step 1
              reheapify(H)                      # Step 2
              return result

        The function remove_leaf removes one of the leaves from the heap, returning its label. The diagram on the
        left below shows the state of the heap above after executing Step 1 of remove_smallest. In general (as shown),
        this will cause the root to violate the heap property. To restore it, we use the function reheapify, which first
        swaps the root’s label with that of its smallest child (giving the tree in the middle below). If as a result, the
        heap property is still violated (as in the example), reheapify repeats the process on down the tree until the
        value inserted at the top reaches a point where it is smaller than all its children, which will always be true if
        it reaches a leaf, as happens in the example below (shown on the right), but can also happen before that.

                    90                                       4                                          4



          4         30           20                 90       30             20                 5        30        20



    9          5          70          25        9        5             70        25        9       90        70        25


Name:                                                                                                            9


    (a) (4 pt) Write the function remove_leaf to remove a leaf from a heap destructively and return its label.
        Any leaf will do, but to be specifc, have it remove the leftmost leaf of the leftmost child of the leftmost
        child. . . of the root. Again, we assume that there are at least two values in the heap.
        def r e m o v e _ l e a f ( H ):
            """ D e s t r u c t i v e l y remove far l e f t m o s t leaf of H , r e t u r n i n g its label """
            child = H . c h i l d r e n [0]
            if i s _ l e a f( child ):
                    v = child . label
                    H . c h i l d r e n = H . c h i l d r e n [1:]
                    return v
            else :
                    return r e m o v e _ l e a f( child )

    (b) (4 pt) Write the function reheapify to restore the heap property of a heap destructively, assuming that
        initially it is violated (if at all) only at the root.
        def r e h e a p i f y ( H ):
            """ D e s t r u c t i v e l y r e s t o r e the heap p r o p e r t y of H , a s s u m i n g it is
            v i o l a t e d only at H itself , if at all . """

              if H . i s _ l e a f ():
                   return
              else :
                   s = H . c h i l d r e n [0]
                   for c in H . c h i l d r e n:
                           if c . label < s . label :
                                   s = c
                   if s . label < H . label :
                           s . label , H . label = H . label , s . label
                           r e h e a p i f y( s )


10


     6. (8 points)   OOPs
       Given the class definitions on the left, fill in the blanks to show what the Python interpreter would print. Print
       “ERROR” for cases that would cause an exception. Put “<None>” for cases where the Python interpreter would
       print nothing.
       class Person:                                               >>> odysseus = Learner()
                                                                   >>> odysseus.learn(’god’, ’Athena’)
            name = "Outis"                                         ’Got it’
                                                                   >>> hipp = Beginner(’Hippothales’)
            def get_name(self):                                    >>> hipp.learn(’favorite person’, ’Lysis’)
                return self.name                                   ’Got it’
                                                                   >>> odysseus.get_name()
            def response(self, question):                          ’Outis’
                v = self.cogitate(question)                        >>> hipp.get_name()
                if v is None:                                      ’Hippothales’
                    return "I do not know"                         >>> Person.name = "Nemo"
                else:                                              >>> hipp.get_name()
                    return v                                       ’Hippothales’
                                                                   >>> odysseus.get_name()
            def cogitate(self, question):                          ’Nemo’
                return None                                        >>> odysseus.set_name(odysseus.get_name())
                                                                   >>> Person.name = "Nobody"
            def set_name(self, new_name):                          >>> odysseus.get_name()
                self.name = new_name                               ’Nemo’
                                                                   >>> someone = Person()
            def __str__(self):                                     >>> someone.learn(’Earth mass’, ’5.972e24 kg’)
                return self.name                                   ERROR
                                                                   >>> someone.response(’Earth mass’)
       class Learner(Person):                                      ’I do not know’
                                                                   >>> hipp.response(’favorite person’)
            def __init__(self):                                    ’I think Lysis’
                self.facts = {}                                    >>> odysseus.response(’god’)
                                                                   ’Athena’
            def learn(self, question, answer):
                self.facts[question] = answer
                return ’Got it’

            def cogitate(self, question):
                if question in self.facts:
                     return self.facts[question]

       class Beginner(Learner):
           def __init__(self, name):
               Learner.__init__(self)
               self.set_name(name)

            def response(self, question):
                r = Person.response(self, question)
                return "I think " + r


Name:                                                                                                            11


 7. (8 points)   Evicted!
   An LRU cache (stands for “least recently used”) is a kind of dictionary that can only hold a fixed, finite number
   of keys (its capacity) and corresponding values. When addition of a new key would exceed that capacity, the
   least recently accessed key in the cache is removed (“evicted”) and replaced with the new value. Such caches
   are used to speed up access to some relatively slow, but much larger dictionaries. For example, most computers
   have a large main memory and various caches for saving and retrieving recently accessed memory values; the
   latter can be 200 times faster than the former.

    (a) (2 pt)
        Consider the following “slow” dictionary implementation:
        class SlowData:
           """
           Simulates a basic read-only memory store of KEY => VALUE mappings
           >>> slow_data = SlowData(((0, ’a’), (1, ’b’), (2, ’c’)))
           >>> slow_data[1]
           ’b’
           >>> slow_data[2]
           ’c’
           """
           def __init__(self, data):
               self._data = data          # A sequence of (KEY, VALUE) tuples

           def __getitem__(self, key):
               """Get the value associated with KEY, or None if there is none."""
               for curr_key, curr_value in self._data:
                   if key == curr_key:
                       return curr_value
               return None
        If mem is a SlowData containing N tuples, what is the worst-case execution time for the following code
        fragment?
             result = 0
             for i in range(N): result += mem[i]
        Circle the correct answer below.
                  A. Θ(N )           B. Θ(N log N )      C. Θ(N 2 )          D. Θ(N 3 )


12


     (b) (4 pt)
         An LRUCache object is intended to provide access to values from a SlowData in such a way that the results
         of some recent accesses to the SlowData object are saved and subsequently accessed quickly. To do this,
         the cache keeps a list of key/value tuples whose size has a fixed upper limit. If a key that is in the cache is
         accessed, its corresponding value is fetched from this list without consulting the SlowData object. If a key
         is not in the cache, it is fetched from the SlowData object. Each time a value is referenced, it is placed at
         or moved to the end of the cache list, and if that makes the list too long (longer than the capacity), the
         first item in the list is removed (so that it will have to be retrieved from the SlowData object if accessed
         again).
         Fill in the code below to have this behavior. (A convenient way to remove the item at index k from a list
         L is del L[k].)
          class L R U C a c h e:
              def _ _ i n i t _ _( self , capacity , s l o w _ d a t a ):
                    self . _ c a p a c i t y = c a p a c i t y
                    self . _ s l o w _ d a t a = s l o w _ d a t a
                    self . _cache = []
              def _ _ g e t i t e m _ _( self , key ):
                    for i in range ( len ( self . _cache )):
                            pair = self . _cache [ i ]
                            if key == pair [0]:
                                  self . _cache . append ( pair )
                                  del self . _cache [ i ]
                                  return pair [1]
                    v = self . _ s l o w _ d a t a [ key ]
                    self . _cache . append (( key , v ))
                    if len ( self . _cache ) > self . _ c a p a c i t y:
                            del self . _cache [0]
                    return v

     (c) (1 pt) If mem is a SlowData containing N tuples, what is the worst-case execution time for the following
         code fragment?
              cached_mem = LRUCache(4, mem)
              result = 0
              for i in range(N): result += cached_mem[i]
         Circle the correct answer below.
                   A. Θ(N )           B. Θ(N log N )        C. Θ(N 2 )          D. Θ(N 3 )
     (d) (1 pt) If cached_mem is as above, what is the worst-case execution time for the following code fragment?
              result = 0
              for i in range(N): result += cached_mem[i % 4]
                   A. Θ(N )             B. Θ(N log N )      C. Θ(N 2 )          D. Θ(N 3 )



```
