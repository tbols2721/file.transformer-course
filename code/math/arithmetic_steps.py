#!/usr/bin/env python3
"""Standalone arithmetic textbook checks; never read or execute tutorial fences.

EXAMPLES is a fixed author-maintained collection, not a Markdown code runner.
Nothing writes learner data. Each example starts with a fresh namespace.
"""
import argparse
import contextlib
from fractions import Fraction
import io
import math

EXAMPLES = {'quantity': 'counters = ["red", "red", "blue", "blue", "blue"]\n'
             'print(len(counters))\n'
             'print(len([]))\n'
             'print("05", 5)',
 'whole-place': 'print(3 * 100 + 4 * 10 + 7 * 1)\n'
                'print(3 * 100 + 0 * 10 + 7)\n'
                'print(3 * 10 + 7)\n'
                'print(int("0307"))',
 'compare': 'print(347 < 352, 352 < 352, 352 <= 352)\nprint(198 < 200)\nprint(198 > 191)',
 'addition': 'print((20 + 8) + (10 + 7))\nprint(30 + 15)\nprint(40 + 5)\nprint(28 + 0)',
 'subtraction': 'print(40 + 12)\n'
                'print((40 - 20) + (12 - 8))\n'
                'print(24 + 28)\n'
                'print(52 - 52)',
 'multiplication': 'print(6 + 6 + 6 + 6)\n'
                   'print(4 * 6, 6 * 4)\n'
                   'print(7 * (10 + 3), 7 * 10 + 7 * 3)\n'
                   'print(7 * 0, 7 * 1)',
 'division': 'print(12 // 3)\n'
             'print(17 // 5, 17 % 5)\n'
             'print(5 * (17 // 5) + 17 % 5)\n'
             'print(3 // 5, 3 % 5)\n'
             'print(0 // 5)',
 'negative': 'print(2 - 5)\nprint(-3 + 3)\nprint(-3 + 5)\nprint(-2 > -5)\nprint(-0)',
 'signed-add': 'print(-4 + (-3))\n'
               'print(5 - (-4))\n'
               'print(9 + (-4))\n'
               'print((8 - 3) - 2, 8 - (3 - 2))',
 'signed-product': 'print(3 * (-4), (-3) * 4)\n'
                   'print((-3) * (-4))\n'
                   'print((-3) * 4 + (-3) * (-4))\n'
                   'print((-12) // (-4))\n'
                   'print((-3) + (-4))',
 'order': 'print(3 * 4 + 2, 3 * (4 + 2))\nprint(18 / 3 * 2)\nprint(18 / (3 * 2))',
 'fraction-meaning': 'from fractions import Fraction\n'
                     'print(Fraction(3, 4))\n'
                     'print(12 // 4)\n'
                     'print(Fraction(3, 4) * 12)\n'
                     'print(Fraction(0, 4), Fraction(3, 1))',
 'equivalent': 'from fractions import Fraction\n'
               'print(Fraction(3, 4), Fraction(6, 8))\n'
               'print(Fraction(18, 24), Fraction(9, 12))\n'
               'print(Fraction(-3, -4))\n'
               'print(Fraction(0, 24))',
 'fraction-compare': 'from fractions import Fraction\n'
                     'print(Fraction(2, 3), Fraction(8, 12))\n'
                     'print(Fraction(3, 4), Fraction(9, 12))\n'
                     'print(Fraction(2, 3) < Fraction(3, 4))\n'
                     'print(Fraction(3, 4) - Fraction(2, 3))',
 'fraction-add': 'from fractions import Fraction\n'
                 'print(Fraction(1, 2) + Fraction(1, 3))\n'
                 'print(Fraction(9, 12) - Fraction(2, 12))\n'
                 'print(Fraction(7, 12) + Fraction(1, 6))\n'
                 'print(Fraction(1, 2) - Fraction(2, 4))',
 'fraction-multiply': 'from fractions import Fraction\n'
                      'print(Fraction(1, 2) * Fraction(3, 4))\n'
                      'print(Fraction(2, 3) * Fraction(3, 5))\n'
                      'print(Fraction(2, 3) * 30)\n'
                      'print(Fraction(3, 5) * 20)\n'
                      'print(Fraction(12, 30))',
 'fraction-divide': 'from fractions import Fraction\n'
                    'print(Fraction(3, 4) / Fraction(1, 2))\n'
                    'print(1 + Fraction(1, 2))\n'
                    'print(Fraction(5, 4) / 2)\n'
                    'print(Fraction(5, 8) * 2)\n'
                    'print(1 + Fraction(1, 4))\n'
                    'print(1 / Fraction(-1, 2))',
 'decimal-place': 'from fractions import Fraction\n'
                  'print(Fraction(2, 10) + Fraction(5, 100))\n'
                  'print(Fraction("307.25"))\n'
                  'print(Fraction("0.205"))\n'
                  'print(Fraction("0.250") == Fraction("0.25"))',
 'ratio': 'from fractions import Fraction\n'
          'print(20 // (2 + 3))\n'
          'print(2 * 4, 3 * 4)\n'
          'print(Fraction(8, 12))\n'
          'print(Fraction(8, 20))',
 'percent': 'from fractions import Fraction\n'
            'print(Fraction(3, 8) * 100)\n'
            'print(Fraction("12.5") / 100)\n'
            'print(Fraction("12.5") / 100 * 240)\n'
            'print(Fraction(30, 240))',
 'percent-change': 'from fractions import Fraction\n'
                   'print(50 - 40)\n'
                   'print(Fraction(50 - 40, 40) * 100)\n'
                   'print(100 * Fraction(6, 5))\n'
                   'print(100 * Fraction(6, 5) * Fraction(4, 5))',
 'mean': 'from fractions import Fraction\n'
         'print(2 + 4 + 6)\n'
         'print(Fraction(2 + 4 + 6, 3))\n'
         'print(4 + 4 + 4)\n'
         'print(Fraction(0 + 0, 2))',
 'weighted': 'from fractions import Fraction\n'
             'small, large = Fraction(7, 10), Fraction(45, 90)\n'
             'print((small + large) / 2)\n'
             'print(small * 10 + large * 90)\n'
             'print((7 + 45) / (10 + 90))\n'
             'print(Fraction(7 + 45, 10 + 90) * 100)',
 'units': 'from fractions import Fraction\n'
          'print(2 * 1000 + 500)\n'
          'print(Fraction(2500, 1000))\n'
          'print(Fraction(120, 3))\n'
          'print(40 * 3)',
 'powers': 'print(2 ** 3, 2 * 3)\n'
           'print(3 ** 2 * 3 ** 4, 3 ** 6)\n'
           'print((3 ** 2) ** 2)\n'
           'print((-4) ** 2, -4 ** 2)',
 'zero-negative-power': 'from fractions import Fraction\n'
                        'print(2 ** 3, 2 ** 2, 2 ** 1, 2 ** 0)\n'
                        'print(Fraction(1, 2), Fraction(1, 2 ** 2), Fraction(1, 2 ** '
                        '3))\n'
                        'print(Fraction(1, 10 ** 3))\n'
                        'print(2 ** -3)\n'
                        'print(0 ** 0)',
 'roots': 'import math\n'
          'print(math.sqrt(9))\n'
          'print(math.sqrt(49))\n'
          'print(math.sqrt(0.25))\n'
          'print(math.sqrt(0))',
 'square-equations': 'import math\n'
                     'print(math.sqrt(49))\n'
                     'print(7 ** 2, (-7) ** 2)\n'
                     'print(0 ** 2, (-0) ** 2)\n'
                     'print(5 ** 2, (-5) ** 2)',
 'scientific': 'from fractions import Fraction\n'
               'print(Fraction(81, 10 ** 6))\n'
               'print(Fraction("8.1") / 10 ** 5)\n'
               'print(Fraction("3.0725") * 10 ** 2)\n'
               'print(f"{307.25:.4e}")\n'
               'print(1e-3)',
 'exact': 'from fractions import Fraction\n'
          'print(Fraction(1, 3) - Fraction("0.333333"))\n'
          'print(Fraction("0.5") == Fraction(1, 2))\n'
          'print(Fraction("0.125"))\n'
          'print(Fraction(1, 3))',
 'represented': 'from fractions import Fraction\n'
                'print(Fraction(1, 10) + Fraction(2, 10))\n'
                'print(0.1 + 0.2, 0.1 + 0.2 == 0.3)\n'
                'print(Fraction(0.1) == Fraction(1, 10))\n'
                'a, b, c = 1e16, -1e16, 1.0\n'
                'print((a + b) + c, a + (b + c))\n'
                'print(Fraction(0.5) == Fraction(1, 2))'}

EXERCISE_CHECKS = {'quantity': 'assert len(list(range(12))) == 12\nassert len([]) == 0',
 'whole-place': 'assert 4*1000+0*100+6*10+2 == 4062\nassert 508-58 == 450',
 'compare': 'assert 409<490\nassert 47>32\nassert 198<200\nassert 198>191',
 'addition': 'assert 68+57 == 125\n'
             'assert 8+7 == 15\n'
             'assert 6+5+1 == 12\n'
             'assert 99+1 == 100',
 'subtraction': 'assert 81-46 == 35\n'
                'assert 35+46 == 81\n'
                'assert 40-15-10 == 40-(15+10) == 15',
 'multiplication': 'assert 8*24 == 8*20+8*4 == 192\nassert 2+4+6 == 12\nassert 3*2 != 12',
 'division': 'assert divmod(95,16) == (5,15)\n'
             'assert 16*5+15 == 95\n'
             'assert (95+15)//16 == 6\n'
             'assert divmod(17,16) == (1,1)',
 'negative': 'assert -4+6 == 2\nassert -2 > -7',
 'signed-add': 'assert -6-(-2) == -4\nassert -4+(-2) == -6\nassert 3+(-8) == -5',
 'signed-product': 'assert (-5)*(-2) == 10\n'
                   'assert (-5)*2+(-5)*(-2) == 0\n'
                   'assert (-18)//3 == -6\n'
                   'assert (-18)//(-3) == 6',
 'order': 'assert 20-4*3 == 8\nassert (20-4)*3 == 48\nassert (8+4)/3 == 4',
 'fraction-meaning': 'assert Fraction(5,6)*18 == 15\n'
                     'assert Fraction(1,2)*8 == 4\n'
                     'assert Fraction(1,2)*20 == 10',
 'equivalent': 'assert Fraction(42,56) == Fraction(3,4)\n'
               'assert Fraction(6,5) == 2*Fraction(3,5)\n'
               'assert Fraction(6,10) == Fraction(3,5)',
 'fraction-compare': 'assert Fraction(5,6) == Fraction(15,18)\n'
                     'assert Fraction(7,9) == Fraction(14,18)\n'
                     'assert Fraction(5,6)-Fraction(7,9) == Fraction(1,18)\n'
                     'assert Fraction(-1,2)>Fraction(-3,4)',
 'fraction-add': 'assert Fraction(2,5)+Fraction(1,6) == Fraction(17,30)\n'
                 'assert 1-Fraction(1,3)-Fraction(1,4) == Fraction(5,12)',
 'fraction-multiply': 'assert Fraction(9,10)*Fraction(5,12) == Fraction(3,8)\n'
                      'assert (1-Fraction(2,5))*(1-Fraction(1,4)) == Fraction(9,20)',
 'fraction-divide': 'assert Fraction(2,3)/Fraction(4,5) == Fraction(5,6)\n'
                    'assert Fraction(5,6)*Fraction(4,5) == Fraction(2,3)\n'
                    'assert Fraction(19,6) == 3+Fraction(1,6)',
 'decimal-place': 'assert 4+Fraction(0,10)+Fraction(6,100)+Fraction(2,1000) == '
                  'Fraction(2031,500)\n'
                  'assert Fraction("0.09")<Fraction("0.1")',
 'ratio': 'assert Fraction(1,4+1) == Fraction(1,5)\n'
          'assert Fraction(6,9) == Fraction(2,3)\n'
          'assert Fraction(6,15) == Fraction(2,5)',
 'percent': 'assert Fraction(15,100)*80 == 12\n'
            'assert Fraction(12,80) == Fraction(15,100)\n'
            'assert Fraction(7,20) == Fraction("0.35")\n'
            'assert Fraction(7,20)*100 == 35',
 'percent-change': 'assert Fraction(100-80,80)*100 == 25\n'
                   'assert 60-45 == 15\n'
                   'assert Fraction(60-45,60)*100 == 25',
 'mean': 'assert Fraction(1+3+8,3) == 4\n'
         'assert Fraction(5+9,2) == 7\n'
         'assert Fraction(0+0,2) == 0\n'
         'assert Fraction(7,1) == 7\n'
         'assert Fraction(5+9+0+0,4) == Fraction(7,2)',
 'weighted': 'assert Fraction(2*3+6*7,2+6) == 6\n'
             'assert Fraction(2*2+8*1+5*3,2+1+3) == Fraction(9,2)',
 'units': 'assert Fraction(3,2)*60 == 90\n'
          'assert 8*5 == 40\n'
          'assert Fraction(10+90,2+9) == Fraction(100,11)\n'
          'assert Fraction(5+10,2) != Fraction(100,11)',
 'powers': 'assert 5**3 == 5*5*5 == 125\n'
           'assert 2**3*2**2 == 2**5 == 32\n'
           'assert (2**3)**2 == 2**6 == 64',
 'zero-negative-power': 'assert Fraction(1,5**2) == Fraction(1,25)\n'
                        'assert 3**0 == 1\n'
                        'assert Fraction(1,3)**2 == Fraction(1,9)',
 'roots': 'assert math.sqrt(49) == 7\n'
          'assert Fraction(1,2)**2 == Fraction(1,4)\n'
          'assert math.sqrt(0.25) == 0.5\n'
          'assert math.sqrt(0) == 0\n'
          'assert math.sqrt(36) == 6\n'
          'assert Fraction(1,3)**2 == Fraction(1,9)\n'
          'assert Fraction(1,9)**2 == Fraction(1,81)',
 'square-equations': 'assert 5**2 == (-5)**2 == 25\n'
                     'assert 0**2 == (-0)**2 == 0\n'
                     'assert 4**2 == (-4)**2 == 16\n'
                     'assert math.sqrt(16) == 4',
 'scientific': 'assert Fraction("6.2")*10**4 == 62000\n'
               'assert Fraction("4.5")/10**3 == Fraction("0.0045")',
 'exact': 'assert Fraction(1,3)-Fraction("0.33") == Fraction(1,300)\n'
          'assert Fraction("0.125") == Fraction(1,8)',
 'represented': 'assert Fraction("0.2") == Fraction(1,5)\n'
                'assert Fraction(0.2) != Fraction(1,5)\n'
                'assert Fraction(1,3)-Fraction("0.33") == Fraction(1,300)'}

def run_unit(name):
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        exec(compile(EXAMPLES[name], f"arithmetic:{name}", "exec"), {})
    return capture.getvalue()


def check_exercises():
    for name, code in EXERCISE_CHECKS.items():
        exec(compile(code, f"exercise:{name}", "exec"),
             {"Fraction": Fraction, "math": math})


def repeated_addition(terms):
    """Compare repeated stored-float addition with an exact intended decimal sum."""
    if not isinstance(terms, int) or isinstance(terms, bool) or terms <= 0:
        raise ValueError("terms must be a positive integer")
    total = 0.0
    for _ in range(terms):
        total += 0.1
    target = Fraction(terms, 10)
    return total, target, Fraction(total) - target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", choices=[*EXAMPLES, "all"], default="all")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--experiment", action="store_true")
    parser.add_argument("--terms", type=int, default=10)
    args = parser.parse_args()
    if args.experiment:
        if args.terms <= 0:
            parser.error("--terms must be a positive integer")
        total, target, error = repeated_addition(args.terms)
        print("stored sum:", repr(total))
        print("exact target:", target)
        print("stored minus target:", error)
        print("exact agreement:", error == 0)
        return
    names = EXAMPLES if args.unit == "all" else [args.unit]
    for name in names:
        if args.unit == "all":
            print(f"[{name}]")
        print(run_unit(name), end="")
    if args.check:
        check_exercises()
        print(f"Exercise arithmetic checked for {len(EXERCISE_CHECKS)} units.")


if __name__ == "__main__":
    main()
