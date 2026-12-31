"""Exact, deterministic CPU checks. Prints only; never writes a portfolio."""
import argparse
EXAMPLES = {'values': "print('old input=2 output=',2*2+3)\nprint('new input=5 output=',2*5+3)",
 'changes': "print('forward changes=',5-2,13-7)\nprint('reverse changes=',2-5,7-13)",
 'rate': "print('rates=',6/3,(-6)/(-3))",
 'slope': "print('line rates=',(9-7)/(3-2),(11-9)/(4-3))\n"
          "print('square rates=',(9-4)/(3-2),(16-9)/(4-3))",
 'nearby': 'from fractions import Fraction as F\n'
           'for h in [F(1,2),F(1,4),F(-1,4)]:\n'
           " print('h=',h,'quotient=',((3+h)**2-9)/h)",
 'limit': 'from fractions import Fraction as F\n'
          'h=F(-1,200)\n'
          "print('error=',abs((6+h)-6))\n"
          "print('below tolerance=',abs(h)<F(1,100))",
 'derivative': 'from fractions import Fraction as F\n'
               'h=F(1,4)\n'
               "print('quotient at 3=',((3+h)**2-9)/h)\n"
               "print('derivative at 3=',2*3)",
 'prediction': 'from fractions import Fraction as F\n'
               'h=F(1,4)\n'
               "print('predicted change=',6*h,'output=',9+6*h,'actual=',(3+h)**2,'error=',h*h)",
 'corner': 'from fractions import Fraction as F\n'
           'for h in [F(1,4),F(-1,4)]:\n'
           " print('h=',h,'ordinary=',abs(h)/h,'symmetric=',(abs(h)-abs(-h))/(2*h))",
 'partials': 'from fractions import Fraction as F\n'
             'h=F(1,10)\n'
             "print('base=',2**2+3*1,'x quotient=',((2+h)**2+3-7)/h,'y quotient=',(4+3*(1+h)-7)/h)",
 'gradient': 'from fractions import Fraction as F\n'
             'for h,k in [(F(1,10),F(-1,5))]:\n'
             ' p=4*h+3*k\n'
             ' actual=(2+h)**2+3*(1+k)-7\n'
             " print('predicted change=',p,'actual change=',actual,'new "
             "output=',7+actual,'error=',actual-p)",
 'descent': 'from fractions import Fraction as F\n'
            'for x,y in [(F(3),F(4))]:\n'
            " print('start=',x,y,'loss=',(x*x+y*y)/2)\n"
            ' for eta in [F(1,4),F(3)]:\n'
            '  nx,ny=x-eta*x,y-eta*y\n'
            "  print('rate=',eta,'new=',nx,ny,'loss=',(nx*nx+ny*ny)/2)"}

SOLUTIONS = {'values': 'Old output: 2(-1)+3=-2+3=1. New output: 2(1)+3=2+3=5. The ordered pairs are (-1,1) and '
           '(1,5).\n',
 'changes': 'Input change: -1-1=-2. Output change: 1-5=-4. The negative signs describe a decrease, '
            'although the ending output 1 is positive.\n',
 'rate': 'Output change is 4-10=-6 metres; input change is 3-1=2 seconds. The rate is -6/2=-3 '
         'metres per second. Position falls three metres per additional second on average.\n',
 'slope': 'Outputs are 0,1,4. The first rate is (1-0)/(1-0)=1; the second is (4-1)/(2-1)=3. The '
          'interval location matters even though both widths are one.\n',
 'nearby': 'New input 25/8 has square 625/64. Subtract 9=576/64 to get 49/64; divide by 1/8 to get '
           '49/8=6.125. This is another finite observation, not a proof.\n',
 'limit': 'Choose magnitude bound 1/1000. The increment has magnitude 1/2000, strictly less than '
          '1/1000, so its expression error is 1/2000 and meets the requested tolerance. Equality '
          'with the bound would not meet a strict inequality.\n',
 'derivative': 'Expansion gives (-2+h)^2=4-4h+h². The quotient is -4+h, so its limit is -4. At '
               '1/10 it equals -39/10, not -4.\n',
 'prediction': 'Slope -4 times 1/10 gives -2/5. Add old output 4 to obtain 18/5=360/100. Actual '
               '(-19/10)²=361/100. Error is 1/100=h².\n',
 'corner': 'Outputs at both endpoints are 1/4. Dividing by 1/8 gives 2; dividing by -1/8 gives -2. '
           'Symmetric numerator is zero so the symmetric quotient is zero. No common ordinary '
           'derivative exists.\n',
 'partials': 'Output 9+10=19. Holding y=2 gives change 6h+h², quotient 6+h, limit 6. Holding x=3 '
             'gives change 5k, quotient 5, limit 5.\n',
 'gradient': 'Prediction -4/10+3/5=1/5. Actual change is 1/5+1/100=21/100; actual output is '
             '721/100=7.21. The error remains 1/100.\n',
 'descent': 'Old loss (4+1)/2=5/2. Half-rate gives (1,-1/2), loss (1+1/4)/2=5/8. Rate three gives '
            '(-4,2), loss (16+4)/2=10.\n'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--unit',choices=EXAMPLES)
    mode.add_argument('--solution',choices=SOLUTIONS)
    args=parser.parse_args()
    if args.solution:
        print(SOLUTIONS[args.solution],end='')
    else:
        exec(compile(EXAMPLES[args.unit],args.unit,'exec'),{})

if __name__=='__main__':
    main()
