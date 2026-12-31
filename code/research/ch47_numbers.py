"""Reproduce the chapter's invented, explicitly illustrative statistics examples."""
import argparse
import math


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print('equal losses 3.0 and 2.8: mean=%.1f sample_sd=%.6f' % (2.9,math.sqrt((.1**2+.1**2))))
    print('NLL reduction 0.05: perplexity ratio=%.6f' % math.exp(-.05))
    print('Simpson A: easy=%.1f%% hard=%.1f%% pooled=%.1f%%' % (81/90*100,2/10*100,83/100*100))
    print('Simpson B: easy=%.1f%% hard=%.1f%% pooled=%.1f%%' % (19/20*100,24/80*100,43/100*100))
    print('Equal slice weights: A=%.1f%% B=%.1f%%' % ((.9+.2)/2*100,(.95+.3)/2*100))
    print('Same N, twice tokens: approximate 6ND compute ratio=2')

if __name__=='__main__':
    main()
