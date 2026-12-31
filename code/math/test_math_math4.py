"""Every book snippet plus independent finite-law and numerical checks, CPU only."""
import importlib.util
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import math
import re
import subprocess
import sys
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location('math4_book', Path(__file__).with_name('math4.py'))
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)
BOOK = m.ROOT/'tutorial/00_math_foundations_4_probability_statistics_information.md'

# Expected quantities are hand-derived references, not outputs captured from the implementation.
CHECKS = {
    'events': ('result', [.4, .7, .3, .8]),
    'counting': ('[len(pairs), np.sum(pairs.sum(axis=1)==7), comb(4,2)*comb(6,1)]', [36, 6, 36]),
    'conditional': ('[np.mean(A[B]), (3/5)*(2/4)]', [2/3, 3/10]),
    'bayes': ('[counts[0,0]/counts[:,0].sum(), counts[0,1]/counts[:,1].sum()]', [2/13, 2/1883]),
    'independence': ('[x.mean(), np.mean((x==1)&(z==1)), np.mean((x==1)&(y==1)&(z==1))]', [.5, .25, 0]),
    'random_variables': ('p', [1/4, 1/2, 1/4]),
    'density': ('[F(.75)-F(.5), F(-1), F(2)]', [5/16, 0, 1]),
    'joint': ('p.sum(axis=0)', [1/4, 1/3, 5/12]),
    'expectation': ('[p @ x, p @ (x*x), p @ (3*x-4)]', [5/4, 31/4, -1/4]),
    'conditional_expectation': ('m', [3/2, 6]),
    'variance': ('[x.mean(), x.var(), x.std(), (3*x+2).var()]', [5, 4, 2, 36]),
    'covariance': ('[cov, x.var(), y.var()]', [0, 2/3, 2/9]),
    'attention': ('[scores.mean(), scores.var(), (scores/np.sqrt(2)).var()]', [0, 2, 1]),
    'bernoulli': ('[p @ x, p @ (x-p @ x)**2]', [1/4, 3/16]),
    'categorical': ('np.diag(p)-np.outer(p,p)', [[1/4,-1/8,-1/8],[-1/8,3/16,-1/16],[-1/8,-1/16,3/16]]),
    'binomial': ('[p.sum(), p @ k, p @ (k-p @ k)**2]', [1, 4/3, 8/9]),
    'uniform': ('[a+(b-a)*u,]', [[-1, 0, 1, 2]]),
    'gaussian': ('[erf(k/sqrt(2)) for k in (1,2,3)]', [.682689492137, .954499736104, .997300203937]),
    'lln': ('[.25/(n*epsilon**2), x[:100].mean()]', [.25, .56]),
    'clt': ('[means.mean(), means.std(ddof=1)]', [.2, .04]),
    'sampling': ('kept', [.625, .375, 0]),
    'estimation': ('[x.mean(), np.sum((x-x.mean())**2), x.var(ddof=1)]', [1.5, 9, 3]),
    'mle': ('[np.prod(q**counts), p[0]**3*p[1]]', [1/32, 27/256]),
    'bayesian': ('post', [5, 3]),
    'inference': ('np.quantile(boot, [.025,.975])', [.25, 3.25]),
    'entropy': ('[h, 2**h]', [1.5, math.sqrt(8)]),
    'cross_entropy': ('[h, ce, ce-h]', [.811278124459, 1, .188721875541]),
    'kl': ('[p @ np.log2(p/q), q @ np.log2(q/p)]', [.188721875541, .207518749639]),
    'mutual_information': ('mi', 1),
    'max_entropy': ('p', [.5, .25, .25]),
    'markov': ('[pi @ P,]', [[2/3, 1/3]]),
    'calibration': ('[np.mean(gaps), np.mean((confidence-correct)**2)]', [.125, .235]),
    'monte_carlo': ('[f.mean(), paired.mean(), controlled.mean()]', [.35, .35, .35]),
    'experiments': ('[d.mean(), d.var(ddof=1)]', [1.5, 5/3]),
}

@pytest.mark.parametrize('name', list(m.SNIPPETS))
def test_every_item_against_hand_reference_and_book(name):
    output, namespace = m.run_item(name)
    expression, expected = CHECKS[name]
    actual = eval(expression, namespace)
    tolerance = .002 if name == 'clt' else 1e-10
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)
    book = BOOK.read_text()
    assert f'```python\n{m.SNIPPETS[name]}\n```' in book
    assert f'```text\n{output.rstrip()}\n```' in book


def test_finite_models_and_exercise_arithmetic():
    # Exact independent enumeration checks counts, boundaries and transformed laws.
    dice = list(product(range(1, 7), repeat=2))
    assert sum(sum(pair) == 2 for pair in dice) == 1
    assert math.perm(10, 3) == 720 and math.comb(10, 3) == 120
    prior, sensitivity, false_positive = F(1,100), F(9,10), F(1,20)
    positive = prior*sensitivity + (1-prior)*false_positive
    assert positive == F(117,2000)
    assert prior*sensitivity/positive == F(2,13)
    assert sensitivity/(sensitivity+false_positive) == F(18,19)
    assert F(2,1883) == prior*(1-sensitivity)/(1-positive)
    counts = [math.comb(4,k)*F(1,3)**k*F(2,3)**(4-k) for k in range(5)]
    assert counts == [F(16,81), F(32,81), F(8,27), F(8,81), F(1,81)]
    assert 1-counts[0] == F(65,81)
    assert 16*F(1,3)*F(2,3) == F(32,9)
    assert sum(math.comb(10,k) for k in (9,10))/1024 == 11/1024
    assert np.mean([0,0,1,4]) == 5/4


def test_sample_variance_unbiasedness_by_complete_enumeration():
    # Weighted enumeration of all records under Bernoulli(1/3), no Monte Carlo.
    p, n = F(1,3), 4
    expected_s2, expected_empirical = F(0), F(0)
    for record in product((0,1), repeat=n):
        mass = p**sum(record)*(1-p)**(n-sum(record))
        mean = F(sum(record),n)
        ss = sum((F(x)-mean)**2 for x in record)
        expected_s2 += mass*ss/(n-1)
        expected_empirical += mass*ss/n
    assert expected_s2 == p*(1-p)
    assert expected_empirical == F(n-1,n)*p*(1-p)
    assert np.var(np.ones(n), ddof=1) == 0  # dependent-copy rejection control


def test_covariance_and_attention_assumptions():
    _, ns = m.run_item('attention')
    assert set(ns['scores']) == {-2,0,2}
    # A shared sign makes products perfectly correlated, giving d^2 rather than d.
    shared = np.array([-1.,1.])
    assert np.var(4*shared) == 16
    x = np.array([-1.,0.,1.]); y = x*x
    assert np.mean(x*y) == 0
    assert np.mean((x==0)&(y==0)) != np.mean(x==0)*np.mean(y==0)


def test_continuous_moments_and_control_variates_exact():
    # Integrals of u^j over [0,1] are 1/(j+1); integrate polynomials exactly.
    def integral(coefficients):
        return sum(F(c, i+1) for i,c in enumerate(coefficients))
    assert integral([0,2]) == 1
    assert integral([0,0,2]) == F(2,3)
    assert integral([0,0,0,2]) == F(1,2)
    assert F(1,2)-F(2,3)**2 == F(1,18)
    # (u^2-u+1/2)^2 = u^4 - 2u^3 + 2u^2 -u +1/4.
    second = integral([F(1,4),-1,2,-2,1])
    assert second-F(1,3)**2 == F(1,180)
    assert F(1,5)-F(1,3)**2 == F(4,45)
    assert F(1,4)-F(1,3)*F(1,2) == F(1,12)


def test_beta_mean_mode_by_exact_polynomial_integration():
    # Posterior p^4(1-p)^2. Integrate normalizer and first moment directly.
    norm = F(1,5)-F(2,6)+F(1,7)
    first = F(1,6)-F(2,7)+F(1,8)
    assert first/norm == F(5,8)
    mode = F(2,3)
    assert 4/mode-2/(1-mode) == 0


def test_kl_support_and_entropy_objective():
    def kl(p,q):
        p,q = np.array(p),np.array(q)
        mask = p>0
        if np.any(q[mask]==0):
            return np.inf
        return np.sum(p[mask]*(np.log(p[mask])-np.log(q[mask])))
    assert kl([1,0],[1,0]) == 0
    assert math.isinf(kl([.5,.5],[1,0]))
    assert kl([1,0],[.5,.5]) == pytest.approx(math.log(2))
    rng = np.random.default_rng(31)
    for _ in range(30):
        p,q = rng.dirichlet(np.ones(4),size=2)
        h = -p @ np.log(p); ce = -p @ np.log(q)
        assert kl(p,q) >= -1e-14
        assert ce-h == pytest.approx(kl(p,q), abs=1e-14)
        z = np.array([1.,-2.,.5,0.])
        soft = np.exp(z-z.max()); soft /= soft.sum()
        objective = p @ z - p @ np.log(p)
        assert objective <= np.log(np.exp(z).sum())+1e-14
        assert np.log(np.exp(z).sum())-objective == pytest.approx(kl(p,soft))


def test_log_loss_gradient_and_temperature_entropy_derivative():
    z = np.array([.2,-.8,1.1]); target=np.array([0.,1.,0.])
    def probs(z):
        e=np.exp(z-z.max()); return e/e.sum()
    p=probs(z)
    def loss(z):
        d=z-z.max(); return np.log(np.exp(d).sum())-target @ d
    step=1e-5
    numerical=np.array([(loss(z+step*v)-loss(z-step*v))/(2*step) for v in np.eye(3)])
    np.testing.assert_allclose(numerical,p-target,atol=1e-9,rtol=0)
    beta=.7
    def entropy(beta):
        q=probs(beta*z); return -q @ np.log(q)
    q=probs(beta*z)
    analytic=-beta*(q @ (z*z)-(q @ z)**2)
    assert (entropy(beta+step)-entropy(beta-step))/(2*step) == pytest.approx(analytic,abs=1e-9)


def test_markov_recursion_baseline_and_calibration():
    P=np.array([[.75,.25],[.5,.5]])
    for a in (0,.1,.5,1):
        next_a=(np.array([a,1-a]) @ P)[0]
        assert next_a-2/3 == pytest.approx((a-2/3)/4)
    action=np.array([0.,1.]); score=action-.5
    for baseline in (-2,0,.5,3):
        assert np.mean(score*(action-baseline)) == .25
    assert np.var(score*(action-.5)) == 0
    for p in (0,.2,.5,1):
        for q in (0,.4,1):
            direct=(1-p)*q*q+p*(q-1)**2
            assert direct == pytest.approx((q-p)**2+p*(1-p))


@pytest.mark.parametrize('seed', [0,1,2])
def test_clt_scaling_and_dependent_control(seed):
    result,_=m.clt_experiment(seed)
    assert abs(result['slope']+.5) < .015
    for row in result['rows']:
        assert abs(row['scaled_sd']-.4) < .015
    assert .38 < result['shared_control_sd'] < .42
    assert .93 < result['rows'][-1]['coverage'] < .97


def test_do_block_reference_results_match_experiment():
    # The Do block's quoted Part A slopes, control SD and seed-0 table must be reproducible.
    text=BOOK.read_text()
    slopes={seed: m.clt_experiment(seed)[0]['slope'] for seed in (0,1,2)}
    result=m.clt_experiment(0)[0]
    assert f'fitted slope **{slopes[0]:.6f}**'.replace('-','−') in text
    assert f'shared-bit control SD **{result["shared_control_sd"]:.6f}**' in text
    assert f'gave {slopes[1]:.6f} and {slopes[2]:.6f}'.replace('-','−') in text
    for row in result['rows']:
        line=f"{row['n']:4d}  {row['sd']:.6f}  {row['theory']:.6f}  {row['scaled_sd']:.6f}"
        assert line in text, line
    # Cluster model rho=1/4: inflation sqrt(1+(m-1)/4), quoted to three decimals.
    for mm,quoted in ((4,'1.323'),(16,'2.179'),(64,'4.093')):
        assert f'{math.sqrt(1+(mm-1)/4):.3f}'==quoted and quoted in text


def test_save_flag_help_names_reader_folder():
    result=subprocess.run([sys.executable,'-B',str(Path(m.__file__)),'--help'],text=True,capture_output=True,check=True)
    assert 'work/day0/math4' in result.stdout and 'runs/' not in result.stdout


def test_book_structure_and_local_links():
    text=BOOK.read_text()
    assert set(CHECKS)==set(m.SNIPPETS)
    assert text.count('<details><summary>Solutions</summary>')==len(m.SNIPPETS)
    assert text.count('**Definition.**')==len(m.SNIPPETS)
    assert text.count('**Common mistakes.**')==len(m.SNIPPETS)
    assert len(re.findall(r'^\d+\. ★', text, flags=re.M))==136
    assert not re.search(r'\{\{code:',text)
    assert text.rstrip().endswith('Next: [Chapter 2: Math from zero →](02_math_from_zero.md)')
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if target.startswith(('http:', 'https:')):
            continue
        if target.startswith('#'):
            assert f'id="{target[1:]}"' in text
        else:
            assert (BOOK.parent/target.split('#')[0]).exists(), target


def test_cli_every_item_from_other_directory(tmp_path):
    result=subprocess.run([sys.executable,'-B',str(Path(m.__file__)), '--item','all'],cwd=tmp_path,text=True,capture_output=True,check=True)
    assert not result.stderr
    for name in m.SNIPPETS:
        assert f'[{name}]\n' in result.stdout
