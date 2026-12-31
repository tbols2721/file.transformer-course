"""Frozen numerical preflight and five-seed Nature symmetry study.

--preflight never executes the principal seeds/budget. --output is explicit,
refuses existing evidence, and preserves the first study/failed history.
"""
import os
# Thread declarations precede importing NumPy; measured backend is recorded too.
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import platform
import sys
import time
import unittest

import numpy as np
import model as m

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (0,1,2,3,4)
DIFFERENCE_STEPS = (1e-4,1e-5,1e-6)
TEST_NAMES = ('test_budget_rejection','test_checkpoint_invalid','test_data_manifest','test_defect_controls',
              'test_figure_and_permutation','test_frozen_audits','test_initialization','test_input_contract',
              'test_metrics','test_momentum_hand','test_parameter_ownership','test_sigmoid_extremes',
              'test_tape_independence','test_trace_and_atomic_failure','test_trainer_resume')
SOURCES = tuple(HERE / name for name in ('SOURCE.md','PROTOCOL.md','model.py','recreate.py','test_model.py')) + (
    ROOT / 'research/neural_networks/array_autodiff/engine.py',)


def load_tape():
    path = ROOT / 'research/neural_networks/array_autodiff/engine.py'
    name = 'nature_symmetry_independent_array_tape'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name,path)
        module = importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return sys.modules[name]


def tape_loss_gradient(theta,x,y):
    """Separate graph; never calls the manual forward/loss/gradient functions."""
    engine=load_tape();tape=engine.Tape()
    banks=[tape.leaf(value) for value in (theta[:12].reshape(6,2),theta[12:14],theta[14:16].reshape(2,1),theta[16:])]
    half=tape.leaf(np.array(.5,dtype=np.float64));one=tape.leaf(np.array(1.,dtype=np.float64))
    def logistic(node):return tape.mul(half,tape.add(one,tape.tanh(tape.mul(node,half))))
    hidden=logistic(tape.add(tape.matmul(tape.leaf(x),banks[0]),banks[1]))
    probability=logistic(tape.add(tape.matmul(hidden,banks[2]),banks[3]))
    error=tape.sub(probability,tape.leaf(y))
    loss=tape.mul(half,tape.sum(tape.mul(error,error)))
    gradients=tape.backward(loss)
    return {'loss':float(tape.value(loss)), 'gradient':np.concatenate([gradients[node].ravel() for node in banks])}


def numerical_loss(theta,x,y):
    """Independent scalar objective; stable tanh identity, separate affine layout."""
    hidden=.5*(np.tanh((x@theta[:12].reshape(6,2)+theta[12:14])*.5)+1.)
    probability=.5*(np.tanh((hidden@theta[14:16].reshape(2,1)+theta[16:])*.5)+1.)
    return .5*float(np.sum((probability-y)**2))


def comparison(name,actual,expected,atol=1e-12,rtol=1e-10):
    a,b=np.asarray(actual,dtype=np.float64),np.asarray(expected,dtype=np.float64)
    if a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('matching nonempty finite comparison arrays required')
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol<0 or rtol<0:
        raise ValueError('nonnegative finite tolerances required')
    errors=np.abs(a-b).ravel();allowance=(atol+rtol*np.maximum(np.abs(a),np.abs(b))).ravel()
    if not np.isfinite(errors).all() or not np.isfinite(allowance).all():raise ValueError('nonfinite comparison arithmetic')
    return dict(name=name,coordinates=a.size,atol=atol,rtol=rtol,actual=a.ravel().tolist(),
                expected=b.ravel().tolist(),absolute_errors=errors.tolist(),allowances=allowance.tolist(),
                max_absolute_error=float(errors.max()),passed=bool(np.all(errors<=allowance)))


def fixtures():
    return {'moderate':np.linspace(-.23,.31,17,dtype=np.float64),
            'saturation':m.pack(np.linspace(-12.,12.,12).reshape(6,2),np.array([-15.,15.]),
                               np.array([[8.],[-9.]]),np.array([.4]))}


def gradient_audits():
    x,y=m.data();rows=[]
    for name,theta in fixtures().items():
        manual=m.loss_gradient(theta,x,y);tape=tape_loss_gradient(theta,x,y)
        for key in ('loss','gradient'):rows.append(comparison(name+'_tape_'+key,manual[key],tape[key]))
        for h in DIFFERENCE_STEPS:
            finite=[]
            for i in range(m.PARAMETERS):
                plus,minus=theta.copy(),theta.copy();plus[i]+=h;minus[i]-=h
                finite.append((numerical_loss(plus,x,y)-numerical_loss(minus,x,y))/(2*h))
            rows.append(comparison(name+'_central_h_'+str(h),manual['gradient'],finite,1e-7,1e-5))
    return rows


def rejected(action):
    try:action()
    except (ValueError,StopIteration):return True
    return False


def defects():
    x,y=m.data();theta=fixtures()['moderate'];actual=m.loss_gradient(theta,x,y)
    expected=tape_loss_gradient(theta,x,y)['gradient']
    h,p=actual['hidden'],actual['probabilities'];w2=theta[14:16].reshape(2,1)
    wrong=p-y;wrong_hidden=(wrong@w2.T)*h*(1-h)
    missing=m.pack(x.T@wrong_hidden,wrong_hidden.sum(axis=0),h.T@wrong,wrong.sum(axis=0))
    last_only=m.loss_gradient(theta,x[-1:],y[-1:])['gradient']
    velocity=np.linspace(.04,-.04,17);hand_theta=np.linspace(-.2,.2,17);hand_gradient=np.linspace(-.3,.1,17)
    correct_v=.9*velocity-.1*hand_gradient
    rows=[dict(name='missing_output_sigmoid_factor',detected=not comparison('bad',missing,expected)['passed']),
          dict(name='last_case_overwrites_shared_sum',detected=not comparison('bad',last_only,expected)['passed']),
          dict(name='mean_instead_of_sum',detected=not comparison('bad',-.1*actual['gradient']/64.,-.1*actual['gradient'])['passed']),
          dict(name='wrong_gradient_sign',detected=not comparison('bad',.9*velocity+.1*hand_gradient,correct_v)['passed']),
          dict(name='gradient_instead_of_velocity',detected=not comparison('bad',.9*hand_gradient-.1*hand_gradient,correct_v)['passed'])]
    trainer=m.Trainer(909,budget=3,parameters=theta);trainer.step();checkpoint=trainer.state_dict()
    correct=m.Trainer.from_state_dict(checkpoint);wrong_state=json.loads(m.canonical(checkpoint));wrong_state['velocity']=[0.]*17
    reset=m.Trainer.from_state_dict(wrong_state)
    good_row,bad_row=correct.step(),reset.step()
    rows.append(dict(name='reset_velocity_resume',detected=good_row!=bad_row and correct.state_dict()!=reset.state_dict()))
    wrong_y=y.copy();wrong_y[0,0]=1-wrong_y[0,0]
    duplicate=x.copy();duplicate[-1]=duplicate[0]
    violations={'wrong_label':rejected(lambda:m.audit_data(x,wrong_y)),
                'duplicate_or_missing_vector':rejected(lambda:m.audit_data(duplicate,y)),
                'extra_sweep':rejected(lambda:m.audit_budget([{'sweep':i} for i in range(1,4)],budget=2))}
    rows.append(dict(name='data_and_budget_manifest',detected=all(violations.values()),violations=violations))
    return rows


def representation_audits():
    x,y=m.data();theta=m.rounded_figure_parameters();a=m.forward(theta,x)
    w1,b1,w2,b2=m.unpack(theta);swapped=m.pack(w1[:,::-1].copy(),b1[::-1].copy(),w2[::-1].copy(),b2)
    row=comparison('hidden_unit_permutation',a['probabilities'],m.forward(swapped,x)['probabilities'])
    predictions=(a['probabilities']>=.5).astype(float)
    # Fixed known cases: all zeros is symmetric; only the final bit on is not.
    cases=bool(predictions[0,0]==1 and predictions[1,0]==0)
    return dict(permutation=row,known_cases=cases,passed=row['passed'] and cases)


def unit_tests():
    import test_model
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_model)
    def names(s):
        for item in s:
            if isinstance(item,unittest.TestSuite):yield from names(item)
            else:yield item.id()
    inventory=sorted(names(suite));expected=['test_model.ModelTests.'+name for name in TEST_NAMES]
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=0).run(suite)
    row=dict(declared_count=len(expected),discovered_count=len(inventory),inventory=inventory,
             inventory_matches=inventory==expected,tests_run=result.testsRun,failures=len(result.failures),
             errors=len(result.errors),skipped=len(result.skipped),expected_failures=len(result.expectedFailures),
             unexpected_successes=len(result.unexpectedSuccesses))
    row['passed']=result.wasSuccessful() and inventory==expected and result.testsRun==len(expected) and not result.skipped and not result.expectedFailures
    if not row['passed']:print(stream.getvalue(),file=sys.stderr)
    return row


def runtime():
    libraries=sorted((Path(np.__file__).resolve().parent.parent/'numpy.libs').glob('*openblas*'))
    backend=[]
    for path in libraries:
        library=ctypes.CDLL(str(path))
        symbol=next((getattr(library,name) for name in ('scipy_openblas_get_num_threads64_', 'openblas_get_num_threads64_', 'openblas_get_num_threads') if hasattr(library,name)),None)
        count=None
        if symbol is not None:symbol.restype=ctypes.c_int;count=int(symbol())
        backend.append(dict(library=path.name,observed_threads=count))
    return dict(python=platform.python_version(),numpy=np.__version__,platform=platform.system(),machine=platform.machine(),
                executable=sys.executable,prefix=sys.prefix,thread_environment={name:os.environ[name] for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
                loaded_blas=backend)


def source_hashes():
    return {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCES}


def preflight_record():
    tests=unit_tests();audits=gradient_audits();controls=defects();representation=representation_audits()
    theta=np.linspace(-.2,.2,17);velocity=np.linspace(.04,-.04,17);gradient=np.linspace(-.3,.1,17)
    actual_theta,actual_v=m.momentum_step(theta,velocity,gradient)
    hand=dict(velocity=comparison('hand_velocity',actual_v,.9*velocity-.1*gradient),
              parameters=comparison('hand_parameters',actual_theta,theta+(.9*velocity-.1*gradient)))
    rt=runtime();x,y=m.data()
    gates=dict(tests=tests['passed'],gradient_count=len(audits)==10,gradients=all(row['passed'] for row in audits),
               control_count=len(controls)==7,controls=all(row['detected'] for row in controls),
               representation=representation['passed'],hand=all(row['passed'] for row in hand.values()),
               data=m.audit_data(x,y),single_blas_thread=bool(rt['loaded_blas']) and all(row['observed_threads']==1 for row in rt['loaded_blas']))
    return dict(schema='nature_symmetry_preflight_v1',source_sha256=source_hashes(),runtime=rt,tests=tests,
                numerical=audits,controls=controls,representation=representation,hand=hand,gates=gates,passed=all(gates.values()))


def run_seed(seed, save_observation=None):
    trainer=m.Trainer(seed);trace=[];snapshots=[trainer.snapshot()];checkpoint=None
    phase='uninterrupted_training';suffix=[];resumed_snapshots=[];resumed=None
    try:
        while not trainer.done:
            row=trainer.step();trace.append(row)
            if row['sweep'] in m.SNAPSHOTS:snapshots.append(trainer.snapshot())
            if row['sweep']==500:checkpoint=json.loads(m.canonical(trainer.state_dict()))
        # Retain the scientific trajectory before any subsequent resume check can fail.
        initial=dict(seed=seed,trace=trace,snapshots=snapshots,final=trainer.snapshot(),
                     final_checkpoint=trainer.state_dict(),checkpoint_at_500=checkpoint)
        if save_observation:save_observation('uninterrupted',initial)
        phase='resume_verification'
        resumed=m.Trainer.from_state_dict(checkpoint)
        while not resumed.done:
            row=resumed.step();suffix.append(row)
            if row['sweep'] in m.SNAPSHOTS:resumed_snapshots.append(resumed.snapshot())
        expected_snapshots=[snapshot for snapshot in snapshots if snapshot['sweep']>500]
        continuation=dict(checkpoint_at_500=checkpoint,suffix_sweeps=len(suffix),suffix_equal=suffix==trace[500:],
                          snapshots_equal=resumed_snapshots==expected_snapshots,final_state_equal=resumed.state_dict()==trainer.state_dict(),
                          uninterrupted_suffix_sha256=m.digest(trace[500:]),resumed_suffix_sha256=m.digest(suffix))
        return dict(seed=seed,trace=trace,snapshots=snapshots,final=trainer.snapshot(),final_checkpoint=trainer.state_dict(),
                    resume=continuation,budget_passed=m.audit_budget(trace))
    except Exception:
        if save_observation:
            save_observation('failure_partial',dict(seed=seed,phase=phase,trace=trace,snapshots=snapshots,
                             last_committed_checkpoint=trainer.state_dict(),resume_trace=suffix,
                             resume_snapshots=resumed_snapshots,
                             last_resume_checkpoint=resumed.state_dict() if resumed is not None else None))
        raise


def study_record(preflight,save_seed=None,save_observation=None):
    if not preflight['passed']:raise ValueError('principal study cannot run after failed preflight')
    x,y=m.data();theta=m.rounded_figure_parameters();figure=m.loss_gradient(theta,x,y)
    rounded=dict(parameters=theta.tolist(),probabilities=figure['probabilities'].ravel().tolist(),hidden=figure['hidden'].tolist(),
                 loss=figure['loss'],metrics=m.metrics(figure['probabilities'],y),kind='supplied rounded Figure 1; no training')
    runs=[]
    for seed in SEEDS:
        row=run_seed(seed, None if save_observation is None else lambda phase,value:save_observation(seed,phase,value));runs.append(row)
        if save_seed:save_seed(row)
    gates=dict(preflight=preflight['passed'],five_declared_seeds=[row['seed'] for row in runs]==list(SEEDS),
               exact_budgets=all(row['budget_passed'] for row in runs),
               exact_snapshots=all([snapshot['sweep'] for snapshot in row['snapshots']]==list(m.SNAPSHOTS) for row in runs),
               five_resumes=all(row['resume']['suffix_sweeps']==925 and row['resume']['suffix_equal'] and row['resume']['snapshots_equal'] and row['resume']['final_state_equal'] for row in runs))
    return dict(schema='nature_symmetry_study_v1',source_sha256=source_hashes(),runtime=preflight['runtime'],preflight=preflight,
                data=m.data_record(x,y),always_negative=dict(accuracy=56/64,positive_recall=0.,negative_recall=1.),
                rounded_figure=rounded,runs=runs,gates=gates,passed=all(gates.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true',help='Only small tests/audits/controls, never principal training')
    action=parser.add_mutually_exclusive_group();action.add_argument('--output',type=Path)
    action.add_argument('--check',nargs='?',const=HERE/'results.json',type=Path)
    args=parser.parse_args();history=None;start=time.perf_counter()
    if args.output and args.output.exists():parser.error('refusing to replace existing evidence; choose a new explicit path')
    if args.output and not args.preflight:
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');history=HERE/'execution_history'/stamp;history.mkdir(parents=True)
        (history/'attempt.json').write_bytes(m.canonical(dict(started_utc=stamp,output=str(args.output.absolute()),source_sha256=source_hashes(),state='started')))
    try:
        preflight=preflight_record()
        if not preflight['passed']:raise ValueError('declared preflight failed')
        if args.preflight:record=preflight
        else:
            def save_seed(row):
                if history:(history/('seed_'+str(row['seed'])+'.json')).write_bytes(m.canonical(row))
            def save_observation(seed,phase,value):
                if history:(history/('seed_'+str(seed)+'_'+phase+'.json')).write_bytes(m.canonical(value))
            record=study_record(preflight,save_seed,save_observation)
        if not record['passed']:raise ValueError('declared evidence gates failed')
        # Round-trip catches nonfinite nested quantities and makes exact comparison types explicit.
        record=json.loads(m.canonical(record))
        if args.check and record!=json.loads(args.check.read_text()):raise ValueError('complete saved evidence differs')
        if args.output:
            args.output.write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n')
            if history:
                (history/'first_observation.json').write_bytes(args.output.read_bytes())
                metadata=dict(elapsed_seconds=time.perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat(),
                              runtime=record['runtime'],source_sha256=record['source_sha256'],results_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                              history_directory=str(history.relative_to(ROOT)),state='passed')
                (history/'completion.json').write_bytes(m.canonical(metadata))
                (HERE/'run_metadata.json').write_text(json.dumps(metadata,indent=2,sort_keys=True)+'\n')
        if args.preflight:print('PASS: 15 tests, 10 gradient groups, 7 control groups, hand/representation checks; no principal training')
        else:
            print('PASS: Nature symmetry study: 5 seeds, 1425 sweeps each, 5 exact resumes; accuracy is not a gate')
            for row in record['runs']:
                final=row['final'];metrics=final['metrics'];print(f"seed {row['seed']}: half-SSE={final['loss']:.6f}, errors={metrics['error_count']}/64, positive recall={metrics['positive_recall']:.3f}, negative recall={metrics['negative_recall']:.3f}")
        if args.check:print('PASS: complete source/runtime/observation replay')
        return 0
    except Exception as error:
        if history:(history/'failure.json').write_bytes(m.canonical(dict(type=type(error).__name__,message=str(error),elapsed_seconds=time.perf_counter()-start,source_sha256=source_hashes())))
        print('FAIL:',type(error).__name__,str(error),file=sys.stderr);return 1


if __name__=='__main__':raise SystemExit(main())
