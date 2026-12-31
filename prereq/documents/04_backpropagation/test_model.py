"""Declared boundary, derivative, state and fault tests; no principal study."""
import copy
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import model as m
import recreate as r


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x,self.y=m.data();self.theta=r.fixtures()['moderate']

    def test_data_manifest(self):
        self.assertEqual(self.x.shape,(64,6));self.assertEqual(int(self.y.sum()),8)
        self.assertTrue(m.audit_data(self.x,self.y))
        wrong=self.y.copy();wrong[0]=0
        with self.assertRaises(ValueError):m.audit_data(self.x,wrong)
        with self.assertRaises(ValueError):m.audit_data(self.x[:-1],self.y[:-1])

    def test_input_contract(self):
        for x in (self.x.tolist(),self.x.astype(np.float32),self.x[:0],np.ones((4,5)),np.full((2,6),np.inf)):
            with self.subTest(kind=type(x).__name__),self.assertRaises(ValueError):m.forward(self.theta,x)
        for theta in (self.theta.tolist(),self.theta[:16],np.full(17,np.nan)):
            with self.assertRaises(ValueError):m.forward(theta,self.x)
        for y in (self.y.ravel(),self.y+.25,self.y.astype(bool)):
            with self.assertRaises(ValueError):m.loss_gradient(self.theta,self.x,y)
        with self.assertRaises(ValueError):m.forward(np.full(17,1e308),np.full((2,6),1e308))

    def test_parameter_ownership(self):
        banks=m.unpack(self.theta);np.testing.assert_array_equal(m.pack(*banks),self.theta)
        banks[0][0,0]=999;self.assertNotEqual(self.theta[0],999)
        trainer=m.Trainer(909,budget=2,parameters=self.theta);before=trainer.state_dict()
        trainer.parameters[:]=9;trainer.velocity[:]=9
        returned=trainer.state_dict();returned['parameters'][0]=9
        self.assertEqual(before,trainer.state_dict())

    def test_initialization(self):
        np.testing.assert_array_equal(m.initialize(2),np.random.default_rng(2).uniform(-.3,.3,size=17))
        self.assertTrue(np.all(np.abs(m.initialize(0))<=.3))
        for seed in (-1,True,.5):
            with self.assertRaises(ValueError):m.initialize(seed)

    def test_sigmoid_extremes(self):
        values=m.sigmoid(np.array([-1000.,-1.,0.,1.,1000.]))
        self.assertTrue(np.isfinite(values).all());self.assertEqual(values[0],0.);self.assertEqual(values[-1],1.)
        self.assertEqual(values[2],.5);self.assertAlmostEqual(values[1]+values[3],1.)

    def test_metrics(self):
        result=m.metrics(np.array([[.5],[.4],[.1],[.9]]),np.array([[1.],[1.],[0.],[0.]]))
        self.assertEqual(result['confusion'],dict(true_positive=1,false_negative=1,true_negative=1,false_positive=1))
        self.assertEqual(result['positive_recall'],.5);self.assertEqual(result['negative_recall'],.5)
        with self.assertRaises(ValueError):m.metrics(np.array([[1.1]]),np.array([[1.]]))

    def test_momentum_hand(self):
        theta=np.linspace(-.2,.2,17);velocity=np.linspace(.04,-.04,17);gradient=np.linspace(-.3,.1,17)
        originals=[v.copy() for v in (theta,velocity,gradient)]
        actual_theta,actual_v=m.momentum_step(theta,velocity,gradient)
        np.testing.assert_array_equal(actual_v,.9*velocity-.1*gradient)
        np.testing.assert_array_equal(actual_theta,theta+actual_v)
        for before,after in zip(originals,(theta,velocity,gradient)):np.testing.assert_array_equal(before,after)

    def test_frozen_audits(self):
        rows=r.gradient_audits();self.assertEqual(len(rows),10);self.assertTrue(all(row['passed'] for row in rows))
        self.assertEqual(sum(row['coordinates'] for row in rows),138)
        # 2 scalar loss groups + 8 groups of all 17 gradient coordinates.

    def test_tape_independence(self):
        expected=m.loss_gradient(self.theta,self.x,self.y)
        with (patch.object(m,'loss_gradient',side_effect=AssertionError('manual forbidden')),
              patch.object(m,'forward',side_effect=AssertionError('manual forward forbidden'))):
            actual=r.tape_loss_gradient(self.theta,self.x,self.y)
            finite_loss=r.numerical_loss(self.theta,self.x,self.y)
        np.testing.assert_allclose(actual['gradient'],expected['gradient'],atol=1e-12,rtol=1e-10)
        self.assertAlmostEqual(finite_loss,expected['loss'])

    def test_figure_and_permutation(self):
        self.assertTrue(r.representation_audits()['passed'])
        p=m.forward(m.rounded_figure_parameters(),self.x)['probabilities']
        self.assertEqual(m.metrics(p,self.y)['error_count'],0)
        # Opposite-sign detectors with negative biases are not exact complements.
        h=m.forward(m.rounded_figure_parameters(),self.x)['hidden']
        self.assertFalse(np.allclose(h.sum(axis=1),1.))

    def test_trainer_resume(self):
        trainer=m.Trainer(909,budget=4,parameters=self.theta);trainer.step()
        restored=m.Trainer.from_state_dict(json.loads(m.canonical(trainer.state_dict())))
        while not trainer.done:self.assertEqual(trainer.step(),restored.step())
        self.assertEqual(trainer.state_dict(),restored.state_dict());self.assertEqual(trainer.snapshot(),restored.snapshot())
        with self.assertRaises(StopIteration):trainer.step()

    def test_checkpoint_invalid(self):
        trainer=m.Trainer(909,budget=3,parameters=self.theta);trainer.step();state=trainer.state_dict()
        for key,value in [('sweep',4),('sweep',True),('budget',0),('data_sha256','wrong'),('alpha',.5),
                          ('parameters',[0.]*16),('velocity',[math.nan]*17),('epsilon',True)]:
            changed=copy.deepcopy(state);changed[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):m.Trainer.from_state_dict(changed)
        changed=copy.deepcopy(state);changed['extra']=0
        with self.assertRaises(ValueError):m.Trainer.from_state_dict(changed)

    def test_trace_and_atomic_failure(self):
        trainer=m.Trainer(909,budget=2,parameters=self.theta);before=trainer.state_dict()
        real=m.loss_gradient(self.theta,self.x,self.y)
        with patch.object(m,'loss_gradient',side_effect=[real,ValueError('after-value failure')]):
            with self.assertRaises(ValueError):trainer.step()
        self.assertEqual(before,trainer.state_dict())
        row=trainer.step();self.assertEqual(row['sweep'],1);self.assertEqual(row['loss_before'],real['loss'])
        self.assertEqual(row['loss_after'],trainer.snapshot()['loss'])
        self.assertEqual(row['velocity_norm_after'],float(np.linalg.norm(trainer.velocity)))
        # A controlled fixture failure must preserve the observed prefix, not only its error.
        fixture=m.Trainer(909,budget=3,parameters=self.theta);original=fixture.step;calls=[];saved=[]
        def failing_step():
            if calls:raise ValueError('controlled second-step failure')
            calls.append(1);return original()
        with (patch.object(m,'Trainer',return_value=fixture),patch.object(fixture,'step',side_effect=failing_step)):
            with self.assertRaises(ValueError):r.run_seed(909,lambda phase,value:saved.append((phase,value)))
        self.assertEqual(saved[0][0],'failure_partial')
        self.assertEqual(len(saved[0][1]['trace']),1)
        self.assertEqual(saved[0][1]['last_committed_checkpoint']['sweep'],1)


    def test_budget_rejection(self):
        self.assertTrue(m.audit_budget([{'sweep':1},{'sweep':2}],2))
        for trace in ([{'sweep':1}],[{'sweep':1},{'sweep':1}],[{'sweep':1},{'sweep':2},{'sweep':3}]):
            with self.assertRaises(ValueError):m.audit_budget(trace,2)

    def test_defect_controls(self):
        rows=r.defects();self.assertEqual(len(rows),7);self.assertTrue(all(row['detected'] for row in rows))
        self.assertEqual(set(rows[-1]['violations']),{'wrong_label','duplicate_or_missing_vector','extra_sweep'})
        with self.assertRaises(ValueError):r.comparison('bad',[math.nan],[0.])
        with self.assertRaises(ValueError):r.comparison('bad',[0.],[0.,0.])


if __name__=='__main__':unittest.main()
