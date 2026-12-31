'use strict';
const assert = require('node:assert/strict');
const M = require('../source/model.js');
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-10,`${a} != ${b}`);
let assertions=0;
function test(name,fn){fn();assertions++;console.log('PASS '+name);}
// Independent exact fixtures and finite-difference comparisons, not copies of UI formulas.
for(const [x,h,dy,slope] of [[2,.5,2.25,4.5],[2,-.5,-1.75,3.5],[1,1,3,3],[1,.1,.21,2.1],[1,-.1,-.19,1.9],[-2,-.5,2.25,-4.5]])test(`square ${x},${h}`,()=>{const r=M.square(x,h);close(r.delta,dy);close(r.slope,slope);close(r.next-r.old,dy);});
test('zero quotient distinct from derivative',()=>{const r=M.square(2,0);assert.equal(r.slope,null);assert.equal(r.derivative,4);assert.equal(r.delta,0);});
test('tiny nonzero h uses stable identity',()=>{close(M.square(2,1e-12).slope,4+1e-12);assert.notEqual(M.square(2,1e-12).delta,0);});
for(const h of [-1,-.1,0,.1,1])test(`corner ${h}`,()=>{const r=M.corner(h);assert.equal(r.derivative,null);assert.equal(r.slope,h===0?null:(h<0?-1:1));});
for(const [x,y,dx,dy,p,a,n] of [[2,1,.1,-.2,-.2,-.19,6.81],[1,2,.1,-.2,-.4,-.39,6.61],[-2,1,-.1,.2,1,1.01,8.01],[2,1,0,-.2,-.6,-.6,6.4]])test(`partial ${x},${y},${dx},${dy}`,()=>{const r=M.partial(x,y,dx,dy);close(r.predicted,p);close(r.actual,a);close(r.next,n);close(r.actual,(x+dx)**2+3*(y+dy)-(x*x+3*y));assert.deepEqual(r.gradient,[2*x,3]);close(r.error,dx*dx);});
for(const [rate,nx,ny,l] of [[0,3,4,12.5],[.25,2.25,3,7.03125],[1,0,0,0],[1.5,-1.5,-2,3.125],[2,-3,-4,12.5],[3,-6,-8,50]])test(`step (3,4) rate ${rate}`,()=>{const r=M.step(3,4,rate);close(r.nextX,nx);close(r.nextY,ny);close(r.newLoss,l);assert.deepEqual(r.gradient,[3,4]);});
for(const [rate,l] of [[0,2.5],[.5,.625],[1,0],[1.5,.625],[2,2.5],[2.5,5.625]])test(`step (2,-1) rate ${rate}`,()=>close(M.step(2,-1,rate).newLoss,l));
test('zero gradient at origin',()=>{const r=M.step(0,0,3);close(r.newLoss,0);assert.deepEqual(r.gradient,[0,0]);});
test('nonzero loss underflow does not mean origin',()=>{const r=M.step(1e-200,0,3);assert.equal(r.oldLoss,0);assert.equal(r.newLoss,0);assert.equal(r.oldLossUnderflow,true);assert.equal(r.newLossUnderflow,true);assert.notEqual(r.x,0);assert.notEqual(r.gradient[0],0);assert.notEqual(r.nextX,0);});
for(const x of [1e-8,1e-100])test(`representable small loss ${x}`,()=>{const r=M.step(x,0,3);assert.ok(r.oldLoss>0);assert.ok(r.newLoss>0);assert.equal(r.oldLossUnderflow,false);assert.equal(r.newLossUnderflow,false);close(r.newLoss/r.oldLoss,4);});
test('actual origin is distinct from underflow',()=>{const r=M.step(0,0,3);assert.equal(r.oldLossUnderflow,false);assert.equal(r.newLossUnderflow,false);});
test('nonzero subnormal losses can round to equality despite decrease',()=>{const r=M.step(3e-162,0,.01);assert.equal(r.oldLoss,Number.MIN_VALUE);assert.equal(r.newLoss,Number.MIN_VALUE);assert.equal(r.oldLossUnderflow,false);assert.equal(r.newLossUnderflow,false);assert.ok(r.nextX<r.x);assert.equal(99*99/10000,.9801);});
console.log(`${assertions} independent mathematical fixtures passed`);
