"""Exact small OBS-style sequential rounding, not the blocked production GPTQ kernel.
Uses a frozen symmetric grid per row; calibration/held-out layer inputs stay separate.
"""
import numpy as np
import torch
from quantize_basics import ROOT

def obs_round(w,x,bits=4,damping=.01):
    """w: (out,in), x: (samples,in). Return dequantized grid points (out,in)."""
    w=np.asarray(w,dtype=np.float64);x=np.asarray(x,dtype=np.float64)
    if w.ndim!=2 or x.ndim!=2 or w.shape[1]!=x.shape[1] or len(x)==0:
        raise ValueError('compatible nonempty matrices required')
    if not 2<=bits<=8 or damping<=0: raise ValueError('bits in 2..8, positive damping required')
    h=2*x.T@x/len(x)                                   # (in,in)
    ridge=damping*max(float(np.diag(h).mean()),1e-12)
    h=h+ridge*np.eye(w.shape[1])                        # (in,in)
    inv=np.linalg.inv(h)                               # (active,active)
    hi=2**(bits-1)-1
    scale=np.max(np.abs(w),axis=1,keepdims=True)/hi      # (out,1)
    scale=np.where(scale==0,1,scale)                    # (out,1)
    work=w.copy();q=np.zeros_like(w)                    # (out,in)
    for j in range(w.shape[1]):
        rounded=np.clip(np.rint(work[:,j:j+1]/scale),-hi,hi)*scale # (out,1)
        error=work[:,j:j+1]-rounded                    # (out,1)
        q[:,j:j+1]=rounded                            # (out,1)
        # delta = -error * inverse[:,0]/inverse[0,0], on the active coordinates.
        work[:,j:]-=error*inv[0:1,:]/inv[0,0]           # (out,active)
        if inv.shape[0]>1:
            inv=inv[1:,1:]-np.outer(inv[1:,0],inv[0,1:])/inv[0,0] # (active-1,active-1)
    return q

def one_update():
    h=np.array([[2.,1.],[1.,2.]])                      # (2,2)
    inv=np.linalg.inv(h)                               # (2,2)
    w=np.array([.3,.4]);rounded=.25                    # (2,)
    error=w[0]-rounded;delta=-error*inv[:,0]/inv[0,0]   # (2,)
    print('H=',h.tolist(),'H_inverse=',inv.tolist())
    print('w=',w,'q0=',rounded,'delta=',delta,'new=',w+delta)
    print('quadratic loss cost=',.5*delta@h@delta,'predicted=',error**2/(2*inv[0,0]))
    print('without compensation cost=',.5*np.array([-error,0.])@h@np.array([-error,0.]))

def main():
    one_update()
    data=torch.load(ROOT/'runs/41/layer.pt',map_location='cpu',weights_only=True)
    w=data['w'][:64,:128].numpy();x=data['x'][:,:128].numpy() # (64,128), (256,128)
    train,held=x[:128],x[128:]                          # (128,128) each
    hi=7.;s=np.max(np.abs(w),axis=1,keepdims=True)/hi    # (64,1)
    rtn=np.rint(w/s).clip(-hi,hi)*s                     # (64,128)
    q=obs_round(w,train)
    print('actual layer submatrix',w.shape,'calibration',train.shape,'held-out',held.shape)
    for name,ww in [('RTN',rtn),('toy-GPTQ',q)]:
        print(f'{name}: weight_MSE={np.mean((w-ww)**2):.8g}, calibration_output_MSE={np.mean((train@(w-ww).T)**2):.8g}, heldout_output_MSE={np.mean((held@(w-ww).T)**2):.8g}')

if __name__=='__main__': main()
