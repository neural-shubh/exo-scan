import numpy as np
from scipy.signal import medfilt

def clean_light_curve(time, flux):
    t=np.asarray(time,float).ravel(); f=np.asarray(flux,float).ravel()
    if t.shape!=f.shape: raise ValueError('time/flux lengths differ')
    ok=np.isfinite(t)&np.isfinite(f); t,f=t[ok],f[ok]
    order=np.argsort(t);t,f=t[order],f[order]
    keep=np.r_[True,np.diff(t)>0]
    t,f=t[keep],f[keep]
    if len(t)<2: raise ValueError('Need >=2 finite unique samples')
    return t,f

def detrend(flux,kernel=101):
    f=np.asarray(flux,float)
    if f.ndim!=1 or len(f)<5: raise ValueError('flux must be 1D, length >=5')
    k=min(int(kernel),len(f) if len(f)%2 else len(f)-1);k=max(3,k);k-=1 if k%2==0 else 0
    trend=medfilt(f,kernel_size=k); trend=np.where(np.abs(trend)<1e-8,1.,trend)
    return f/trend,trend

def fold(time,flux,period,epoch):
    if period<=0: raise ValueError('period must be positive')
    phase=((np.asarray(time)-epoch+period/2)%period)/period-.5
    ix=np.argsort(phase);return phase[ix],np.asarray(flux)[ix]

def _resample(x,y,n):
    grid=np.linspace(x.min(),x.max(),n)
    return np.interp(grid,x,y).astype(np.float32)

def make_views(time,flux,period,epoch,global_n=512,local_n=256,local_halfwidth=.15):
    ph,ff=fold(time,flux,period,epoch)
    glob=_resample(ph,ff,global_n)
    mask=np.abs(ph)<=local_halfwidth
    xx,yy=(ph[mask],ff[mask]) if mask.sum()>=2 else (ph,ff)
    local=_resample(xx,yy,local_n)
    def normalize(x):
        s=x.std();return ((x-x.mean())/(s if s>1e-8 else 1)).astype(np.float32)
    return normalize(glob),normalize(local)
