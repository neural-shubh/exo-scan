import numpy as np
def inject_box(time,flux,period,epoch,duration,depth,rng=None):
    if period<=0 or duration<=0 or depth<0:raise ValueError('period/duration positive and depth nonnegative')
    t=np.asarray(time);f=np.asarray(flux,float).copy();phase_dist=np.abs(((t-epoch+period/2)%period)-period/2);mask=phase_dist<=duration/2
    f[mask]*=(1-depth);return f,mask
