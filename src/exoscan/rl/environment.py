import numpy as np
class FollowUpEnv:
    """Toy follow-up simulation. Hidden labels/outcomes are synthetic, not calibrated astrophysics."""
    def __init__(self,probabilities,uncertainties,truth,budget=6,detect=.85,false_alarm=.05,seed=None):
        self.p=np.asarray(probabilities,float);self.u=np.asarray(uncertainties,float);self.truth=np.asarray(truth,int)
        if not(len(self.p)==len(self.u)==len(self.truth)):raise ValueError('arrays must align')
        if np.any((self.p<0)|(self.p>1)):raise ValueError('scores must lie in [0,1]')
        self.budget=int(budget);self.detect=detect;self.false_alarm=false_alarm;self.rng=np.random.default_rng(seed);self.reset()
    def reset(self):self.remaining=self.budget;self.observed=np.zeros(len(self.p),bool);self.done=(self.budget<=0 or len(self.p)==0);return self.state()
    def state(self):return np.r_[self.p,self.u,self.observed.astype(float),self.remaining/max(self.budget,1)]
    def step(self,action):
        if self.done:raise RuntimeError('episode done; reset first')
        i=int(action)
        if i<0 or i>=len(self.p):raise IndexError('action out of range')
        if self.observed[i]:raise ValueError('candidate already observed')
        self.observed[i]=True;self.remaining-=1
        success_prob=self.detect if self.truth[i] else self.false_alarm
        detection=int(self.rng.random()<success_prob);reward=1. if detection else -.15
        self.done=self.remaining<=0 or self.observed.all()
        return self.state(),reward,self.done,{'index':i,'simulated_detection':detection}
