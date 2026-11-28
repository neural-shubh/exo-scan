import numpy as np
class RandomBaseline:
 def select(self,env):return int(np.random.choice(np.flatnonzero(~env.observed)))
class ProbabilityBaseline:
 def select(self,env):s=env.p.copy();s[env.observed]=-np.inf;return int(np.argmax(s))
class UncertaintyBaseline:
 def select(self,env):s=env.u.copy();s[env.observed]=-np.inf;return int(np.argmax(s))
