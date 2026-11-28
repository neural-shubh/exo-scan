import argparse,numpy as np,torch
from exoscan.rl import FollowUpEnv,PPOAgent
from exoscan.rl.baselines import RandomBaseline,ProbabilityBaseline,UncertaintyBaseline
def newenv(seed,n=40,budget=8):
 r=np.random.default_rng(seed);y=r.binomial(1,.22,n);p=np.where(y,r.uniform(.5,.9,n),r.uniform(.05,.4,n));u=r.uniform(.02,.3,n);return FollowUpEnv(p,u,y,budget=budget,seed=seed)
def run(env,policy):
 env.reset();total=0
 while not env.done:
  if policy=='ppo':act,_,_=agent.act(env.state(),mask=env.observed,deterministic=True)
  else:act={'random':RandomBaseline(),'probability':ProbabilityBaseline(),'uncertainty':UncertaintyBaseline()}[policy].select(env)
  _,r,_,_=env.step(act);total+=r
 return total
def main():
 global agent
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--episodes',type=int,default=100);p.add_argument('--seed',type=int,default=42);a=p.parse_args();e=newenv(a.seed);agent=PPOAgent(len(e.state()),len(e.p));ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);agent.net.load_state_dict(ck['state_dict']);agent.net.eval();res={k:[] for k in ['random','probability','uncertainty','ppo']};rng=np.random.default_rng(a.seed)
 for _ in range(a.episodes):
  seed=int(rng.integers(1e9))
  for k in res:res[k].append(run(newenv(seed),k))
 for k,v in res.items():print(k,'mean=',round(float(np.mean(v)),3),'std=',round(float(np.std(v,ddof=1)),3))
if __name__=='__main__':main()
