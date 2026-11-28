import argparse,pathlib,numpy as np,torch
from exoscan.rl import FollowUpEnv,PPOAgent
def sample(rng,n=32,budget=6):
 y=rng.binomial(1,.25,n);p=np.where(y,rng.uniform(.5,.9,n),rng.uniform(.05,.4,n));u=rng.uniform(.02,.3,n);return FollowUpEnv(p,u,y,budget=budget,seed=int(rng.integers(1e8)))
def main():
 q=argparse.ArgumentParser();q.add_argument('--episodes',type=int,default=400);q.add_argument('--seed',type=int,default=42);q.add_argument('--output',default='models/ppo.pt');a=q.parse_args();rng=np.random.default_rng(a.seed);e=sample(rng);agent=PPOAgent(len(e.reset()),len(e.p))
 for ep in range(a.episodes):
  env=sample(rng);s=env.reset();tr={'states':[],'actions':[],'logp':[],'values':[],'rewards':[]}
  while not env.done:
   action,lp,v=agent.act(s,mask=env.observed);ns,r,done,_=env.step(action);tr['states'].append(s);tr['actions'].append(action);tr['logp'].append(lp);tr['values'].append(float(v.detach()));tr['rewards'].append(r);s=ns
  tr['returns']=agent.returns(tr['rewards']);agent.update(tr)
  if (ep+1)%50==0:print('episode',ep+1,'return',round(sum(tr['rewards']),3))
 pathlib.Path(a.output).parent.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':agent.net.state_dict(),'seed':a.seed},a.output);print('Saved:',a.output)
if __name__=='__main__':main()
