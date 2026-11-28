import numpy as np,torch
from torch import nn
from torch.distributions import Categorical
class ActorCritic(nn.Module):
 def __init__(self,sd,ad,h=96):
  super().__init__();self.body=nn.Sequential(nn.Linear(sd,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh());self.actor=nn.Linear(h,ad);self.critic=nn.Linear(h,1)
 def forward(self,x):z=self.body(x);return self.actor(z),self.critic(z).squeeze(-1)
class PPOAgent:
 def __init__(self,sd,ad,lr=3e-4,gamma=.98,clip=.2):self.net=ActorCritic(sd,ad);self.opt=torch.optim.Adam(self.net.parameters(),lr=lr);self.gamma=gamma;self.clip=clip
 def act(self,state,mask=None,deterministic=False):
  x=torch.tensor(state,dtype=torch.float32).unsqueeze(0);logits,val=self.net(x)
  if mask is not None:logits=logits.masked_fill(torch.tensor(mask,dtype=torch.bool).unsqueeze(0),-1e9)
  d=Categorical(logits=logits);a=d.probs.argmax(-1) if deterministic else d.sample();return int(a.item()),d.log_prob(a).squeeze(),val.squeeze()
 def returns(self,rewards):
  r=0;out=[]
  for x in reversed(rewards):r=x+self.gamma*r;out.append(r)
  return list(reversed(out))
 def update(self,tr,epochs=4):
  s=torch.tensor(np.array(tr['states']),dtype=torch.float32);a=torch.tensor(tr['actions']);old=torch.stack(tr['logp']).detach();ret=torch.tensor(tr['returns'],dtype=torch.float32);adv=ret-torch.tensor(tr['values'],dtype=torch.float32)
  if len(adv)>1:adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
  for _ in range(epochs):
   logits,v=self.net(s);d=Categorical(logits=logits);lp=d.log_prob(a);ratio=(lp-old).exp();actor=-torch.minimum(ratio*adv,ratio.clamp(1-self.clip,1+self.clip)*adv).mean();critic=(v-ret).pow(2).mean();loss=actor+.5*critic-.01*d.entropy().mean();self.opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),.5);self.opt.step()
