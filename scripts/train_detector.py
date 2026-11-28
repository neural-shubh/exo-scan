import argparse,random,pathlib,numpy as np,torch
from torch.utils.data import DataLoader,Subset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score
from exoscan.detection import DualViewCNN,ViewsDataset
def main():
 p=argparse.ArgumentParser();p.add_argument('--npz',required=True);p.add_argument('--output',default='models/dual_view.pt');p.add_argument('--epochs',type=int,default=25);p.add_argument('--seed',type=int,default=42);a=p.parse_args();np.random.seed(a.seed);random.seed(a.seed);torch.manual_seed(a.seed)
 d=np.load(a.npz,allow_pickle=False);ds=ViewsDataset(d['global_view'],d['local_view'],d['labels']);groups=d['groups'] if 'groups' in d.files else np.arange(len(ds));tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=a.seed).split(np.zeros(len(ds)),ds.y,groups));tl=DataLoader(Subset(ds,tr),batch_size=32,shuffle=True);vl=DataLoader(Subset(ds,va),batch_size=64)
 dev='cuda' if torch.cuda.is_available() else 'cpu';m=DualViewCNN().to(dev);pos=max(ds.y[tr].sum(),1);neg=max(len(tr)-pos,1);criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg/pos,dtype=torch.float32,device=dev));opt=torch.optim.AdamW(m.parameters(),lr=1e-3);best=-1
 for ep in range(a.epochs):
  m.train();losses=[]
  for g,l,y in tl:g,l,y=g.to(dev),l.to(dev),y.to(dev);opt.zero_grad();loss=criterion(m(g,l),y);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(loss.item())
  m.eval();ys=[];ps=[]
  with torch.no_grad():
   for g,l,y in vl:ps.extend(torch.sigmoid(m(g.to(dev),l.to(dev))).cpu().numpy());ys.extend(y.numpy())
  ap=average_precision_score(ys,ps) if len(set(ys))>1 else float('nan');print(f'{ep+1}/{a.epochs} loss={np.mean(losses):.4f} val_AP={ap:.4f}')
  if ap>best:pathlib.Path(a.output).parent.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':m.state_dict(),'seed':a.seed,'validation_ap':float(ap)},a.output);best=ap
 print('best validation AP:',best,'saved',a.output)
if __name__=='__main__':main()
