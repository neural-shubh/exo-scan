import numpy as np,torch
from torch.utils.data import Dataset
class ViewsDataset(Dataset):
    def __init__(self,global_view,local_view,labels):
        self.g=np.asarray(global_view,dtype=np.float32);self.l=np.asarray(local_view,dtype=np.float32);self.y=np.asarray(labels,dtype=np.float32)
        if self.g.ndim!=2 or self.l.ndim!=2 or len(self.g)!=len(self.l) or len(self.y)!=len(self.g):raise ValueError('expected aligned 2D views and labels')
    @classmethod
    def from_npz(cls,path):
        d=np.load(path,allow_pickle=False);need={'global_view','local_view','labels'}
        if not need.issubset(d.files):raise ValueError(f'Missing NPZ keys: {need-set(d.files)}')
        return cls(d['global_view'],d['local_view'],d['labels'])
    def __len__(self):return len(self.y)
    def __getitem__(self,i):return torch.from_numpy(self.g[i]),torch.from_numpy(self.l[i]),torch.tensor(self.y[i])
