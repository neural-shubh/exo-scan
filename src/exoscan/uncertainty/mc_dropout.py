import torch
from torch import nn
def predict_mc(model,g,l,passes=25):
    if passes<2:raise ValueError('passes must be >=2')
    device=next(model.parameters()).device;model.eval()
    for m in model.modules():
        if isinstance(m,nn.Dropout):m.train()
    g=torch.as_tensor(g,dtype=torch.float32,device=device);l=torch.as_tensor(l,dtype=torch.float32,device=device)
    with torch.no_grad():s=torch.stack([torch.sigmoid(model(g,l)) for _ in range(passes)])
    model.eval();return {'mean':s.mean(0).cpu().numpy(),'variance':s.var(0,unbiased=True).cpu().numpy(),'samples':s.cpu().numpy()}
