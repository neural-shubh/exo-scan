import torch
from torch import nn
class Branch(nn.Module):
    def __init__(self,dropout=.2):
        super().__init__();self.layers=nn.Sequential(nn.Conv1d(1,32,7,padding=3),nn.BatchNorm1d(32),nn.GELU(),nn.MaxPool1d(2),nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.GELU(),nn.MaxPool1d(2),nn.Conv1d(64,96,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(dropout),nn.Linear(96,64),nn.GELU())
    def forward(self,x):
        if x.ndim==2:x=x.unsqueeze(1)
        return self.layers(x)
class DualViewCNN(nn.Module):
    """Separate CNN encoders for global phase and transit-local morphology."""
    def __init__(self,dropout=.25):
        super().__init__();self.global_encoder=Branch(dropout);self.local_encoder=Branch(dropout);self.head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,1))
    def forward(self,global_view,local_view):
        return self.head(torch.cat([self.global_encoder(global_view),self.local_encoder(local_view)],dim=1)).squeeze(-1)
