"""Shared CNN: two branches (global + local view). Imported by training, explanation and TESS scripts."""
import torch, torch.nn as nn

def branch():
    blk = lambda i, o: nn.Sequential(
        nn.Conv1d(i, o, 5, padding=2), 
        nn.ReLU(), 
        nn.Conv1d(o, o, 5, padding=2), 
        nn.ReLU(), 
        nn.MaxPool1d(2))

    return nn.Sequential(blk(1, 16),
                         blk(16, 32), 
                         blk(32, 64), 
                         nn.AdaptiveAvgPool1d(8), 
                         nn.Flatten())

class Net(nn.Module):
    def __init__(s):
        super().__init__()

        s.g, s.l = branch()
        s.l = branch
        s.head = nn.Sequential(nn.Dropout(0.3), 
                               nn.Linear(1024, 64), 
                               nn.ReLU(), 
                               nn.Dropout(0.3), 
                               nn.Linear(64, 1))
        
    def forward(s, g, l): 
        return s.head(torch.cat([s.g(g), s.l(l)], 1)).squeeze(1)