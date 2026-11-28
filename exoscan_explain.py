import numpy as np
import torch
from exoscan_model import Net

V, O = np.load("views2.npz"), np.load("oof2.npz")
assert np.array_equal(V["kepid"], O["kepid"]), "views2.npz and oof2.npz come from different runs"

dev = "cuda" if torch.cuda.is_available() else "cpu"

net = Net().to(dev)
net.load_state_dict(torch.load("cnn2.pt", map_location=dev))
net.eval()   
T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)

def ig(g, l, steps=32):                                  # attribution of the planet logit to each time bin; baseline = flat (all zeros) view
    a = torch.linspace(0, 1, steps, device=dev).view(-1, 1, 1)
    xg = (a * g.view(1, 1, -1)).requires_grad_(True)
    xl = (a * l.view(1, 1, -1)).requires_grad_(True)
    net(xg, xl).sum().backward()

    return (g * xg.grad.mean(0)[0]).detach().cpu().numpy(), (l * xl.grad.mean(0)[0]).detach().cpu().numpy()

G2, L2 = V["g"][:, 2], V["l"][:, 2]

A = [ig(T(G2[i]), T(L2[i])) for i in range(len(G2))]

np.savez_compressed("app_data.npz",
                    kepid=V["kepid"], 
                    plnt=V["plnt"], y=V["y"], 
                    p=O["p"], u=O["u"], 
                    g2=G2.astype(np.float16), 
                    l2=L2.astype(np.float16),
                    ig_g=np.array([a[0] for a in A], np.float16), ig_l=np.array([a[1] for a in A], np.float16))

print("saved app_data.npz for", len(G2), "TCEs")