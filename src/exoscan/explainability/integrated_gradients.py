import torch
def integrated_gradients(model,g,l,steps=48):
    if steps<1:raise ValueError('steps must be >=1')
    dev=next(model.parameters()).device;g=torch.as_tensor(g,dtype=torch.float32,device=dev).reshape(1,-1);l=torch.as_tensor(l,dtype=torch.float32,device=dev).reshape(1,-1)
    model.eval();ag=torch.zeros_like(g);al=torch.zeros_like(l)
    for a in torch.linspace(0,1,steps,device=dev):
        gi=(a*g).detach().requires_grad_(True);li=(a*l).detach().requires_grad_(True);out=model(gi,li).sum();gr=torch.autograd.grad(out,(gi,li));ag+=gr[0].detach();al+=gr[1].detach()
    return {'global_attribution':(g*ag/steps).squeeze().cpu().numpy(),'local_attribution':(l*al/steps).squeeze().cpu().numpy()}
