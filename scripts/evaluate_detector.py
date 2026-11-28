import argparse,json,numpy as np,torch
from exoscan.detection import DualViewCNN
from exoscan.evaluation.metrics import classification_metrics
def main():
 p=argparse.ArgumentParser();p.add_argument('--npz',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--threshold',type=float,default=.5);a=p.parse_args();d=np.load(a.npz);ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);m=DualViewCNN();m.load_state_dict(ck['state_dict']);m.eval()
 with torch.no_grad():prob=torch.sigmoid(m(torch.tensor(d['global_view'],dtype=torch.float32),torch.tensor(d['local_view'],dtype=torch.float32))).numpy()
 print(json.dumps(classification_metrics(d['labels'],prob,a.threshold),indent=2))
if __name__=='__main__':main()
