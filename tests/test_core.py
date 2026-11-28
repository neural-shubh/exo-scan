import numpy as np,torch,pytest
from exoscan.preprocessing.lightcurve import clean_light_curve,detrend,make_views
from exoscan.detection.model import DualViewCNN
from exoscan.uncertainty import predict_mc
from exoscan.evaluation.metrics import classification_metrics
from exoscan.evaluation.injection import inject_box
from exoscan.rl.environment import FollowUpEnv
def test_clean():
 t,f=clean_light_curve([2,1,1,np.nan,3],[2,1,5,8,3]);assert np.all(np.diff(t)>0)
def test_views():
 t=np.linspace(0,12,500);g,l=make_views(t,np.ones_like(t),2,0);assert g.shape==(512,) and l.shape==(256,)
def test_model_mc():
 m=DualViewCNN();assert m(torch.randn(2,512),torch.randn(2,256)).shape==(2,);r=predict_mc(m,torch.randn(2,512),torch.randn(2,256),3);assert r['mean'].shape==(2,)
def test_metrics_injection():
 assert classification_metrics([0,1],[.1,.9])['pr_auc']==1.;f,mask=inject_box(np.arange(10),np.ones(10),5,0,1,.02);assert mask.any() and f.min()<1
def test_rl():
 e=FollowUpEnv([.8,.2],[.1,.2],[1,0],budget=1);e.step(0);assert e.done
