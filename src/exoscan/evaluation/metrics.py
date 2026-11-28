import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,brier_score_loss,confusion_matrix
def classification_metrics(y,p,threshold=.5):
    y=np.asarray(y).astype(int);p=np.asarray(p,float);pred=p>=threshold
    return {'threshold':float(threshold),'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),'f1':float(f1_score(y,pred,zero_division=0)),'brier':float(brier_score_loss(y,p)),'confusion_matrix':confusion_matrix(y,pred).tolist(),'pr_auc':float(average_precision_score(y,p)) if len(np.unique(y))>1 else None,'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))>1 else None}
def topk_metrics(y,scores,k=10):
    y=np.asarray(y);order=np.argsort(-np.asarray(scores))[:min(k,len(y))];n=len(order)
    return {'precision_at_k':float(y[order].mean()) if n else 0.,'recall_at_k':float(y[order].sum()/y.sum()) if y.sum() else 0.}
