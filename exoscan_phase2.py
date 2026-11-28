import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from exoscan_model import Net

EPOCHS = 30
BATCH = 64
MC = 20
PREV = 0.23

views_data = np.load("views2.npz")
inject_data = np.load("inject2.npz")

y = views_data["y"]
kid = views_data["kepid"]
num_real = len(y)
num_injected = len(inject_data["kepid"])

device = "cuda" if torch.cuda.is_available() else "cpu"


def to_tensor(array):
    return torch.tensor(np.asarray(array), dtype=torch.float32, device=device)


def flatten_levels(array):
    reshaped = array.reshape(-1, 1, array.shape[-1])
    return to_tensor(reshaped)


def expand_sample_ids(indices):
    base = np.asarray(indices)[:, None] * 3
    return (base + np.arange(3)).ravel()


Gr = flatten_levels(views_data["g"])
Lr = flatten_levels(views_data["l"])
Gi = flatten_levels(inject_data["g"])
Li = flatten_levels(inject_data["l"])
yt = to_tensor(np.repeat(y, 3))


def fit(train_indices):
    sample_ids = torch.tensor(expand_sample_ids(train_indices), device=device)
    target_slice = yt[sample_ids]

    net = Net().to(device)
    optimizer = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)

    neg_count = (target_slice == 0).sum()
    pos_count = (target_slice == 1).sum()
    pos_weight = (neg_count / pos_count).reshape(1).float()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for _ in range(EPOCHS):
        net.train()
        permutation = torch.randperm(len(sample_ids), device=device)
        for batch_ids in sample_ids[permutation].split(BATCH):
            optimizer.zero_grad()
            logits = net(Gr[batch_ids], Lr[batch_ids])
            loss = criterion(logits, yt[batch_ids])
            loss.backward()
            optimizer.step()

    return net


def predict(net, global_views, local_views, row_indices):
    net.train()
    sample_ids = torch.tensor(expand_sample_ids(row_indices), device=device)

    with torch.no_grad():
        mc_samples = [
            torch.sigmoid(net(global_views[sample_ids], local_views[sample_ids]))
            for _ in range(MC)
        ]
        probs = torch.stack(mc_samples).cpu().numpy()

    mean_probs = probs.mean(0).reshape(-1, 3)
    std_probs = probs.std(0).reshape(-1, 3)
    return mean_probs, std_probs


fold = np.zeros(num_real, int)
splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)
for fold_idx, (_, test_idx) in enumerate(splitter.split(np.zeros(num_real), y, kid)):
    fold[test_idx] = fold_idx

fold_of = dict(zip(kid.tolist(), fold.tolist()))
ifold = np.array([fold_of.get(host_id, host_id % 5) for host_id in inject_data["kepid"].tolist()])

p = np.zeros((num_real, 3))
u = np.zeros((num_real, 3))
ip = np.zeros((num_injected, 3))
iu = np.zeros((num_injected, 3))

for k in range(5):
    train_idx = np.where(fold != k)[0]
    test_idx = np.where(fold == k)[0]
    inject_eval_idx = np.where(ifold == k)[0]

    net = fit(train_idx)
    p[test_idx], u[test_idx] = predict(net, Gr, Lr, test_idx)

    if len(inject_eval_idx):
        ip[inject_eval_idx], iu[inject_eval_idx] = predict(net, Gi, Li, inject_eval_idx)

    fold_pr_auc = ap(y[test_idx], p[test_idx, 2])
    print(f"fold {k}: all-data PR-AUC {fold_pr_auc:.3f}")

print("\nOUT-OF-FOLD, real TCEs:")
level_names = ["1/3 of data", "2/3 of data", "all data"]
for level_idx, name in enumerate(level_names):
    level_pr_auc = ap(y, p[:, level_idx])
    level_roc_auc = roc_auc_score(y, p[:, level_idx])
    print(f"  {name:12s} PR-AUC {level_pr_auc:.3f}  ROC-AUC {level_roc_auc:.3f}")

recall = (p[y == 1, 2] > 0.5).mean()
fpr = (p[y == 0, 2] > 0.5).mean()
precision_at_prev = recall * PREV / (recall * PREV + fpr * (1 - PREV))
print(f"  all data: recall {recall:.3f}  FPR {fpr:.3f}  precision at {PREV:.0%} planet rate {precision_at_prev:.3f}")

correct_mask = (p[:, 2] > 0.5) == y
wrong_mask = (p[:, 2] > 0.5) != y
mean_unc_correct = u[:, 2][correct_mask].mean()
mean_unc_wrong = u[:, 2][wrong_mask].mean()
print("  mean uncertainty: correct %.3f  wrong %.3f" % (mean_unc_correct, mean_unc_wrong))

recovered_by_level = [round(float((ip[:, level_idx] > 0.5).mean()), 3) for level_idx in range(3)]
print("injected signals recovered (score > 0.5) with 1/3, 2/3, all data:", recovered_by_level)

recovery_df = pd.DataFrame({
    "depth_ppm": inject_data["depth"] * 1e6,
    "period": inject_data["P"],
    "ok": ip[:, 2] > 0.5,
})

recovery_rows = []
bin_specs = (
    ("depth_ppm", "depth (ppm)"),
    ("period", "period (days)"),
)
for col, kind in bin_specs:
    bins = pd.qcut(recovery_df[col], 5, duplicates="drop")
    for interval, group in recovery_df.groupby(bins, observed=True):
        recovery_rows.append({
            "kind": kind,
            "bin": f"{interval.left:.0f}-{interval.right:.0f}",
            "n": len(group),
            "recovered": round(group.ok.mean(), 3),
        })

pd.DataFrame(recovery_rows).to_csv("recovery.csv", index=False)

np.savez(
    "oof2.npz",
    p=p,
    u=u,
    y=y,
    kepid=kid,
    plnt=views_data["plnt"],
    feat=views_data["feat"],
    fold=fold,
    ip=ip,
    iu=iu,
    ikepid=inject_data["kepid"],
    iP=inject_data["P"],
    idepth=inject_data["depth"],
    ifold=ifold,
)

final_model = fit(np.arange(num_real))
torch.save(final_model.state_dict(), "cnn2.pt")