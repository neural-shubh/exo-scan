import os
import numpy as np
import pandas as pd
import exoscan_env as E

STEPS, SEEDS, N_TRAIN, N_TEST = int(os.environ.get("STEPS", 150_000)), int(os.environ.get("SEEDS", 2)), 150, 500
rows = []

for f in range(5):
    tr = [x for x in range(5) if x != f]
    rule = max(((R, d) for R in (0, 4, 8, 12) for d in (1, 2)), key=lambda c: E.run(E.recheck_top(*c), N_TRAIN, folds=tr)["reward"])

    print(f"fold {f}: rule chosen on the other folds = re-observe top {rule[0]}, {rule[1]} level(s)", flush=True)
    pols = {"random": E.random_policy, "rank by score": E.rank_p, "tuned rule": E.recheck_top(*rule)}

    if not os.environ.get("NO_PPO"):
        from sb3_contrib import MaskablePPO

        for s in range(SEEDS):
            m = MaskablePPO("MlpPolicy", E.ObsEnv(folds=tr), seed=s, device="cpu").learn(STEPS)
            pols[f"PPO seed {s}"] = lambda e, m=m: int(m.predict(e.obs(), action_masks=e.action_masks(), deterministic=True)[0])

    for name, pol in pols.items(): rows.append({"fold": f, "policy": name, **E.run(pol, N_TEST, folds=[f])})

df = pd.DataFrame(rows)
df["policy"] = df.policy.str.replace(r"PPO seed \d+", "PPO", regex=True)
byf = df.groupby(["fold", "policy"]).mean(numeric_only=True).reset_index(); byf.to_csv("results_by_fold.csv", index=False)
g = byf.groupby("policy")
out = pd.DataFrame({"reward/night": g.reward.mean(), "+-95% CI": 2.776 * g.reward.std() / 5 ** .5, "planets/night": g.planets.mean(),
                    "false-alarm rate": g.fp_rate.mean(), "injected recovered": g.inj_recovered.mean(), "planets per budget": g.efficiency.mean()}).round(3)
out.to_csv("results.csv"); print("\n" + out.to_string())