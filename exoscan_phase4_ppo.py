"""EXO-SCAN phase 4: train PPO on the prioritization environment, compare with baselines on held-out candidates.
Needs: pip install stable-baselines3 sb3-contrib gymnasium   (runs fine on CPU - small policy)"""
from sb3_contrib import MaskablePPO        # PPO that can never pick an illegal action
from exoscan_env import ObsEnv, evaluate, rank_p, random_policy, recheck_then_rank

TRAIN, TEST = [0, 1, 2, 3], [4]        # PPO trains on candidates from folds 0-3, is judged on fold 4 (unseen stars)
model = MaskablePPO("MlpPolicy", ObsEnv(folds=TRAIN), seed=0, device="cpu", verbose=0).learn(300_000)
model.save("ppo_prioritizer")

ppo = lambda e: int(model.predict(e.obs(), action_masks=e.action_masks(), deterministic=True)[0])
for name, pol in [("random", random_policy), ("rank by p", rank_p), ("recheck then rank", recheck_then_rank), ("PPO", ppo)]:
    print(f"{name:18s}", evaluate(pol, folds=TEST))