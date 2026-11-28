"""EXO-SCAN: when does a learned scheduler beat plain ranking? Sweep re-observation cost and informativeness.
Smaller S = cleaner re-observation. Report every cell, not just the good ones."""
import exoscan_env as E
from sb3_contrib import MaskablePPO

for cost in (0.1, 0.3):
    for S in (2.0, 1.5, 1.0):
        E.C_RECHECK, E.S = cost, S                                   # module-level constants, read at call time
        model = MaskablePPO("MlpPolicy", E.ObsEnv(folds=[0, 1, 2, 3]), seed=0, device="cpu").learn(150_000)
        ppo = lambda e: int(model.predict(e.obs(), action_masks=e.action_masks(), deterministic=True)[0])
        print(f"re-observe cost {cost}, S {S}")
        print("   rank by p :", E.evaluate(E.rank_p, n=500, folds=[4]))
        print("   PPO       :", E.evaluate(ppo, n=500, folds=[4]))