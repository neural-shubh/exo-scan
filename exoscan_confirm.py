"""EXO-SCAN: is the sweep's one win real? 5 PPO training seeds + the hand-written re-observe heuristic, same setting."""
import exoscan_env as E
from sb3_contrib import MaskablePPO

E.C_RECHECK, E.S = 0.1, 1.0                                          # the one setting where PPO beat ranking
print("rank by p         :", E.evaluate(E.rank_p, n=500, folds=[4]))
print("recheck then rank :", E.evaluate(E.recheck_then_rank, n=500, folds=[4]))
for seed in range(5):
    model = MaskablePPO("MlpPolicy", E.ObsEnv(folds=[0, 1, 2, 3]), seed=seed, device="cpu").learn(150_000)
    ppo = lambda e: int(model.predict(e.obs(), action_masks=e.action_masks(), deterministic=True)[0])
    print(f"PPO seed {seed}        :", E.evaluate(ppo, n=500, folds=[4]))