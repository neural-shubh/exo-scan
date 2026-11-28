"""EXO-SCAN: best simple rule vs PPO. Re-observe the top R candidates once each, then rank (cost 0.1, S 1.0 setting)."""
import exoscan_env as E

E.C_RECHECK, E.S = 0.1, 1.0
for R in (0, 3, 6, 9, 12, 15, 20):                                   # R = 0 is plain ranking
    print(f"recheck top {R:2d}:", E.evaluate(E.recheck_top(R), n=500, folds=[4]))
    