"""EXO-SCAN environment v2: follow-up prioritization where re-observation = more REAL data (next observing level -> new CNN score).
Pool = real TCEs (catalogue labels) + injected transits (exact truth). numpy + gymnasium only."""
import numpy as np, gymnasium as gym
from gymnasium import spaces

K, BUDGET, PREV, INJ_FRAC = 30, 6.0, 0.23, 0.5     # candidates/night, budget, real planet rate, share of planets that are injected
C_FOLLOW, C_RECHECK = 1.0, 0.3                     # full follow-up / one more level of data (an assumed cost; the information gain is real)
R_HIT, R_MISS = 1.0, -0.3
logit = lambda p: np.log(np.clip(p, .01, .99) / (1 - np.clip(p, .01, .99)))

class ObsEnv(gym.Env):
    """Candidates are listed best-belief-first. Actions 0..K-1: follow up the i-th candidate. K..2K-1: give it one more level of data."""
    def __init__(self, oof="oof2.npz", folds=None):
        d = np.load(oof); sel = lambda f: np.ones(len(f), bool) if folds is None else np.isin(f, folds)
        r, i = sel(d["fold"]), sel(d["ifold"])
        self.p, self.u = np.concatenate([d["p"][r], d["ip"][i]]), np.concatenate([d["u"][r], d["iu"][i]])
        self.y, self.kid = np.r_[d["y"][r], np.ones(i.sum(), int)], np.r_[d["kepid"][r], d["ikepid"][i]]
        self.inj = np.r_[np.zeros(r.sum(), bool), np.ones(i.sum(), bool)]
        self.neg, self.rpos, self.ipos = np.where(self.y == 0)[0], np.where((self.y == 1) & ~self.inj)[0], np.where(self.inj)[0]
        self.action_space, self.observation_space = spaces.Discrete(2 * K), spaces.Box(-5, 5, (4 * K + 1,), np.float32)

    def obs(self): return np.r_[np.clip(self.b / 5, -5, 5), self.un * 5, self.lv / 2, self.done, self.budget / BUDGET].astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed); self.rng = self.np_random
        n_pos = self.rng.binomial(K, PREV); n_inj = min(int(round(INJ_FRAC * n_pos)), n_pos) if len(self.ipos) else 0
        pick = lambda a, n: self.rng.choice(a, n, replace=len(a) < n)
        self.idx = self.rng.permutation(np.r_[pick(self.rpos, n_pos - n_inj), pick(self.ipos, n_inj), pick(self.neg, K - n_pos)]).astype(int)
        self.n_pos, self.n_inj = n_pos, n_inj
        self.lv, self.done, self.budget, self.t, self.hits, self.misses, self.hits_inj = np.zeros(K, int), np.zeros(K), BUDGET, 0, 0, 0, 0
        self.b, self.un = logit(self.p[self.idx, 0]), self.u[self.idx, 0]      # first look = first third of the data
        self._sort(); return self.obs(), {}

    def _sort(self):                                                           # undone first, highest belief first
        o = np.lexsort((-self.b, self.done))
        self.idx, self.lv, self.done, self.b, self.un = (x[o] for x in (self.idx, self.lv, self.done, self.b, self.un))

    def valid(self, a):
        i = a % K
        if self.done[i]: return False
        return self.budget >= C_FOLLOW - 1e-9 if a < K else bool(self.lv[i] < 2 and self.budget >= C_RECHECK - 1e-9)

    def action_masks(self): return np.array([self.valid(a) for a in range(2 * K)])

    def step(self, a):
        self.t += 1; i, r = a % K, 0.0
        if not self.valid(a): r = -0.1
        elif a < K:                                                            # full follow-up: truth revealed
            c = self.idx[i]; self.budget -= C_FOLLOW; self.done[i] = 1
            if self.y[c]: r = R_HIT; self.hits += 1; self.hits_inj += int(self.inj[c])
            else: r = R_MISS; self.misses += 1
        else:                                                                  # more data: the CNN re-scores the sharper view
            c = self.idx[i]; self.budget -= C_RECHECK; self.lv[i] += 1
            self.b[i], self.un[i] = logit(self.p[c, self.lv[i]]), self.u[c, self.lv[i]]
        self._sort(); end = self.budget < C_FOLLOW - 1e-9 or self.done.all()
        return self.obs(), r, bool(end), self.t >= 80, {"hits": self.hits, "misses": self.misses, "hits_inj": self.hits_inj, "n_inj": self.n_inj}

# ---- policies: each takes the env and returns an action ----
def rank_p(e): return int(np.where(e.done == 0, e.b, -9).argmax())
def random_policy(e):
    ok = [a for a in range(K) if e.valid(a)]; return int(e.rng.choice(ok)) if ok else 0
def recheck_top(R, depth=1):                          # hand-written rule: give the R best-ranked candidates `depth` more levels of data, then rank
    def pol(e):
        cand = np.where((e.done == 0) & (e.lv < depth))[0]
        return K + int(cand[0]) if e.lv.sum() < R * depth and len(cand) and e.valid(K + int(cand[0])) else rank_p(e)
    return pol

def run(policy, n=300, **kw):
    env, rows = ObsEnv(**kw), []
    for k in range(n):                                # same seeds -> every policy sees the same nights
        env.reset(seed=1000 + k); done = trunc = False; tot = 0
        while not (done or trunc): _, r, done, trunc, info = env.step(policy(env)); tot += r
        rows.append((tot, info["hits"], info["misses"], info["hits_inj"], info["n_inj"]))
    R = np.array(rows, float)
    return {"reward": R[:, 0].mean(), "se": R[:, 0].std() / n ** .5, "planets": R[:, 1].mean(), "efficiency": R[:, 1].mean() / BUDGET,
            "fp_rate": R[:, 2].sum() / max(R[:, 1].sum() + R[:, 2].sum(), 1), "inj_recovered": R[:, 3].sum() / max(R[:, 4].sum(), 1)}