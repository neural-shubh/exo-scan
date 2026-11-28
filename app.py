"""EXO-SCAN Streamlit app. Run: streamlit run app.py
Needs in the same folder: app_data.npz, oof2.npz, exoscan_env2.py (optional: recovery.csv, results.csv, tess_results.json)."""
import os, json, numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
import exoscan_env2 as E

st.set_page_config("EXO-SCAN", layout="wide")
if not (os.path.exists("app_data.npz") and os.path.exists("oof2.npz")):
    st.error("Missing app_data.npz / oof2.npz - run the pipeline first (see README)."); st.stop()
A, O = np.load("app_data.npz"), np.load("oof2.npz")
KID, P, U, Y = A["kepid"], A["p"], A["u"], A["y"]
label = lambda y: "planet candidate" if y else "false positive"
load = lambda f, fn: fn(f) if os.path.exists(f) else None

st.title("EXO-SCAN: exoplanet candidate triage and follow-up prioritization")
st.caption("Decision-support system for Kepler transit candidates. A CNN scores folded light curves (with uncertainty), and a prioritizer spends a "
           "limited follow-up budget. It does not confirm planets. Scores are out-of-fold: each comes from a model that never saw that star.")
tab1, tab2, tab3, tab4 = st.tabs(["Candidates", "Injection-recovery", "Observing night", "Results"])

with tab1:
    order = np.argsort(-P[:, 2])
    st.dataframe(pd.DataFrame({"KIC": KID[order], "score (all data)": P[order, 2].round(3), "score (1/3 of data)": P[order, 0].round(3),
                               "uncertainty": U[order, 2].round(3), "catalogue label": [label(y) for y in Y[order]]}), height=250)
    k = order[st.slider("Candidate rank (1 = highest score)", 1, len(P), 1) - 1]
    st.write(f"**KIC {KID[k]}** | score with 1/3, 2/3, all data: {P[k, 0]:.2f}, {P[k, 1]:.2f}, {P[k, 2]:.2f} | uncertainty {U[k, 2]:.2f} | catalogue: {label(Y[k])}")
    st.caption("Colour = Integrated Gradients: red bins pushed the score towards 'planet', blue towards 'not a planet'.")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3))
    for a, v, att, title in ((ax[0], A["g2"][k], A["ig_g"][k], "Global view (full orbit)"), (ax[1], A["l2"][k], A["ig_l"][k], "Local view (around the transit)")):
        att = att.astype(float); m = np.abs(att).max() + 1e-9
        a.scatter(np.arange(len(v)), v.astype(float), c=att, cmap="coolwarm", vmin=-m, vmax=m, s=4); a.set_title(title)
    st.pyplot(fig)

with tab2:
    rec = load("recovery.csv", pd.read_csv)
    st.write("Synthetic transits were injected into real Kepler light curves (stars with no transit-like signal), then scored by the CNN, "
             "which never trained on them. Recovery = score above 0.5 with all data.")
    st.write("Share recovered with 1/3, 2/3 and all of the data:", [round(float((O["ip"][:, l] > .5).mean()), 3) for l in range(3)])
    if rec is not None:
        for kind in rec.kind.unique(): st.subheader(f"Recovery by {kind}"); st.bar_chart(rec[rec.kind == kind].set_index("bin").recovered)
    else: st.info("recovery.csv not found.")

def play(policy, seed):
    env = E.ObsEnv(); env.reset(seed=seed); log, done, trunc = [], False, False
    while not (done or trunc):
        a = policy(env); i = a % E.K; c, b0, truth = env.idx[i], env.b[i], env.y[env.idx[i]]
        _, r, done, trunc, info = env.step(a)
        log.append({"step": len(log) + 1, "action": "follow-up" if a < E.K else "more data", "KIC": int(env.kid[c]), "injected signal": bool(env.inj[c]),
                    "score before": round(float(1 / (1 + np.exp(-b0))), 2), "outcome": (("planet" if truth else "false alarm") if a < E.K else ""), "reward": round(r, 2)})
    return pd.DataFrame(log), info

with tab3:
    c1, c2, c3, c4 = st.columns(4)
    E.BUDGET = c1.slider("Follow-up budget", 3.0, 12.0, 6.0, 0.5)
    E.C_RECHECK = c2.select_slider("Cost of one more level of data", [0.1, 0.3, 0.6], 0.3)
    R, depth = c3.slider("Rule: give the top R candidates more data", 0, 20, 8), c4.select_slider("...this many extra levels", [1, 2], 1)
    pols = {"Random": E.random_policy, "Rank by CNN score": E.rank_p, f"Top {R} get more data, then rank": E.recheck_top(R, depth)}
    res = {n: E.run(p, 100) for n, p in pols.items()}
    st.subheader("Policy comparison (100 simulated nights, same nights for every policy)")
    st.dataframe(pd.DataFrame(res).T[["reward", "planets", "fp_rate", "inj_recovered", "efficiency"]].round(3))
    st.subheader("Replay one night")
    name = st.selectbox("Policy", list(pols)); log, info = play(pols[name], int(st.number_input("Night number", 0, 999, 0)))
    st.dataframe(log); st.write(f"Planets found: **{info['hits']}** | false alarms: **{info['misses']}**")

with tab4:
    st.subheader("Held-out evaluation (leave-one-fold-out over stars; rule chosen on training folds)")
    r = load("results.csv", pd.read_csv); st.dataframe(r) if r is not None else st.info("results.csv not found - run exoscan_eval.py.")
    st.subheader("Kepler to TESS (no retraining)")
    t = load("tess_results.json", lambda f: json.load(open(f))); st.json(t) if t is not None else st.info("tess_results.json not found - run exoscan_tess.py.")
    st.subheader("Limits")
    st.write("Labels are catalogue dispositions (Autovetter), so 'planet' means planet candidate, not a confirmed planet. Follow-up outcomes use catalogue "
             "labels or injected truth, and the cost of extra data is an assumption. Nothing here controls a telescope or confirms a discovery.")