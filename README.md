# EXO-SCAN
Research prototype for exoplanet candidate classification and simulated follow-up prioritization.

**Scope:** candidate scores only, not planet confirmation or real observing recommendations. The RL environment is a controlled toy simulator, not calibrated instrument physics. Run experiments and validate assumptions before making research claims.

## Install
Python 3.10-3.12 recommended:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Data contract
Prepared training NPZ must contain `global_view` `(N,Lg)`, `local_view` `(N,Ll)`, `labels` `(N,)` (binary, target definition must be documented), and `groups` `(N,)` host IDs. Use star-grouped splits to prevent host leakage. Confirmed-planet catalog is NOT automatically a TCE training dataset nor a source of valid negative labels.

## Download catalog metadata
`python scripts/download_catalog.py --output data/raw/catalog.csv` retrieves a confirmed-planet catalog snapshot from NASA Exoplanet Archive for metadata exploration only.

## Train/evaluate detector
`python scripts/train_detector.py --npz data/processed/views.npz --output models/dual_view.pt --epochs 30`
`python scripts/evaluate_detector.py --npz data/processed/test_views.npz --checkpoint models/dual_view.pt`
Training CLI uses grouped holdout when group IDs are supplied; metrics are not evidence of generalization without suitable dataset and independent test protocol.

## RL experiment
`python scripts/train_ppo.py --episodes 400 --output models/ppo.pt`
`python scripts/evaluate_rl.py --checkpoint models/ppo.pt --episodes 100`
Compare PPO against random, probability ranking, and uncertainty ranking. The simulator has hidden truth and stochastic outcomes; its parameters are illustrative. Report multiple seeds, paired comparisons and simulation assumptions. A baseline beating PPO is a valid result.

## Modules
- preprocessing: cleaning, median detrending, phase-folding and dual views
- detection: dual-branch 1D CNN and NPZ dataset
- uncertainty: Monte Carlo dropout
- evaluation: metrics and box transit injection helper
- explainability: Integrated Gradients
- rl: observation simulation, baselines, PPO

Research checklist: label provenance; grouped splits; baselines; PR-AUC/ROC-AUC/calibration; multiple seeds; realistic injection-recovery; simulator calibration; cross-mission testing; explainability; documented negative results.
