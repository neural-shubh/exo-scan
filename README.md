# EXO-SCAN

Research-oriented decision-support pipeline for exoplanet candidate triage and follow-up observation prioritization using NASA Kepler data.

> Experimental research project. Outputs are potential candidates, not confirmed discoveries or telescope-ready recommendations.

## Objectives
- Reproducible light-curve preprocessing
- Candidate classification with target-star-grouped evaluation
- Predictive uncertainty analysis
- Controlled injection-recovery experiments
- Follow-up prioritization under a fixed budget
- Comparison with transparent baselines
- Cross-mission generalization (Kepler to TESS), where protocol/data permit
- Prediction explanations

## Layout
See the repository tree. Raw data and model weights are not committed by default.

## Setup
```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Reproducibility checklist
Record dataset/catalogue versions, target IDs, preprocessing, configuration, split, random seeds, software versions, metrics, and artifacts for every experiment. Keep test sets untouched during tuning. Report inconclusive and negative findings. Distinguish simulated follow-up from real observations.

## Status
This is a clean repository scaffold. Existing project code/results still need to be migrated, audited, and validated before the workflow is fully reproducible.
