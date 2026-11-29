# EXO-SCAN
### Exoplanet Candidate Analysis & Follow-up Observation Prioritization

**EXO-SCAN** is a machine-learning research project exploring how deep learning and reinforcement learning can be combined to support the analysis of exoplanet transit signals and the prioritization of follow-up observations.

The project focuses on two connected problems:

1. **Candidate classification:** Analyze stellar light curves and distinguish potentially planet-like transit signals from other signals.
2. **Follow-up prioritization:** Investigate how limited observation resources could be allocated among candidates to maximize the value of follow-up observations.

EXO-SCAN is designed as an experimental research pipeline—not simply a classifier that predicts whether a planet exists. It explores the broader process of candidate analysis, uncertainty estimation, evaluation, and observation prioritization.

> **Important:** EXO-SCAN identifies and ranks potential candidates. It does not confirm exoplanets. All results require scientific validation, and its follow-up observation environment is currently a simulated research environment rather than a calibrated astronomical instrument model.

---

## Research Paper

**Title:** EXO-SCAN: Multi-View Exoplanet Candidate Classification and Budget-Constrained Follow-up Prioritization

**Research Preprint:** [Read the paper](https://doi.org/10.5281/zenodo.24630381)

**DOI:** [10.5281/zenodo.24630381](https://doi.org/10.5281/zenodo.24630381)

This manuscript presents the research framework, methodology, and investigation behind EXO-SCAN, exploring multi-view exoplanet candidate classification, uncertainty-aware predictions, and budget-constrained follow-up observation prioritization.


## 1. Motivation

The detection of exoplanets often involves analyzing changes in the brightness of stars over time. When a planet passes in front of its host star, it may produce a small periodic decrease in observed brightness known as a transit.

Space missions such as Kepler and TESS have collected enormous quantities of photometric data, enabling the identification of thousands of exoplanet candidates and confirmed planets.

However, transit-like signals can also arise from instrumental effects, stellar variability, eclipsing binaries, noise, and other astrophysical phenomena.

This creates two important challenges:

- **Signal interpretation:** Determining which observed signals are promising planet candidates and which may be false positives or artifacts.
- **Resource allocation:** Follow-up observations are limited. Not every candidate can receive equal observational attention.

EXO-SCAN explores whether a combination of deep learning, uncertainty estimation, and sequential decision-making can assist with these challenges.

---

## 2. Project Objectives

The primary objectives of EXO-SCAN are:

- Develop a deep-learning model for analyzing transit-like light-curve signals.
- Explore multi-view representations of photometric data.
- Estimate model uncertainty rather than relying exclusively on prediction confidence.
- Evaluate model performance using appropriate classification and ranking metrics.
- Investigate simulated follow-up observation prioritization under a limited observation budget.
- Compare learned decision-making policies against simpler baselines.
- Establish a reproducible experimental framework for further astronomical research.

---

## 3. System Overview

EXO-SCAN is organized into a modular pipeline.

```mermaid
flowchart TD
    A[Photometric Light Curves] --> B[Preprocessing]
    B --> C[Light-Curve Folding]
    C --> D[Global & Local Views]
    D --> E[Dual-View CNN]
    E --> F[Candidate Probability]
    E --> G[MC Dropout Uncertainty]
    F --> H[Candidate Scoring]
    G --> H
    H --> I[Follow-up Prioritization]
    I --> J[RL Policy & Baselines]
    J --> K[Evaluation & Analysis]
```

The pipeline separates signal preprocessing, candidate classification, uncertainty analysis, and follow-up decision-making so that individual components can be evaluated independently.

---

## 4. Light-Curve Preprocessing

The preprocessing module prepares photometric observations for model input.

### Implemented operations

- Removal of invalid observations
- Handling of duplicate timestamps
- Time sorting
- Median-filter detrending
- Period-based phase folding
- Construction of global and local signal views
- Numerical normalization

### Phase folding

For an estimated orbital period \(P\) and transit epoch \(t_0\), observations are transformed into orbital phase:

\[
\phi = \left(\frac{t-t_0+P/2}{P}\right)\bmod 1-\frac12
\]

Phase folding allows observations from multiple orbital cycles to be aligned, making repeating transit patterns easier to analyze.

### Two-view representation

EXO-SCAN constructs two representations of the folded light curve:

**Global view**

Captures the overall periodic structure of the signal across the orbital phase. It can help provide context around the transit and the surrounding light-curve behavior.

**Local view**

Focuses on the transit region, providing a more concentrated representation of the transit morphology.

The motivation for using two views is to allow the model to learn both broader signal context and localized transit characteristics.

---

## 5. Deep-Learning Detection Model

### Dual-View CNN

EXO-SCAN uses a two-branch one-dimensional convolutional neural network.

Each branch independently processes one representation of the light curve.

```mermaid
flowchart TD
    A[Global Light-Curve View] --> B[Global CNN Branch]
    C[Local Transit View] --> D[Local CNN Branch]
    B --> E[Feature Representation]
    D --> F[Feature Representation]
    E --> G[Feature Fusion]
    F --> G
    G --> H[Classification Head]
    H --> I[Candidate Logit]
    I --> J[Probability via Sigmoid]
```

Each CNN branch uses convolutional layers to extract temporal patterns, followed by nonlinear activation functions, pooling, and feature projection.

The extracted feature representations are concatenated and passed through a classification head.

The model produces a logit which can be converted into a probability using the sigmoid function:

\[
p(y=1\mid x)=\frac{1}{1+e^{-z}}
\]

Here, \(y=1\) represents the positive class according to the dataset's defined labeling scheme.

The exact meaning of the positive class must be documented according to the dataset used—for example, vetted planet candidates versus non-candidates.

### Why a dual-view architecture?

A transit signal contains information at different scales.

- Broader phase information can provide context around the signal.
- Local transit morphology can contain useful information about the transit itself.
- Separate feature extraction allows each view to learn its own representation.
- Feature fusion allows the classifier to combine both representations.

The architecture is an experimental design choice. Its benefit must be demonstrated through comparison with single-view models and other baselines rather than assumed.

---

## 6. Uncertainty Estimation

A high classification probability does not necessarily mean that a model is reliable.

EXO-SCAN includes Monte Carlo Dropout as an experimental approach to estimating model uncertainty.

During inference, dropout is activated for multiple forward passes. Each pass produces a probability estimate.

Given predictions \(p_1,p_2,\ldots,p_T\), the mean probability is:

\[
\bar p=\frac{1}{T}\sum_{t=1}^{T}p_t
\]

The prediction variance is:

\[
\sigma_p^2=\frac{1}{T-1}\sum_{t=1}^{T}(p_t-\bar p)^2
\]

The mean probability represents the average prediction across stochastic passes, while the variance provides an uncertainty-related measure of prediction instability.

This can help investigate questions such as:

- Are incorrect predictions associated with greater uncertainty?
- Can uncertainty identify ambiguous candidates?
- Does uncertainty improve candidate prioritization?
- Can uncertainty help decide which candidates would benefit most from additional observations?

MC Dropout variance is not automatically a calibrated probability of error. Its usefulness must be evaluated empirically.

---

## 7. Candidate Evaluation

EXO-SCAN includes metrics designed to evaluate classification performance beyond accuracy.

### Classification metrics

| Metric | Purpose |
|---|---|
| Precision | How many predicted positives are actually positive? |
| Recall | How many actual positives are successfully identified? |
| F1-score | Harmonic balance of precision and recall |
| PR-AUC | Performance across precision-recall thresholds |
| ROC-AUC | Ability to distinguish positive and negative classes |
| Brier score | Measures probabilistic prediction error |

### Ranking metrics

The project also evaluates candidate ranking using metrics such as:

- Precision@K
- Recall@K

These metrics are useful when only a limited number of candidates can be investigated.

For example, Precision@10 measures the fraction of positive candidates among the ten highest-ranked candidates.

In candidate discovery problems with class imbalance, precision-recall metrics can be especially informative. The choice of metrics should reflect the dataset, target definition, and intended application.

---

## 8. Injection-Recovery Experiments

Injection-recovery experiments are a common way to investigate detection sensitivity.

The current EXO-SCAN implementation includes a basic synthetic box-transit injection utility. It can introduce an artificial transit into a light curve using a specified period, epoch, duration, and depth.

This provides a starting point for testing signal handling and recovery behavior.

### Current implementation limitations

The current injection utility is deliberately simple. It does not yet model a complete physical transit profile, limb darkening, realistic instrumental systematics, stellar variability, or a complete astronomical detection pipeline.

Therefore, results from this utility alone should not be interpreted as scientifically calibrated detection completeness.

A future research-grade implementation should investigate:

- Physically realistic transit injection models
- Stellar and instrumental noise characteristics
- Signal-to-noise ratio
- Transit duration and depth dependence
- Detection completeness across parameter ranges
- Recovery under different observation coverage levels
- Consistent evaluation against a defined detection criterion

---

## 9. Follow-up Observation Prioritization

After candidate classification, a second research problem is explored: deciding which candidates should receive simulated follow-up observations.

The motivation is that observation resources are limited. A useful prioritization system should consider more than just the classification probability.

Potential factors include:

- Candidate probability
- Prediction uncertainty
- Expected information gain
- Simulated observation outcome
- Remaining observation budget

### Reinforcement-learning formulation

The follow-up prioritization task is formulated as a sequential decision-making problem.

**State**

The current state includes candidate scores, uncertainty values, observation status, and remaining budget.

**Action**

An action selects an unobserved candidate for simulated follow-up.

**Reward**

The environment returns a reward based on the simulated observation outcome and the uncertainty associated with the selected candidate.

**Episode termination**

The episode ends when the observation budget is exhausted or no candidates remain available.

### PPO

EXO-SCAN includes a Proximal Policy Optimization (PPO) implementation with an actor-critic architecture.

The actor learns a policy for selecting candidates, while the critic estimates state value to help train the policy.

The learned policy is evaluated against simpler strategies.

### Baseline policies

- **Random policy:** Selects an available candidate randomly.
- **Probability-ranking policy:** Selects candidates according to classification probability.
- **Uncertainty-ranking policy:** Selects candidates according to estimated uncertainty.
- **PPO policy:** Selects candidates using a trained reinforcement-learning policy.

Comparing these policies is essential. A learned policy should only be considered useful if it demonstrates improvement over meaningful baselines under the same evaluation conditions.

### Important simulation limitation

The current RL environment is a toy simulation.

Its candidate truth labels and observation outcomes are generated synthetically. The observation success and false-alarm parameters are configurable, but are not calibrated to actual telescope capabilities, observing conditions, or astronomical follow-up procedures.

Consequently, the RL experiments currently evaluate behavior within the simulator—not real-world astronomical observation effectiveness.

---

## 10. Explainability

EXO-SCAN includes an Integrated Gradients implementation for the dual-view model.

Integrated Gradients attributes the model output to the input features by accumulating gradients along a path between a baseline input and the observed input.

This allows attribution values to be generated for both:

- Global light-curve representation
- Local transit representation

The goal is to investigate which regions of the input signal contribute to the model's output.

These explanations are model-attribution analyses, not proof that the model has learned scientifically correct transit physics. Their reliability and interpretation require further investigation.

---

## 11. Repository Structure

```text
EXO-SCAN/
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── data/
│   ├── README.md
│   ├── raw/
│   └── processed/
│
├── experiments/
│   └── README.md
│
├── models/
│   └── README.md
│
├── scripts/
│   ├── download_catalog.py
│   ├── train_detector.py
│   ├── evaluate_detector.py
│   ├── train_ppo.py
│   └── evaluate_policies.py
│
├── src/
│   └── exoscan/
│       ├── preprocessing/
│       │   └── lightcurve.py
│       ├── detection/
│       │   ├── model.py
│       │   └── dataset.py
│       ├── uncertainty/
│       │   └── mc_dropout.py
│       ├── evaluation/
│       │   ├── metrics.py
│       │   └── injection_recovery.py
│       ├── explainability/
│       │   └── integrated_gradients.py
│       └── rl/
│           ├── environment.py
│           ├── baselines.py
│           └── ppo.py
│
└── tests/
    ├── test_preprocessing.py
    ├── test_model_uncertainty.py
    ├── test_evaluation.py
    ├── test_rl.py
    └── test_explainability.py
```

---

## 12. Installation

Python 3.10–3.12 is recommended.

Clone the repository:

```bash
git clone https://github.com/neural-shubh/exo-scan.git
cd exo-scan
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Run the test suite:

```bash
pytest -q
```

---

## 13. Dataset Preparation

The training pipeline expects a prepared NumPy archive (`.npz`) containing:

| Array | Shape | Description |
|---|---|---|
| `global_view` | `(N, Lg)` | Global phase-folded representation |
| `local_view` | `(N, Ll)` | Transit-focused representation |
| `labels` | `(N,)` | Binary target labels |
| `groups` | `(N,)` | Host-star IDs for grouped splitting |

`N` represents the number of samples, while `Lg` and `Ll` represent the sequence lengths of the two views.

The dataset should be constructed from a clearly documented source with a defined label policy.

### Data leakage prevention

Candidates from the same host star may share correlated information.

Random sample-level splitting can therefore produce overly optimistic estimates of generalization.

EXO-SCAN uses host-star grouping when the `groups` array is available during training. The intended research evaluation should also use group-aware cross-validation and a held-out test set.

Dataset provenance, label definitions, filtering rules, and split methodology should be documented for reproducibility.

---

## 14. Training the Detector

Once a prepared dataset is available:

```bash
python scripts/train_detector.py \
    --npz data/processed/train_views.npz \
    --output models/dual_view.pt \
    --epochs 30
```

Windows PowerShell users can run this as a single line:

```powershell
python scripts/train_detector.py --npz data/processed/train_views.npz --output models/dual_view.pt --epochs 30
```

The training script performs a host-star-grouped train-validation split, trains the model, evaluates validation PR-AUC, and saves the checkpoint with the best validation score.

The validation set should not be treated as the final test set.

---

## 15. Evaluating the Detector

Run:

```bash
python scripts/evaluate_detector.py \
    --npz data/processed/test_views.npz \
    --checkpoint models/dual_view.pt
```

Or on Windows:

```powershell
python scripts/evaluate_detector.py --npz data/processed/test_views.npz --checkpoint models/dual_view.pt
```

The evaluation script reports classification metrics for the provided dataset.

For research conclusions, the final evaluation should include multiple random seeds, grouped cross-validation, uncertainty intervals, and comparison with baseline models.

---

## 16. Training and Evaluating the RL Policy

Train PPO in the current simulation:

```bash
python scripts/train_ppo.py --episodes 500 --seed 42
```

Evaluate the learned policy against the baseline strategies:

```bash
python scripts/evaluate_policies.py --episodes 200 --seed 42
```

The RL results should be interpreted within the assumptions of the simulation.

A PPO policy that does not outperform a probability-ranking or uncertainty-ranking baseline is not necessarily a failed experiment. Such a result may indicate that the task is adequately solved by a simpler policy, or that the current reward and simulation do not provide a useful learning advantage.

---

## 17. Testing

The repository includes unit tests covering core functionality:

- Light-curve cleaning and preprocessing
- Global and local view generation
- CNN forward pass
- MC Dropout outputs
- Classification and ranking metrics
- Synthetic transit injection
- RL environment budget and action handling
- Integrated Gradients output dimensions

Run all tests:

```bash
pytest -q
```

Passing unit tests establishes that tested functions behave as expected for their test cases. It does not establish scientific validity, model quality, or generalization performance.

---

## 18. Research Roadmap

EXO-SCAN is intended to evolve through experimental validation.

### Phase 1 — Core implementation
- [x] Modular project structure
- [x] Preprocessing implementation
- [x] Dual-view CNN
- [x] Dataset loader
- [x] MC Dropout uncertainty estimation
- [x] Classification metrics
- [x] Basic synthetic transit injection
- [x] RL environment and baselines
- [x] PPO implementation
- [x] Integrated Gradients
- [x] Unit tests

### Phase 2 — Data and model validation
- [ ] Establish a reproducible real Kepler dataset
- [ ] Define positive and negative label policy
- [ ] Verify preprocessing against raw light curves
- [ ] Perform star-grouped cross-validation
- [ ] Train on real dataset
- [ ] Evaluate on held-out test data
- [ ] Compare dual-view CNN against single-view and conventional ML baselines
- [ ] Analyze calibration and uncertainty behavior

### Phase 3 — Scientific evaluation
- [ ] Develop realistic injection-recovery experiments
- [ ] Quantify completeness across signal parameters
- [ ] Evaluate observation coverage effects
- [ ] Test ranking metrics and candidate selection strategies
- [ ] Compare PPO against random, probability and uncertainty baselines
- [ ] Run multiple seeds and statistical comparisons
- [ ] Investigate Kepler-to-TESS generalization

### Phase 4 — Research analysis
- [ ] Integrated Gradients analysis
- [ ] Error analysis and failure cases
- [ ] Ablation studies
- [ ] Reproducible experiment configurations
- [ ] Document limitations and negative findings
- [ ] Prepare research report/manuscript based on validated results

---

## 19. Limitations

EXO-SCAN is an evolving research prototype.

Current limitations include:

- The detector has not yet been validated through the complete real-data research pipeline.
- The synthetic transit injection model is simplified.
- The follow-up observation environment is not calibrated to real astronomy.
- RL policy performance in simulation does not establish real-world usefulness.
- MC Dropout variance is not guaranteed to be calibrated uncertainty.
- Integrated Gradients does not establish causal or scientific validity of model features.
- Dataset selection, label quality, and class imbalance can strongly influence results.
- Generalization across missions, instruments, and stellar populations requires separate validation.

These limitations are part of the current project status and should be addressed before making scientific claims.

---

## 20. Research Philosophy

EXO-SCAN prioritizes reproducibility, rigorous evaluation, and honest interpretation.

The objective is not to maximize a metric at any cost, nor to claim that reinforcement learning or deep learning automatically improves exoplanet discovery.

Instead, the project aims to investigate:

- Whether multi-view learning offers measurable benefits for transit-signal analysis.
- Whether uncertainty estimates provide useful information beyond classifier scores.
- Whether observation prioritization can improve candidate selection under constrained resources.
- Whether learned policies offer advantages over simple, interpretable baselines.
- Which limitations and failure modes prevent reliable deployment.

A negative or inconclusive result is still valuable if the experiment is carefully designed and the result is reproducible.

---

## 21. Disclaimer

EXO-SCAN is an educational and research software project.

It is not an official NASA, ESA, or other space-agency system. It does not confirm exoplanets, provide validated astronomical discoveries, or make operational telescope scheduling decisions.

Scientific conclusions should only be drawn from validated datasets, documented methodology, appropriate controls, and independently reproducible experiments.

---

## License

This project is licensed under the MIT License.
