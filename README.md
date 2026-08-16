# Design and Implementation of an Explainable AI Model for Insider Threat Prediction

An end-to-end pipeline that detects insider threats from user behavioral logs
using a deep learning (LSTM + Attention) classifier, with SHAP-based
explainability so every alert comes with a human-readable justification.

---

## 1. Problem & Approach

Insider threats (data exfiltration, sabotage, IP theft by employees) are rare,
high-impact, and hard to detect because malicious activity is deliberately
disguised inside normal-looking behavior. Two design decisions follow from
that:

1. **Temporal modeling.** A single day's activity rarely looks obviously
   malicious. What matters is *drift* — a user's behavior diverging from
   their own baseline over days/weeks. So the model consumes a **14-day
   sliding window** of behavioral features per user, not a single snapshot.
2. **Explainability is not optional.** A black-box "malicious: 0.87" score is
   not actionable for a security analyst and is legally/organizationally
   risky to act on. Every prediction is paired with a **SHAP explanation**
   showing which behaviors, on which days, drove the score.

## 2. Architecture

```
Raw event logs (logon, device, http, email, file)
        │
        ▼
Feature Engineering  ──►  38 features/user/day
  (src/feature_engineering.py)   (counts, after-hours flags, rolling
                                   behavioral-drift z-scores, OCEAN
                                   psychometric scores, role/privilege)
        │
        ▼
Sliding-window sequences (14 days × 38 features)
  (src/dataset.py)
        │
        ▼
LSTM + Additive Attention          ──►  P(malicious) for each user-day
  (src/model.py)
        │
        ▼
SHAP GradientExplainer
  (src/explain.py)
        │
        ├─► Global feature importance   (which behaviors matter overall)
        ├─► Temporal attribution        (which days in the window matter)
        └─► Local/case explanations     (why THIS specific alert fired)
```

**Model**: a bidirectional LSTM encodes the 14-day window; an additive
(Bahdanau-style) attention layer produces a context vector, feeding a small
MLP classification head. Attention weights double as an independent,
model-internal cross-check against the SHAP temporal-attribution plot.

**Why LSTM+Attention rather than a bigger transformer**: insider-threat data
is inherently low-signal / low-positive-rate (real CERT data is <1%
malicious). A large model overfits fast on this kind of data, and
SHAP's gradient-based explainer scales with model size — keeping the model
compact keeps explanation generation tractable and the explanations less noisy.

## 3. Dataset

The real **CERT Insider Threat Dataset** (Carnegie Mellon SEI) is the
standard benchmark for this problem, but it's a multi-GB download from an
external repository this environment can't reach. So `data/generate_synthetic_cert.py`
**generates a synthetic dataset with the identical schema**, including:

- `logon.csv`, `device.csv`, `http.csv`, `email.csv`, `file.csv` — raw event
  logs matching CERT's column layout
- `psychometric.csv` — synthetic Big-Five (OCEAN) personality scores, as in
  the real CERT release
- `employees.csv` — role/department/privilege metadata
- Three **injected threat scenarios** modeled on CERT's own published
  scenario catalogue (Glasser & Lindauer, 2013):
  1. **Data exfiltration** — after-hours logons + USB device connects +
     cloud-storage uploads before an employee leaves
  2. **Sabotage** — disgruntled-employee after-hours logons + suspicious
     executable/script file writes
  3. **IP theft** — emails with large attachments sent to external addresses

### Using the real CERT dataset instead

1. Download from CMU's repository:
   `https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247`
2. Place `logon.csv`, `device.csv`, `http.csv`, `email.csv`, `file.csv`,
   `psychometric.csv`, and employee/LDAP files into `data/raw_logs/`, matching
   the column names used in `generate_synthetic_cert.py`.
3. Build `data/raw_logs/ground_truth.csv` from CERT's answer key
   (`answers/insiders.csv`), mapping each labeled malicious user to their
   scenario date range, in the same `(user_id, date, is_malicious, scenario)`
   format the synthetic generator produces.
4. Run the pipeline with `python main.py --skip-datagen`.

Everything downstream — feature engineering, the model, training, and
SHAP — requires **no code changes**.

## 4. Setup

```bash
pip install -r requirements.txt
```

This environment (where this code was written) has no internet access and
could not install/execute `torch` or `shap` — so those two files were
written to correct, standard PyTorch/SHAP APIs but not execution-tested
here. Everything else (data generation, feature engineering, evaluation
metrics/plots) **was executed and verified** in this environment.
Run the smoke test in Section 6 first to confirm your local environment
before a full run.

## 5. Running the Pipeline

```bash
# Full pipeline: generate data → features → train → evaluate → explain
python main.py

# Re-use already-generated data/features (faster iteration on the model)
python main.py --skip-datagen --skip-features

# Quick run with fewer training epochs
python main.py --epochs 10

# Skip SHAP (useful if you just want to check model performance first)
python main.py --skip-explain
```

Outputs land in:
- `outputs/models/insider_threat_lstm.pt` — trained model checkpoint
- `outputs/figures/evaluation_metrics.png` — ROC curve, PR curve, confusion matrix
- `outputs/figures/shap_global_feature_importance.png`
- `outputs/figures/shap_temporal_attribution.png`
- `outputs/figures/shap_local_<user>_<date>.png` — case-level explanations
- `outputs/reports/evaluation_metrics.json`
- `outputs/reports/shap_summary.json`

## 6. Quick Smoke Test (recommended first run)

Insider-threat data is inherently imbalanced and the full simulation
(400 users × 120 days) takes a few minutes on CPU. To sanity-check your
environment end-to-end in under a minute, shrink the simulation in
`src/config.py` first:

```python
N_USERS = 60
N_DAYS = 40
EPOCHS = 5
```

Then run `python main.py`. Once you confirm it runs cleanly, revert to the
full-size config for real results.

## 7. Evaluation Methodology

Because malicious events are rare (~0.5–1% of user-days, matching real CERT
prevalence), **accuracy is not reported as a headline metric** — a model
predicting "benign" for everyone would score ~99% accuracy while catching
zero threats. Instead:

- **Precision / Recall / F1** at a threshold selected by sweeping and
  maximizing F1 on the validation set
- **PR-AUC (Average Precision)** — the primary metric under class imbalance
- **ROC-AUC** — reported alongside for comparability with prior literature
- User-level train/val/test splitting (not row-level) to prevent the model
  from memorizing a specific user's identity rather than learning
  generalizable behavioral patterns

## 8. Explainability Methodology (the "X" in XAI)

- **SHAP GradientExplainer**, chosen because it's designed for differentiable
  models and is far more tractable here than KernelExplainer given the
  14×38 = 532-dimensional input.
- **Global**: mean |SHAP value| per feature, aggregated across explained
  samples and the time axis — "what behaviors matter overall."
- **Temporal**: mean |SHAP value| per day-offset in the 14-day window —
  "does the model react to today, or to a build-up over two weeks."
- **Local**: for the highest-confidence true detections, a waterfall-style
  plot of the top (day, feature) pairs that pushed that specific
  prediction toward "malicious" — this is what an analyst would actually
  read before opening an investigation.
- **Attention cross-check**: the model's own learned attention weights
  (`model.py`) provide an independent second signal for which days the
  model weighted most, which should broadly agree with SHAP's temporal
  attribution — agreement between the two increases confidence the
  explanation reflects genuine model behavior rather than an artifact of
  the explainer.

## 9. Project Structure

```
insider_threat_xai/
├── data/
│   └── generate_synthetic_cert.py   # CERT-schema synthetic data generator
├── src/
│   ├── config.py                     # all hyperparameters / paths
│   ├── feature_engineering.py        # raw logs → 38 behavioral features
│   ├── dataset.py                    # sliding-window sequences, PyTorch Dataset
│   ├── model.py                      # LSTM+Attention (+ MLP baseline)
│   ├── train.py                      # weighted-loss training loop
│   ├── evaluate.py                   # imbalanced-classification metrics/plots
│   └── explain.py                    # SHAP global/temporal/local explanations
├── main.py                           # orchestrates the full pipeline
├── requirements.txt
└── README.md
```

## 10. Key References

- Glasser, J. & Lindauer, B. (2013). *Bridging the Gap: A Pragmatic Approach
  to Generating Insider Threat Data.* IEEE Security & Privacy Workshops.
  (source of the CERT dataset's scenario design, replicated synthetically here)
- Le, D. C. & Zincir-Heywood, N. (2020). *Anomaly detection for insider
  threats using unsupervised ensembles.* IEEE TNSM.
- Lundberg, S. & Lee, S-I. (2017). *A Unified Approach to Interpreting Model
  Predictions.* NeurIPS. (SHAP)
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by
  Jointly Learning to Align and Translate.* (additive attention mechanism used here)
