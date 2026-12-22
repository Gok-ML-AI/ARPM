# Unit 5 — Classification

ARPM Probabilistic Machine Learning, Unit 5: probabilistic and point binary
classification, maximum-likelihood estimation, and out-of-sample testing
(error, ROC, AUC).

## Goal
Estimate the probability that a borrower is a bad credit risk, turn that
probability into an accept/reject decision, and test both out of sample.

## Layout
| Folder | Contents |
|---|---|
| `data/` | Cached datasets (German Credit, OpenML 31; Taiwan credit cards, OpenML 42477) and `new_applicant.json` |
| `notebooks/` | ARPM notebooks (bugs fixed and commented) and the practical `PP_credit_risk_logistic.ipynb` |
| `pen_and_paper/` | One markdown file per pen-and-paper lab, with small numeric checks |
| `classification_lab/` | Reusable code: scoring rules, ROC/AUC, cutoffs, logistic MLE, preprocessing |
| `pipelines/credit_scoring/` | Production-style flow: ingest → validate → preprocess → CV model selection → calibration → cost-based cutoff → decision + model card |
| `tests/` | Checks of `classification_lab` against sklearn, a leakage check, and an end-to-end decision test |
| `outputs/` | Figures, metrics tables, model cards |

## Conventions (ARPM notation)
- Output `X ∈ {0, 1}`: **1 = default / bad credit**, 0 = good.
- Features `Z`; probabilistic prediction `p_θ(x | z)`.
- Score `S = logit p_θ(1 | z)`; point classifier `1{S > s̄}` (cutoff `s̄`).
- Out-of-sample error uses the log score: `−ln p̂(xₙ | zₙ)`, averaged over the test set.
- The train/test split is made **before** any transformer is fitted.

## Notes on the ARPM `s_default_probabilities_LikePP` notebook
Fixed in `notebooks/01_default_probabilities_LikePP.ipynb`:
1. The error used `−ln p(1|z)` for every borrower; the correct form is `−ln p(xₙ|zₙ)` (`log_loss`).
2. The cross-validation error took the log of both `predict_proba` columns.
3. Encoders and transformers were fitted on the full data before the split (leakage).
4. The ROC y-axis label is true positive rate, not false negative rate.

## How to run
From the repo root, with the virtual environment active:

    pip install -r probabilistic_machine_learning/unit5_classification/requirements.txt
    cd probabilistic_machine_learning/unit5_classification
    pytest tests
    python -m pipelines.credit_scoring.run

## Progress
- [ ] Practical: Tasks 1–6 (`PP_credit_risk_logistic.ipynb`)
- [ ] `classification_lab` modules and tests
- [ ] Credit scoring pipeline
- [ ] ARPM notebooks 01–05
- [ ] Pen-and-paper labs