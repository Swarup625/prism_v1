# Credits & Contributors

**PRISM** (*Prediction Reliability and Intelligent Self-Correction Mechanism*) is a collaborative research project developed by an 11-member team. The system follows a five-step pipeline (**Detect → Diagnose → Correct → Verify → Accept, Correct, or Abstain**) and is evaluated on IPL second-innings match outcome prediction.

## Team & Contributions

| Role | Contributor | Key Contributions |
| :--- | :--- | :--- |
| **Member 1** | Omm Swarup | **Team Lead & System Integration:** Designed the overall architecture and module interfaces, maintained the repository, enforced anti-leakage rules, integrated all modules into the end-to-end PRISM pipeline, and coordinated experiments and paper writing. (`src/interfaces.py`, `src/prism.py`, `scripts/run_prism.py`) |
| **Member 2** | Truptiranjan Rout | **Data Collection & Cleaning:** Parsed raw Cricsheet IPL JSON files, extracted match and delivery-level records, handled edge cases (wides, no-balls, abandoned matches, super overs), and validated data quality against scorecards. (`src/data/parse_cricsheet.py`) |
| **Member 3** | Satyabrata Padhi | **ML Dataset & State Engineering:** Built over-by-over second-innings prediction states, engineered historical/in-match features without future leakage, and created season- and match-level train/validation/test splits. (`src/data/build_states.py`) |
| **Member 4** | Rudranarayan Behera | **Baseline ML Models:** Trained and compared baseline classifiers (Logistic Regression, Random Forest, XGBoost/gradient boosting) on the validation set, froze the final baseline, and generated prediction probabilities for downstream modules. (`src/baseline/train_baselines.py`) |
| **Member 5** | Siddhant Satapathy | **Prediction Confidence & Reliability Signals:** Computed confidence, probability margins, predictive entropy, calibration checks, and cross-model/historical signals to identify indicators of unreliable predictions. (`src/signals/reliability_signals.py`) |
| **Member 6** | Himanshu Biswal | **Error Detection:** Trained leakage-safe (out-of-fold) error-detection models using reliability signals to estimate risk scores and flag potentially incorrect baseline predictions. (`src/detection/error_detector.py`) |
| **Member 7** | Gauravi Kalihari | **Similarity-Based Correction:** Built a nearest-neighbor retrieval system over historical training matches to find similar game situations and propose evidence-backed alternative predictions. (`src/correction/similarity_corrector.py`) |
| **Member 8** | Kalyankar Tanvi Dutta | **Dynamic Alternative Model Selection:** Analyzed model disagreement across baseline models and developed a selection policy to propose alternative predictions when the primary model is likely wrong. (`src/correction/dynamic_selector.py`) |
| **Member 9** | Saumya Vishwas Pawar | **Verification & Decision Policy:** Implemented the final verification layer that weighs risk scores and supporting evidence to decide whether to **ACCEPT**, **CORRECT**, or **ABSTAIN** on each prediction. (`src/verification/verifier.py`) |
| **Member 10** | Tammana Bhanja | **Robustness & Failure Analysis:** Evaluated PRISM under feature noise, missing inputs, later IPL seasons, and unusual match scenarios to document where the system helps or degrades. (`src/evaluation/robustness_tests.py`) |
| **Member 11** | Tanishi Joshi | **Final Evaluation & Ablation Studies:** Defined evaluation metrics (error detection/recovery, harmful correction rate, coverage, selective risk, runtime overhead), ran ablation experiments, and generated comparison plots and statistical analyses. (`src/evaluation/evaluation_metrics.py`, `scripts/run_ablations.py`) |

## Data Source
- Match data sourced from [Cricsheet IPL JSON Data](https://cricsheet.org/downloads/ipl_male_json.zip).
