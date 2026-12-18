# \# Silent Failure Detector

# \### An ML-Based Reliability Monitoring System for Image Classification

# 

# A machine-learning reliability monitoring framework that estimates whether an image classifier's prediction is likely to be incorrect.

# 

# Unlike conventional image classifiers that provide only a predicted class and confidence score, Silent Failure Detector combines multiple uncertainty and distribution-monitoring signals with a learned XGBoost watchdog to identify potentially unreliable predictions.

# 

# \*\*Project status:\*\* Experimental prototype — seven research and development phases completed.

# 

# \---

# 

# \## 1. Project Overview

# 

# Deep learning classifiers can produce incorrect predictions with high confidence. These silent failures are particularly problematic when models are deployed in environments where prediction reliability matters.

# 

# Silent Failure Detector addresses this problem by introducing an independent monitoring layer alongside a CNN classifier.

# 

# The system combines:

# \- CNN-based image classification.

# \- Predictive uncertainty estimation.

# \- Monte Carlo dropout.

# \- Stochastic prediction disagreement.

# \- Embedding-based distance monitoring.

# \- Mahalanobis distance.

# \- XGBoost-based failure prediction.

# \- Out-of-distribution detection.

# \- Time-series monitoring and alert management.

# \- SHAP-based explainability.

# \- Interactive Streamlit dashboard.

# 

# The objective is to estimate prediction reliability rather than blindly trusting the classifier's confidence.

# 

# > \*\*Important:\*\* Monitoring is label-free at inference time. However, the watchdog requires labeled examples during development to learn whether the underlying classifier makes correct predictions. Its risk score is an estimate, not a guarantee.

# 

# \---

# 

# \## 2. System Architecture

# 

# The system consists of three main components.

# 

# \### A. Base Classifier

# A PyTorch CNN trained on CIFAR-10 predicts one of ten image categories.

# 

# \### B. Reliability Monitoring Layer

# The monitoring layer extracts six signals:

# 

# 1\. Predictive entropy

# 2\. Low confidence

# 3\. MC-dropout variance

# 4\. Stochastic prediction disagreement

# 5\. Embedding distance

# 6\. Mahalanobis distance

# 

# \### C. XGBoost Watchdog

# An XGBoost classifier combines the monitoring signals and estimates the probability that the CNN prediction is incorrect.

# 

# The system also incorporates three complementary OOD indicators:

# \- Nearest-neighbour embedding distance.

# \- Mahalanobis distance.

# \- Maximum softmax probability uncertainty.

# 

# \### Workflow

# 

# Image Input → CNN Prediction → Reliability Signal Extraction → XGBoost Watchdog → Failure Risk Estimation → OOD Monitoring → Dashboard Output

# 

# \---

# 

# \## 3. Technologies Used

# 

# | Technology | Purpose |

# |---|---|

# | Python 3.11 | Main programming language |

# | PyTorch | CNN development and inference |

# | Torchvision | CIFAR-10 dataset and transformations |

# | Scikit-learn | Evaluation and distance estimation |

# | XGBoost | Failure prediction watchdog |

# | SHAP | Model explainability |

# | NumPy | Numerical computation |

# | Pandas | Data analysis |

# | Matplotlib | Visualization |

# | Streamlit | Interactive dashboard |

# | Jupyter Notebook | Experimentation |

# 

# \---

# 

# \## 4. Dataset

# 

# \### CIFAR-10

# 

# The primary classification dataset is CIFAR-10.

# 

# \- 10 image classes.

# \- 60,000 color images.

# \- 50,000 training images.

# \- 10,000 official test images.

# \- Image dimensions: 32 × 32 pixels.

# 

# \### Experimental Data Partitioning

# 

# The Phase 1 experimental design uses deterministic, stratified partitions:

# 

# | Partition | Samples |

# |---|---:|

# | CNN training | 40,000 |

# | CNN validation | 4,000 |

# | Watchdog training | 3,000 |

# | Watchdog validation | 1,500 |

# | Threshold calibration | 1,500 |

# | Official CIFAR-10 test | 10,000 |

# 

# The official test set was reserved for independent final evaluation.

# 

# \### CIFAR-10-C

# 

# The corruption robustness experiment uses CIFAR-10-C:

# 

# \- 19 corruption types.

# \- 5 severity levels.

# \- 95 benchmark groups.

# \- 950,000 total images evaluated.

# 

# \---

# 

# \## 5. Experimental Phases

# 

# The project was developed through seven phases.

# 

# \### Phase 1 — Core Reliability Framework

# 

# Developed the CNN classifier and XGBoost watchdog.

# 

# Implemented:

# \- Deterministic data partitioning.

# \- CNN training.

# \- Monitoring signal extraction.

# \- Watchdog training.

# \- Threshold calibration.

# \- Independent official test evaluation.

# 

# \### Phase 2 — Corruption Robustness

# 

# Evaluated the classifier under CIFAR-10-C corruptions.

# 

# Analyzed:

# \- Performance across corruption types.

# \- Performance across severity levels.

# \- Watchdog behavior under image degradation.

# \- Reliability changes under distributional corruption.

# 

# \### Phase 3 — Architecture Comparison

# 

# Compared:

# \- SmallCNN.

# \- DeeperCNN.

# 

# A ResNet18 pilot was also conducted but was not completed.

# 

# \### Phase 4 — Probability Calibration

# 

# Investigated temperature scaling to improve probability calibration.

# 

# Evaluated:

# \- Negative Log-Likelihood (NLL).

# \- Brier Score.

# \- Expected Calibration Error (ECE).

# 

# \### Phase 5 — Time-Series Monitoring

# 

# Developed a temporal monitoring system with:

# \- Rolling monitoring windows.

# \- Confidence and entropy tracking.

# \- Failure-risk monitoring.

# \- Distribution drift detection.

# \- Alert activation.

# \- Alert severity changes.

# \- Alert resolution.

# \- JSON and CSV alert history.

# 

# The lifecycle was tested using synthetic prediction streams.

# 

# \### Phase 6 — SHAP Explainability

# 

# Integrated SHAP TreeExplainer to understand watchdog decisions.

# 

# Evaluated global feature importance and individual prediction explanations.

# 

# \### Phase 7 — Final System Evaluation

# 

# Consolidated the results from the previous experiments.

# 

# Generated:

# \- Final evaluation JSON.

# \- Performance summary CSV.

# \- Architecture comparison.

# \- Calibration comparison.

# \- SHAP feature importance.

# \- Confusion matrix visualization.

# \- Corruption severity visualization.

# \- Calibration plots.

# \- Final project report.

# 

# \---

# 

# \## 6. Final Experimental Results

# 

# \### CNN Classification Performance

# 

# | Metric | Result |

# |---|---:|

# | Dataset | CIFAR-10 |

# | Test samples | 10,000 |

# | Deterministic accuracy | 67.48% |

# | Deterministic loss | 0.9185 |

# | MC-dropout mean prediction accuracy | 67.21% |

# 

# \### Watchdog Performance

# 

# The watchdog was evaluated using the independently reserved CIFAR-10 test set.

# 

# | Metric | Result |

# |---|---:|

# | Accuracy | 57.61% |

# | Balanced Accuracy | 66.98% |

# | Precision | 43.28% |

# | Recall | 94.21% |

# | F1-score | 59.31% |

# | F2-score | 76.26% |

# | ROC-AUC | 77.04% |

# | PR-AUC | 57.10% |

# 

# Fixed decision threshold: \*\*0.228048\*\*

# 

# The watchdog achieves high failure recall but produces a substantial number of false alarms.

# 

# This demonstrates the trade-off between detecting incorrect predictions and avoiding unnecessary alerts.

# 

# \### Confusion Matrix

# 

# | | Predicted Correct | Predicted Incorrect |

# |---|---:|---:|

# | Actually Correct | 2672 | 4049 |

# | Actually Incorrect | 190 | 3089 |

# 

# \### CIFAR-10-C Robustness

# 

# Mean CNN accuracy across all 95 corruption and severity groups:

# 

# \*\*54.20%\*\*

# 

# Accuracy by severity:

# 

# | Severity | Mean Accuracy |

# |---|---:|

# | 1 | 63.62% |

# | 2 | 58.42% |

# | 3 | 54.38% |

# | 4 | 49.61% |

# | 5 | 44.95% |

# 

# The results demonstrate declining classification performance as corruption severity increases.

# 

# \---

# 

# \## 7. Architecture Comparison

# 

# | Metric | SmallCNN | DeeperCNN |

# |---|---:|---:|

# | Validation Accuracy | 67.83% | 75.22% |

# | Parameters | 94,538 | 1,148,874 |

# | Inference Time | 0.3759 ms | 2.0796 ms |

# 

# DeeperCNN achieved higher validation accuracy at the cost of increased computational complexity.

# 

# \*\*Important limitation:\*\* DeeperCNN training was interrupted after four epochs. ResNet18 was evaluated only in a one-epoch pilot. Therefore, this is a preliminary architecture comparison, not a fully controlled benchmark.

# 

# \---

# 

# \## 8. Probability Calibration

# 

# Temperature scaling was evaluated for both CNN architectures.

# 

# | Metric | SmallCNN | DeeperCNN |

# |---|---:|---:|

# | Temperature | 0.9816 | 1.1036 |

# | NLL Before | 0.8414 | 0.6199 |

# | NLL After | 0.8388 | 0.6138 |

# | Brier Before | 0.4160 | 0.3028 |

# | Brier After | 0.4153 | 0.3005 |

# | ECE Before | 0.0521 | 0.0439 |

# | ECE After | 0.0523 | 0.0303 |

# 

# The calibration evaluation used a relatively small 750-sample evaluation partition, so the results should be interpreted cautiously.

# 

# \---

# 

# \## 9. Time-Series Monitoring

# 

# The monitoring system was tested with a synthetic stream of 150 predictions.

# 

# Implemented alert events:

# \- ACTIVATED

# \- SEVERITY\_CHANGED

# \- RESOLVED

# 

# Results:

# \- Total predictions: 150.

# \- Alert events: 12.

# \- Active alerts at completion: 0.

# \- Alert activations: 5.

# \- Alert resolutions: 5.

# \- Severity changes: 2.

# 

# These experiments demonstrate the alert lifecycle under controlled synthetic conditions, not real-world deployment performance.

# 

# \---

# 

# \## 10. SHAP Explainability

# 

# SHAP TreeExplainer was used to explain the XGBoost watchdog.

# 

# The analysis covered 1,500 watchdog validation samples.

# 

# \### Global Feature Importance

# 

# | Feature | Mean Absolute SHAP Value |

# |---|---:|

# | Low Confidence | 1.13658 |

# | Entropy | 0.23172 |

# | Embedding Distance | 0.21826 |

# | MC-Dropout Variance | 0.15861 |

# | Mahalanobis Distance | 0.13839 |

# | Stochastic Disagreement | 0.09607 |

# 

# Low confidence was the most influential feature in the trained watchdog.

# 

# SHAP values explain contributions to the model's raw classification margin (log-odds), not direct changes in predicted probability. Feature importance also does not establish causation.

# 

# \---

# 

# \## 11. Running the Project

# 

# \### Requirements

# 

# \- Python 3.10 or 3.11.

# \- Windows, Linux or macOS.

# \- CPU or compatible GPU.

# \- Internet connection for initial dataset downloads.

# 

# \### Installation

# 

# Clone the repository or download the project.

# 

# Create a virtual environment:

# 

# ```bash

# python -m venv .venv

# ```

# 

# Activate it on Windows:

# 

# ```cmd

# .venv\\Scripts\\activate

# ```

# 

# Install dependencies:

# 

# ```bash

# pip install -r requirements.txt

# ```

# 

# \### Launch the Phase 1 Dashboard

# 

# The redesigned experimental dashboard uses Phase 1 artifacts.

# 

# From the project root:

# 

# ```bash

# streamlit run app\_phase1.py

# ```

# 

# Upload a JPG or PNG image to view:

# \- CNN predicted class.

# \- Prediction confidence.

# \- Watchdog failure risk.

# \- Monitoring signal values.

# \- OOD detection results.

# \- SHAP-based explanations.

# 

# \### Original Dashboard

# 

# The original application is preserved separately:

# 

# ```bash

# streamlit run app.py

# ```

# 

# It uses the original model and artifacts rather than the Phase 1 experimental artifacts.

# 

# \*\*Important:\*\* Do not mix original artifacts with Phase 1 artifacts.

# 

# \---

# 

# \## 12. Project Structure

# 

# ```text

# silent\_failure\_detector/

# │

# ├── app.py

# ├── app\_original\_backup.py

# ├── app\_phase1.py

# ├── train\_all.py

# │

# ├── src/

# │   ├── model.py

# │   ├── data.py

# │   └── monitoring.py

# │

# ├── experiments/

# │   ├── phase1/

# │   ├── phase2/

# │   ├── phase3/

# │   ├── phase4/

# │   ├── phase5/

# │   ├── phase6/

# │   └── phase7/

# │

# ├── artifacts/

# │   ├── phase1/

# │   ├── phase2/

# │   ├── phase3/

# │   ├── phase4/

# │   ├── phase5/

# │   ├── phase6/

# │   └── phase7/

# │

# ├── notebooks/

# ├── reports/

# ├── data/

# ├── requirements.txt

# ├── PROJECT\_STRUCTURE.txt

# └── README.md

# ```

# 

# The trained models and experiment outputs are stored under `artifacts/`.

# 

# The Phase 1 dashboard requires its corresponding Phase 1 artifacts to be available.

# 

# \---

# 

# \## 13. Limitations

# 

# 1\. The watchdog produces a substantial number of false positives.

# 2\. The CNN classification accuracy leaves room for improvement.

# 3\. Architecture comparison is incomplete.

# 4\. Probability calibration evaluation uses a relatively small sample.

# 5\. Time-series monitoring was tested using synthetic data.

# 6\. OOD detection cannot guarantee semantic correctness.

# 7\. CIFAR-10-C averages are descriptive and are not standardized mean Corruption Error (mCE).

# 8\. SHAP feature importance does not establish causation.

# 9\. The dashboard demonstration images do not constitute independent ground-truth validation.

# 

# The project is an experimental research prototype, not a production-validated safety system.

# 

# \---

# 

# \## 14. Future Improvements

# 

# Potential extensions include:

# 

# \- Improve CNN classification accuracy.

# \- Reduce watchdog false-positive rates.

# \- Evaluate additional architectures under equal training conditions.

# \- Expand OOD evaluation using more external datasets.

# \- Validate monitoring with real-world image streams.

# \- Improve probability calibration.

# \- Optimize CPU and GPU inference performance.

# \- Introduce adaptive monitoring thresholds.

# \- Conduct larger-scale deployment-oriented testing.

# 

# \---

# 

# \## 15. Conclusion

# 

# Silent Failure Detector demonstrates a multi-signal approach to monitoring the reliability of deep learning image classifiers.

# 

# By combining predictive uncertainty, stochastic inference, embedding-based distance measures, Mahalanobis distance and a learned XGBoost watchdog, the system attempts to identify potentially incorrect predictions that conventional confidence-based monitoring may overlook.

# 

# The project also demonstrates corruption robustness evaluation, probability calibration, temporal alert management and explainability.

# 

# The experiments show that a separate monitoring model can identify many classifier failures. However, false-positive burden, incomplete architecture experiments and the absence of real-world deployment validation remain important challenges.

# 

# The resulting system provides a foundation for further research into reliable and trustworthy machine learning.

# 

# \---

# 

# \*\*Project:\*\* Silent Failure Detector  

# \*\*Domain:\*\* Machine Learning / Deep Learning / Model Reliability  

# \*\*Primary Dataset:\*\* CIFAR-10  

# \*\*Monitoring Model:\*\* XGBoost  

# \*\*Explainability:\*\* SHAP  

# \*\*Interface:\*\* Streamlit  

# \*\*Development Environment:\*\* Python 3.11

