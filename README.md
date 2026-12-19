# Silent Failure Detector

**Project status:** Experimental research prototype â€” nine research and development phases completed.

## 1. Project Overview

Deep learning classifiers can produce incorrect predictions with high confidence. These silent failures are particularly problematic when models are deployed in environments where prediction reliability matters.

Silent Failure Detector introduces an independent monitoring layer alongside a CNN classifier to estimate the likelihood that a prediction is incorrect.

The system combines:

- CNN-based image classification.
- Predictive uncertainty estimation.
- Monte Carlo dropout.
- Stochastic prediction disagreement.
- Embedding-based distance monitoring.
- Mahalanobis distance.
- XGBoost-based failure prediction.
- Out-of-distribution monitoring.
- Time-series monitoring and alert management.
- SHAP-based explainability.
- Interactive Streamlit dashboards.

The objective is to estimate prediction reliability rather than blindly trusting the classifier's confidence.

> **Important:** Monitoring is label-free at inference time. However, the watchdog requires labeled examples during development to learn whether the underlying classifier makes correct predictions. Its risk score is an estimate, not a guarantee.

---

## 2. System Architecture

The system consists of three main components.

### A. Base Classifier

A PyTorch CNN predicts an image category.

Two principal classifier configurations have been developed:

- SmallCNN: original CIFAR-10 classifier.
- DeeperCNN: improved classifier trained using GPU acceleration.

### B. Reliability Monitoring Layer

The monitoring layer extracts six signals:

1. Predictive entropy.
2. Low confidence.
3. MC-dropout variance.
4. Stochastic prediction disagreement.
5. Embedding distance.
6. Mahalanobis distance.

### C. XGBoost Watchdog

An XGBoost classifier combines the monitoring signals and estimates the probability that the CNN prediction is incorrect.

The system also incorporates complementary OOD indicators:

- Nearest-neighbour embedding distance.
- Mahalanobis distance.
- Maximum softmax probability uncertainty.

### Workflow

Image Input â†’ CNN Prediction â†’ Reliability Signal Extraction â†’ XGBoost Watchdog â†’ Failure Risk Estimation â†’ OOD Monitoring â†’ Dashboard Output

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| PyTorch | CNN development and inference |
| Torchvision | Image datasets and transformations |
| Scikit-learn | Evaluation and distance estimation |
| XGBoost | Failure prediction watchdog |
| SHAP | Model explainability |
| NumPy | Numerical computation |
| Pandas | Data analysis |
| Matplotlib | Visualization |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Experimentation |
| Google Colab | GPU-accelerated training |

---

## 4. Datasets

### CIFAR-10

The original classification experiments use CIFAR-10:

- 10 image classes.
- 60,000 colour images.
- 50,000 training images.
- 10,000 official test images.
- Image dimensions: 32 Ã— 32 pixels.

### Experimental Data Partitioning

The original Phase 1 experimental design uses deterministic partitions:

| Partition | Samples |
|---|---:|
| CNN training | 40,000 |
| CNN validation | 4,000 |
| Watchdog training | 3,000 |
| Watchdog validation | 1,500 |
| Threshold calibration | 1,500 |
| Official CIFAR-10 test | 10,000 |

The official test set was reserved for independent evaluation.

### CIFAR-10-C

The corruption robustness experiment uses CIFAR-10-C:

- 19 corruption types.
- 5 severity levels.
- 95 benchmark groups.
- 950,000 total images evaluated.

### Real-World Image Recognition

Phase 10 is planned to move beyond the original CIFAR-10 image domain using real-world image recognition and transfer learning.

---

## 5. Experimental Phases

### Phase 1 â€” Core Reliability Framework

Developed the original CNN classifier and XGBoost watchdog.

Implemented:

- Deterministic data partitioning.
- CNN training.
- Monitoring signal extraction.
- Watchdog training.
- Threshold calibration.
- Independent official test evaluation.

### Phase 2 â€” Corruption Robustness

Evaluated the classifier under CIFAR-10-C corruptions.

Analyzed:

- Performance across corruption types.
- Performance across severity levels.
- Watchdog behaviour under image degradation.
- Reliability changes under distributional corruption.

### Phase 3 â€” Architecture Comparison

Compared:

- SmallCNN.
- DeeperCNN.

A ResNet18 pilot was also conducted but was not completed in this phase.

### Phase 4 â€” Probability Calibration

Investigated temperature scaling to improve probability calibration.

Evaluated:

- Negative Log-Likelihood (NLL).
- Brier Score.
- Expected Calibration Error (ECE).

### Phase 5 â€” Time-Series Monitoring

Developed a temporal monitoring system with:

- Rolling monitoring windows.
- Confidence and entropy tracking.
- Failure-risk monitoring.
- Distribution drift detection.
- Alert activation.
- Alert severity changes.
- Alert resolution.
- JSON and CSV alert history.

The lifecycle was tested using synthetic prediction streams.

### Phase 6 â€” SHAP Explainability

Integrated SHAP TreeExplainer to understand watchdog decisions.

Evaluated global feature importance and individual prediction explanations.

### Phase 7 â€” Final System Evaluation

Consolidated the results from previous experiments.

Generated:

- Final evaluation JSON.
- Performance summary CSV.
- Architecture comparison.
- Calibration comparison.
- SHAP feature importance.
- Confusion matrix visualization.
- Corruption severity visualization.
- Calibration plots.
- Final project report.

### Phase 8 â€” GPU-Accelerated Classifier Improvement

Trained DeeperCNN using Google Colab with a Tesla T4 GPU.

Training configuration:

- Architecture: DeeperCNN.
- Optimizer: AdamW.
- Learning rate: 0.001.
- Batch size: 128.
- Maximum epochs: 30.
- Weight decay: 0.0005.
- Cosine learning-rate scheduling.
- Mixed-precision training.
- Early stopping based on validation performance.

The best checkpoint was obtained at epoch 27.

Results:

- Best validation accuracy: 88.92%.
- Final training accuracy: 96.30%.
- Final validation accuracy: 88.88%.
- Official CIFAR-10 test accuracy: 89.54%.

The official test evaluation was performed after model selection.

The DeeperCNN checkpoint is stored at:

`artifacts/phase8/deeper_cnn_phase8_best.pt`

### Phase 9 â€” DeeperCNN Reliability Watchdog Reconstruction

The original watchdog was developed around SmallCNN embeddings.

DeeperCNN produces 256-dimensional embeddings instead of the original 128-dimensional representation. Therefore, the original embedding-based monitoring artifacts could not be reused directly.

Phase 9 reconstructed the reliability monitoring pipeline for DeeperCNN.

Implemented:

- Reference embedding extraction.
- Nearest-neighbour embedding index.
- Ledoit-Wolf Mahalanobis statistics.
- Six-signal monitoring feature extraction.
- MC-dropout inference with eight stochastic passes.
- XGBoost watchdog training.
- Independent threshold calibration.
- Phase 9 monitoring artifacts.
- DeeperCNN-compatible Streamlit dashboard.

The watchdog was trained using 3,000 samples and validated using 1,500 separate samples.

An additional 1,500-sample calibration partition was used for threshold selection.

The official test set was not used during watchdog training or threshold calibration.

---

## 6. Experimental Results

### Phase 1 â€” SmallCNN Classification Performance

| Metric | Result |
|---|---:|
| Dataset | CIFAR-10 |
| Test samples | 10,000 |
| Deterministic accuracy | 67.48% |
| Deterministic loss | 0.9185 |
| MC-dropout mean prediction accuracy | 67.21% |

### Phase 1 â€” Original Watchdog Performance

Evaluated on the independently reserved CIFAR-10 test set.

| Metric | Result |
|---|---:|
| Accuracy | 57.61% |
| Balanced Accuracy | 66.98% |
| Precision | 43.28% |
| Recall | 94.21% |
| F1-score | 59.31% |
| F2-score | 76.26% |
| ROC-AUC | 77.04% |
| PR-AUC | 57.10% |

Fixed decision threshold: **0.228048**

The watchdog achieved high failure recall but produced a substantial number of false alarms.

### CIFAR-10-C Robustness

Mean CNN accuracy across all 95 corruption and severity groups:

**54.20%**

Accuracy by severity:

| Severity | Mean Accuracy |
|---|---:|
| 1 | 63.62% |
| 2 | 58.42% |
| 3 | 54.38% |
| 4 | 49.61% |
| 5 | 44.95% |

The results demonstrate declining classification performance as corruption severity increases.

### Phase 3 â€” Preliminary Architecture Comparison

| Metric | SmallCNN | DeeperCNN |
|---|---:|---:|
| Validation Accuracy | 67.83% | 75.22% |
| Parameters | 94,538 | 1,148,874 |
| Inference Time | 0.3759 ms | 2.0796 ms |

These are preliminary Phase 3 results, before the extended Phase 8 DeeperCNN training.

### Phase 8 â€” Improved DeeperCNN

| Metric | Result |
|---|---:|
| Architecture | DeeperCNN |
| Best epoch | 27 |
| Best validation accuracy | 88.92% |
| Final training accuracy | 96.30% |
| Final validation accuracy | 88.88% |
| Official test samples | 10,000 |
| Official test accuracy | **89.54%** |
| Official test loss | 0.3561 |

Comparison with the original SmallCNN:

| Metric | SmallCNN | Phase 8 DeeperCNN |
|---|---:|---:|
| Official test accuracy | 67.48% | 89.54% |

Absolute accuracy improvement: **22.06 percentage points**.

### Phase 9 â€” DeeperCNN Watchdog Validation

The Phase 9 watchdog was evaluated on its separate validation partition.

| Metric | Result |
|---|---:|
| Validation samples | 1,500 |
| Accuracy | 84.80% |
| Balanced Accuracy | 82.51% |
| Precision | 35.48% |
| Recall | 79.71% |
| F1-score | 49.11% |
| F2-score | 63.81% |
| ROC-AUC | 89.97% |
| PR-AUC | 41.32% |
| False Positive Rate | 14.68% |

### Phase 9 â€” Threshold Calibration

The threshold was selected using a separate calibration partition.

| Metric | Result |
|---|---:|
| Calibration samples | 1,500 |
| Actual classifier failures | 140 |
| Failure prevalence | 9.33% |
| Selected threshold | 0.492348 |
| Accuracy | 85.00% |
| Balanced Accuracy | 83.08% |
| Precision | 36.33% |
| Recall | 80.71% |
| F2-score | 64.87% |
| False Positive Rate | 14.56% |

The threshold was selected by optimizing F2-score, prioritizing failure recall while accounting for precision.

**Important:** Phase 9 watchdog results are validation and calibration results, not independent official test results. The watchdog has not yet received a separate final test evaluation.

---

## 7. Probability Calibration

Temperature scaling was evaluated for both original CNN architectures.

| Metric | SmallCNN | DeeperCNN |
|---|---:|---:|
| Temperature | 0.9816 | 1.1036 |
| NLL Before | 0.8414 | 0.6199 |
| NLL After | 0.8388 | 0.6138 |
| Brier Before | 0.4160 | 0.3028 |
| Brier After | 0.4153 | 0.3005 |
| ECE Before | 0.0521 | 0.0439 |
| ECE After | 0.0523 | 0.0303 |

The calibration evaluation used a relatively small 750-sample evaluation partition, so the results should be interpreted cautiously.

---

## 8. Time-Series Monitoring

The monitoring system was tested with a synthetic stream of 150 predictions.

Implemented alert events:

- ACTIVATED
- SEVERITY_CHANGED
- RESOLVED

Results:

- Total predictions: 150.
- Alert events: 12.
- Active alerts at completion: 0.
- Alert activations: 5.
- Alert resolutions: 5.
- Severity changes: 2.

These experiments demonstrate the alert lifecycle under controlled synthetic conditions, not real-world deployment performance.

---

## 9. SHAP Explainability

SHAP TreeExplainer was used to explain the original XGBoost watchdog.

The analysis covered 1,500 watchdog validation samples.

### Global Feature Importance

| Feature | Mean Absolute SHAP Value |
|---|---:|
| Low Confidence | 1.13658 |
| Entropy | 0.23172 |
| Embedding Distance | 0.21826 |
| MC-Dropout Variance | 0.15861 |
| Mahalanobis Distance | 0.13839 |
| Stochastic Disagreement | 0.09607 |

Low confidence was the most influential feature in the original trained watchdog.

SHAP values explain contributions to the model's raw classification margin (log-odds), not direct changes in predicted probability. Feature importance does not establish causation.

The Phase 9 watchdog uses a separately trained XGBoost model and should be explained using its own SHAP analysis.

---

## 10. Running the Project

### Requirements

- Python 3.10 or 3.11.
- Windows, Linux or macOS.
- CPU or compatible GPU.
- Internet connection for initial dataset downloads.

### Installation

Clone the repository:

```bash
git clone https://github.com/skanda-commits/silent-failure-detector.git
cd silent-failure-detector
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Launch the Original Dashboard

```bash
streamlit run app.py
```

### Launch the Phase 1 Dashboard

```bash
streamlit run app_phase1.py
```

This dashboard uses the original Phase 1 experimental model and artifacts.

### Launch the Phase 9 Dashboard

```bash
streamlit run app_phase9.py
```

This dashboard uses:

- The Phase 8 DeeperCNN checkpoint.
- The Phase 9 XGBoost watchdog.
- The Phase 9 embedding index.
- The Phase 9 Mahalanobis statistics.
- The Phase 9 calibrated threshold.

Upload a JPG or PNG image to view the classifier prediction, monitoring signals, estimated failure risk and SHAP explanation.

**Important:** Keep each dashboard paired with its corresponding model and monitoring artifacts. Do not mix artifacts from different phases.

---

## 11. Project Structure

```text
silent_failure_detector/
â”‚
â”œâ”€â”€ app.py
â”œâ”€â”€ app_original_backup.py
â”œâ”€â”€ app_phase1.py
â”œâ”€â”€ app_phase9.py
â”œâ”€â”€ train_all.py
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ model.py
â”‚   â”œâ”€â”€ data.py
â”‚   â””â”€â”€ monitoring.py
â”‚
â”œâ”€â”€ experiments/
â”‚   â”œâ”€â”€ phase1/
â”‚   â”œâ”€â”€ phase2/
â”‚   â”œâ”€â”€ phase3/
â”‚   â”œâ”€â”€ phase4/
â”‚   â”œâ”€â”€ phase5/
â”‚   â”œâ”€â”€ phase6/
â”‚   â”œâ”€â”€ phase7/
â”‚   â”œâ”€â”€ phase8/
â”‚   â”‚   â””â”€â”€ train_cnn_phase8.py
â”‚   â””â”€â”€ phase9/
â”‚       â”œâ”€â”€ generate_watchdog_data_phase9.py
â”‚       â”œâ”€â”€ train_watchdog_phase9.py
â”‚       â””â”€â”€ calibrate_watchdog_threshold_phase9.py
â”‚
â”œâ”€â”€ artifacts/
â”‚   â”œâ”€â”€ phase1/
â”‚   â”œâ”€â”€ phase2/
â”‚   â”œâ”€â”€ phase3/
â”‚   â”œâ”€â”€ phase4/
â”‚   â”œâ”€â”€ phase5/
â”‚   â”œâ”€â”€ phase6/
â”‚   â”œâ”€â”€ phase7/
â”‚   â”œâ”€â”€ phase8/
â”‚   â”‚   â””â”€â”€ deeper_cnn_phase8_best.pt
â”‚   â””â”€â”€ phase9/
â”‚       â”œâ”€â”€ embedding_index_phase9.joblib
â”‚       â”œâ”€â”€ mahalanobis_stats_phase9.joblib
â”‚       â”œâ”€â”€ watchdog_phase9.joblib
â”‚       â””â”€â”€ watchdog_threshold_phase9.json
â”‚
â”œâ”€â”€ notebooks/
â”œâ”€â”€ reports/
â”œâ”€â”€ data/
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ PROJECT_STRUCTURE.txt
â””â”€â”€ README.md
```

Additional Phase 9 JSON and NPZ files are stored alongside the listed artifacts.

---

## 12. Limitations

1. The original watchdog produces a substantial number of false positives.
2. Phase 9 watchdog performance has not yet been evaluated on an independent official test partition.
3. Architecture comparison is not fully controlled across all experiments.
4. Probability calibration evaluation uses a relatively small sample.
5. Time-series monitoring was tested using synthetic data.
6. OOD detection cannot guarantee semantic correctness.
7. CIFAR-10-C averages are descriptive and are not standardized mean Corruption Error (mCE).
8. SHAP feature importance does not establish causation.
9. The dashboard demonstration images do not constitute independent ground-truth validation.
10. CIFAR-10 classification does not establish general real-world image recognition capability.

The project is an experimental research prototype, not a production-validated safety system.

---

## 13. Future Improvements

Potential extensions include:

- Real-world image recognition using pretrained architectures.
- Transfer learning and fine-tuning.
- Broader image-class coverage.
- Independent Phase 9 watchdog test evaluation.
- Reduced watchdog false-positive rates.
- Expanded OOD evaluation using external datasets.
- Real-world monitoring validation.
- Improved probability calibration.
- GPU and CPU inference optimization.
- Adaptive monitoring thresholds.

---

## 14. Conclusion

Silent Failure Detector demonstrates a multi-signal approach to monitoring the reliability of deep learning image classifiers.

The project progressed from an initial CIFAR-10 CNN and watchdog framework to an improved GPU-trained DeeperCNN and a separately reconstructed reliability monitoring pipeline.

The Phase 8 classifier achieved 89.54% official CIFAR-10 test accuracy. Phase 9 established a compatible XGBoost watchdog, embedding-based monitoring artifacts and a dedicated dashboard.

The experiments demonstrate the potential of independent reliability monitoring while highlighting the importance of false-positive control, independent evaluation and broader real-world validation.

The resulting system provides a foundation for further research into reliable and trustworthy machine learning.

---

**Project:** Silent Failure Detector
**Domain:** Machine Learning / Deep Learning / Model Reliability
**Primary Dataset:** CIFAR-10
**Primary Classifier:** DeeperCNN
**Monitoring Model:** XGBoost
**Explainability:** SHAP
**Interface:** Streamlit
**Development Environment:** Python 3.11
**GPU Training:** Google Colab Tesla T4
