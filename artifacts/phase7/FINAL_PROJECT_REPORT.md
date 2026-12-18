
# Silent Failure Detector
## Phase 7 - Final System Evaluation

Generated: 2026-12-18T21:00:49.322499+05:30

---

## 1. Project Overview

The Silent Failure Detector combines a CNN classifier with
a machine-learning watchdog and multiple reliability signals.

The system aims to identify potentially incorrect predictions
rather than relying exclusively on classifier confidence.

## 2. CNN Official Test Performance

- Dataset: CIFAR-10
- Test samples: 10000
- Deterministic accuracy: 67.48%
- Deterministic loss: 0.9185
- MC-dropout mean prediction accuracy:
  67.21%

The official test set was not used for training or tuning.

## 3. Watchdog Performance

- Accuracy: 57.61%
- Balanced accuracy: 66.98%
- Precision: 43.28%
- Recall: 94.21%
- F1-score: 59.31%
- F2-score: 76.26%
- ROC-AUC: 77.04%

### Confusion Matrix

- True negatives: 2672
- False positives: 4049
- False negatives: 190
- True positives: 3089

The watchdog prioritizes identifying incorrect predictions.
Its high recall comes with a substantial false-positive rate.

Fixed threshold: 0.228048

## 4. Corruption Robustness

- Corruption types: 19
- Severity levels: 5
- Benchmark groups: 95
- Total images: 950,000
- Mean CNN accuracy: 
  54.2%

Accuracy decreases under increasingly severe corruptions.

## 5. Architecture Comparison


### SmallCNN
- Validation accuracy: 67.83%
- Parameters: 94,538
- Inference time: 0.3759 ms/image

### DeeperCNN
- Validation accuracy: 75.22%
- Parameters: 1,148,874
- Inference time: 2.0796 ms/image


DeeperCNN training was interrupted after four epochs.
The architecture comparison should therefore be treated
as preliminary rather than a fully controlled benchmark.

## 6. Probability Calibration


### SmallCNN
- Temperature: 0.9816
- NLL: 0.8414 -> 0.8388
- Brier score: 0.4160 -> 0.4153
- ECE: 0.0521 -> 0.0523

### DeeperCNN
- Temperature: 1.1036
- NLL: 0.6199 -> 0.6138
- Brier score: 0.3028 -> 0.3005
- ECE: 0.0439 -> 0.0303


## 7. Time-Series Monitoring

- Synthetic predictions: 150
- Alert events: 12
- Active alerts at completion: 0

The alert lifecycle was tested using synthetic data.
This does not establish live deployment performance.

## 8. Explainability

SHAP analysis used 1500
watchdog validation samples.

Global feature importance:

- low_confidence: 1.13658
- entropy: 0.23172
- embedding_distance: 0.21826
- mc_dropout_variance: 0.15861
- mahalanobis_distance: 0.13839
- stochastic_disagreement: 0.09607


SHAP values explain raw model margins (log-odds),
not direct probability changes.

## 9. Limitations

1. The watchdog produces many false alarms.
2. Architecture comparison is incomplete.
3. Calibration evaluation uses a relatively small sample.
4. Time-series monitoring was tested synthetically.
5. OOD detection cannot guarantee semantic correctness.
6. CIFAR-10-C averages are descriptive, not standardized mCE.
7. SHAP feature importance does not establish causation.

## 10. Conclusion

The project demonstrates a multi-signal reliability-monitoring
approach for image classification.

It combines predictive uncertainty, stochastic inference,
embedding-based distance signals, a learned watchdog,
OOD detection, temporal alerts and explainability.

The experiments show that monitoring can identify many
potential CNN failures, particularly under distributional
corruption. However, the watchdog's false-positive burden
and the incomplete architecture experiments remain important
limitations.

The system is an experimental prototype, not a production-
validated safety guarantee.
