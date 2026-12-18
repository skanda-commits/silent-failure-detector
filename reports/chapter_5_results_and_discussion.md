\# CHAPTER 5: RESULTS AND DISCUSSION



\## 5.1 Introduction



This chapter presents the experimental results and analysis of the proposed Silent Failure Detector. The system combines a Convolutional Neural Network (CNN) image classifier with an XGBoost-based watchdog and three Out-of-Distribution (OOD) detection mechanisms.



The primary objective is to identify potentially unreliable CNN predictions and detect inputs that differ from the training data distribution.



The proposed framework performs two complementary monitoring functions: Failure-Risk Assessment, which estimates the risk of an incorrect classification, and OOD Assessment, which identifies potentially unusual inputs.



\## 5.2 Experimental Setup



The proposed system was developed using the CIFAR-10 dataset, which contains ten image categories:



\- Airplane

\- Automobile

\- Bird

\- Cat

\- Deer

\- Dog

\- Frog

\- Horse

\- Ship

\- Truck



The Base CNN Model acts as the primary image classifier. Six monitoring signals are extracted and supplied to an XGBoost Watchdog to estimate the risk of an incorrect prediction.



The six monitoring signals are:



1\. Predictive entropy.

2\. Low confidence.

3\. MC dropout variance.

4\. Stochastic disagreement.

5\. Embedding distance.

6\. Mahalanobis distance.



The system also incorporates three OOD detection mechanisms:



1\. Nearest-Neighbour Distance.

2\. Mahalanobis Distance.

3\. Maximum Softmax Probability (MSP) uncertainty.



The MSP uncertainty score is calculated as:



\*\*MSP Uncertainty = 1 − Maximum Softmax Probability\*\*



The three OOD detectors contribute to a Combined OOD Assessment using logical OR: an OOD warning is generated if any detector exceeds its corresponding threshold.



A Streamlit Dashboard was developed to display classification results, estimated failure risk, individual OOD detector results, and the overall system assessment.



\## 5.3 CNN Classification Results



The Base CNN Model achieved the following performance:



| Metric | Result |

|---|---:|

| Validation accuracy | 67.74% |

| Test accuracy | 68.00% |

| Test loss | 0.9184 |



These results indicate that the CNN learned to classify the ten CIFAR-10 categories, although its classification performance leaves room for improvement.



\## 5.4 Illustrative Image Experiments



Four images were evaluated through the Streamlit Dashboard to observe the behaviour of the proposed monitoring framework.



| Test image | Predicted class | CNN confidence | Estimated failure risk |

|---|---|---:|---:|

| Cat image | Cat | 43.1% | 41.5% |

| Blank white canvas | Airplane | 39.3% | 42.3% |

| External WhatsApp image | Cat | 34.2% | 59.8% |

| Toyota Corolla photograph | Automobile | 99.7% | 3.9% |



The first three experiments produced failure-risk warnings because their Estimated Failure-Risk Scores exceeded the decision threshold of 0.0986.



The Toyota Corolla photograph produced an Estimated Failure-Risk Score of 3.9%, which was below the decision threshold.



These experiments illustrate how the XGBoost Watchdog responds differently to inputs with different prediction characteristics. However, they are illustrative observations rather than a statistically significant evaluation of watchdog performance.



\## 5.5 OOD Detection Results



The Toyota Corolla photograph produced the following OOD detection results:



| Detector | Measured score | Threshold | Result |

|---|---:|---:|---|

| Nearest-Neighbour Distance | 5.02954 | 3.77415 | Alert |

| Mahalanobis Distance | 19.46410 | 17.27037 | Alert |

| MSP Uncertainty | 0.00058 | 0.77648 | No alert |



The embedding-based detectors identified the photograph as potentially unusual relative to the CIFAR-10 training representation, even though the CNN classified it as an automobile with 99.7% confidence.



The MSP detector did not raise an alert because the CNN produced a highly confident prediction.



This demonstrates that classification confidence and embedding-based distributional similarity measure different aspects of model behaviour.



It is important to note that the Toyota photograph belongs to the automobile semantic category. Therefore, this example is better interpreted as an external real-world domain-shift example rather than a clear semantic OOD example.



\## 5.6 CIFAR-100 OOD Evaluation



A separate quantitative experiment was conducted using CIFAR-100 as the OOD dataset and CIFAR-10 as the in-distribution dataset.



The evaluation results were:



| Detector | AUROC | Average Precision |

|---|---:|---:|

| Nearest-Neighbour Distance | 0.5189 | 0.5219 |

| Mahalanobis Distance | 0.5224 | 0.5407 |

| MSP Uncertainty | 0.6809 | 0.6379 |



MSP uncertainty achieved the highest AUROC and Average Precision among the three individual detectors.



However, its fixed-threshold OOD recall was only 2.89%, with a false-positive rate of 1.27%.



The results indicate that MSP ranked CIFAR-100 examples better than the two distance-based methods, but the calibrated threshold detected only a small proportion of OOD examples.



The distance-based methods also showed substantial overlap between CIFAR-10 and CIFAR-100 score distributions.



The fixed thresholds were calibrated using the 99th percentile of clean CIFAR-10 validation scores. Therefore, the low OOD recall indicates that this calibration strategy was conservative and did not provide strong OOD detection coverage.



\## 5.7 Discussion



The experiments reveal several important observations.



\*\*1. Classification confidence does not guarantee reliability.\*\*



The blank canvas and external image experiments demonstrate that the CNN can assign familiar class labels to inputs that do not clearly correspond to CIFAR-10 categories.



\*\*2. The XGBoost Watchdog provides an additional reliability signal.\*\*



The watchdog raised estimated failure-risk warnings for the first three illustrative experiments. This indicates that monitoring signals can provide information beyond the CNN's predicted class and confidence.



\*\*3. OOD detectors can disagree.\*\*



The Toyota Corolla experiment showed that Nearest-Neighbour Distance and Mahalanobis Distance raised warnings, while MSP uncertainty did not.



\*\*4. High classification confidence does not guarantee in-distribution status.\*\*



The Toyota Corolla was classified with 99.7% confidence, but two embedding-based detectors identified an unusual representation relative to the CIFAR-10 reference data.



\*\*5. OOD detection remains challenging.\*\*



The CIFAR-100 experiment showed limited discrimination by the distance-based detectors and low fixed-threshold detection recall across all three individual mechanisms.



Overall, the results demonstrate the importance of combining complementary monitoring mechanisms rather than relying exclusively on classification confidence.



\## 5.8 Limitations



The current implementation has several limitations:



1\. The CNN achieves 68% test accuracy, leaving scope for improvement.

2\. The watchdog threshold was selected using watchdog validation data, so the reported validation performance may be optimistic.

3\. The Estimated Failure-Risk Score is not a calibrated probability.

4\. OOD thresholds were calibrated using clean CIFAR-10 validation examples.

5\. CIFAR-100 evaluation does not establish generalization to every possible external image or distribution shift.

6\. The four dashboard experiments are illustrative examples and do not establish statistical performance.

7\. The watchdog development used CIFAR-10 test images. Therefore, its reported validation results should not be interpreted as independent final test performance.

8\. The Combined OOD Assessment uses logical OR across three detectors. Consequently, the combined alert behaviour may differ from that of each individual detector, and the detectors should not be assumed to be statistically independent.



\## 5.9 Conclusion



The Silent Failure Detector demonstrates a framework for monitoring image-classification reliability using multiple monitoring signals and complementary detection mechanisms.



The experiments show that a CNN may produce highly confident predictions for unusual external inputs, while embedding-based OOD detectors can identify distributional differences that confidence-based detection may miss.



The XGBoost Watchdog provides an additional Estimated Failure-Risk Score, allowing the system to distinguish potentially unreliable predictions from possible OOD inputs.



Although the current implementation has limitations in classification accuracy and OOD detection performance, it provides a useful foundation for further research into reliable and trustworthy machine-learning systems.

