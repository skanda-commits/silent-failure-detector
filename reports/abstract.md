# ABSTRACT

Deep-learning-based image-classification systems are widely used in various applications. However, these systems may produce incorrect predictions with high confidence or encounter unfamiliar inputs without explicitly indicating that their outputs may be unreliable. This creates a need for additional monitoring mechanisms to improve the reliability of machine-learning models.

The **Silent Failure Detector** is a reliability-monitoring framework developed to identify potentially incorrect image-classification predictions and detect unusual input data. The proposed system combines a Convolutional Neural Network (CNN) classifier with an XGBoost-based watchdog and three Out-of-Distribution (OOD) detection mechanisms.

The CNN is trained using the CIFAR-10 dataset to classify images into ten categories. Six monitoring signals, namely predictive entropy, low confidence, MC dropout variance, stochastic disagreement, embedding distance, and Mahalanobis distance, are extracted from the CNN and supplied to the XGBoost watchdog. The watchdog generates an Estimated Failure-Risk Score to indicate the risk of an incorrect prediction.

Additionally, the system implements Nearest-Neighbour Distance, Mahalanobis Distance, and Maximum Softmax Probability (MSP) uncertainty for OOD detection. Their outputs are combined using logical OR to generate an overall OOD assessment. A Streamlit-based dashboard provides an interactive interface for displaying classification predictions, confidence scores, failure-risk warnings, and OOD detection results.

The CNN achieved a test accuracy of **68.00%** on CIFAR-10. In the quantitative OOD evaluation using CIFAR-100, MSP uncertainty achieved the highest AUROC of **0.6809**, compared with 0.5189 for Nearest-Neighbour Distance and 0.5224 for Mahalanobis Distance. However, the fixed-threshold MSP detector achieved an OOD recall of only 2.89%, highlighting the challenges of reliable OOD detection.

The project demonstrates that combining classification, failure-risk monitoring, and complementary OOD detection mechanisms can provide additional information about model behaviour beyond conventional class predictions and confidence scores. The framework provides a foundation for further development of reliable and trustworthy machine-learning systems.