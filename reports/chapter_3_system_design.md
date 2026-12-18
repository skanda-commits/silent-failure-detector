# CHAPTER 3: SYSTEM ANALYSIS AND DESIGN

## 3.1 Introduction

This chapter describes the analysis and design of the proposed Silent Failure Detector. It explains the existing approach, proposed solution, system requirements, architecture, individual modules, and overall workflow.

The system is designed to improve image-classification reliability by combining a CNN classifier with a machine-learning-based watchdog and multiple Out-of-Distribution (OOD) detection mechanisms.

The architecture consists of two complementary monitoring components: Failure-Risk Assessment and OOD Detection. Their outputs are presented through an interactive Streamlit Dashboard.

## 3.2 Existing System

Traditional image-classification systems primarily focus on predicting the class of an input image.

A CNN receives an image, processes it through multiple layers, and produces a predicted class along with confidence scores.

However, conventional classification systems have several limitations:

1. They may produce incorrect predictions without explicitly warning the user.
2. High classification confidence does not guarantee prediction correctness.
3. They may encounter unfamiliar inputs that differ from the training distribution.
4. They generally do not provide a separate mechanism for estimating the risk of an incorrect prediction.
5. They may lack an integrated interface for displaying prediction reliability and OOD warnings.

These limitations motivate the development of an additional monitoring framework.

## 3.3 Proposed System

The proposed Silent Failure Detector combines image classification with two complementary monitoring components.

### 3.3.1 Failure-Risk Assessment

The first component estimates the risk that the CNN has produced an incorrect prediction.

Six monitoring signals are extracted from the CNN:

- Predictive entropy.
- Low confidence.
- MC dropout variance.
- Stochastic disagreement.
- Embedding distance.
- Mahalanobis distance.

These signals are supplied to an XGBoost Watchdog, which produces an Estimated Failure-Risk Score.

The score is compared with a predefined threshold to determine whether a failure-risk warning should be generated.

### 3.3.2 OOD Detection

The second component identifies inputs that may differ from the CIFAR-10 reference distribution.

It uses three detection mechanisms:

1. **Nearest-Neighbour Distance:** Measures the distance between the input CNN embedding and the nearest reference embedding.
2. **Mahalanobis Distance:** Measures how unusual the input embedding is relative to the fitted reference distribution.
3. **MSP Uncertainty:** Calculates uncertainty using one minus the maximum softmax probability.

Each detector has its own threshold. The three results are combined using logical OR to generate the Combined OOD Assessment.

### 3.3.3 Dashboard

The Streamlit Dashboard presents the output of the CNN and both monitoring components.

It displays:

- Predicted image class.
- CNN confidence.
- Estimated Failure-Risk Score.
- Failure-risk warning.
- Individual OOD detector scores.
- Combined OOD Assessment.
- Overall system assessment.

This allows users to examine classification results and potential reliability concerns in one interface.

## 3.4 System Requirements

### 3.4.1 Hardware Requirements

The project can be executed using a standard computer with the following recommended specifications:

| Component | Requirement |
|---|---|
| Processor | Intel Core i5 or equivalent |
| RAM | 8 GB or higher |
| Storage | 5 GB or more free space |
| GPU | Optional |
| Display | Standard monitor |
| Internet | Required for initial package and dataset downloads |

The implemented project was developed and executed using CPU-based processing.

### 3.4.2 Software Requirements

| Software | Purpose |
|---|---|
| Windows 10/11 | Operating system |
| Python 3.11 | Programming language |
| Visual Studio Code | Development environment |
| Jupyter Notebook | Model training and experimentation |
| PyTorch | CNN implementation |
| Torchvision | Dataset loading and image transformations |
| NumPy | Numerical operations |
| Scikit-learn | Distance calculations and statistical methods |
| XGBoost | Watchdog model |
| Joblib | Saving and loading model artifacts |
| Streamlit | Dashboard development |
| Matplotlib | Result visualization |

## 3.5 System Architecture

The proposed architecture consists of the following major stages:

### Stage 1: Input Image

The system receives an image uploaded by the user through the Streamlit Dashboard.

### Stage 2: Image Preprocessing

The image is resized and converted into a tensor. Normalization is applied using the CIFAR-10 dataset statistics.

The preprocessed image is then passed to the Base CNN Model.

### Stage 3: Base CNN Model

The CNN processes the image through convolutional, activation, pooling, and classification layers.

It generates classification logits and a feature embedding.

The logits are used to calculate the predicted class and softmax probabilities, while the embedding is used by the distance-based monitoring mechanisms.

### Stage 4: Feature Extraction and Monitoring Signals

Six monitoring signals are extracted from the CNN:

1. Predictive entropy.
2. Low confidence.
3. MC dropout variance.
4. Stochastic disagreement.
5. Embedding distance.
6. Mahalanobis distance.

These signals provide information about prediction behaviour and the input's feature representation.

### Stage 5: XGBoost Watchdog

The six monitoring signals are supplied to the trained XGBoost Watchdog.

The watchdog estimates the risk of an incorrect CNN prediction and generates an Estimated Failure-Risk Score.

The score is compared with the configured failure-risk threshold.

### Stage 6: OOD Detection

Three separate OOD detectors analyse the input:

- Nearest-Neighbour Distance uses CNN embeddings and a reference embedding index.
- Mahalanobis Distance uses CNN embeddings and fitted covariance statistics.
- MSP Uncertainty uses the CNN's softmax probabilities.

Each detector independently compares its score with its corresponding threshold.

### Stage 7: Combined OOD Assessment

The individual OOD detector results are combined using logical OR.

If any one of the three detectors raises an alert, the Combined OOD Assessment generates an OOD warning.

### Stage 8: Streamlit Dashboard

The dashboard displays the classification output, confidence, estimated failure risk, individual OOD results, and combined assessment.

The user can therefore examine the CNN prediction alongside the additional monitoring information.

**Insert the Canva architecture diagram here.**

Suggested figure caption:

*Figure 3.1: System Architecture of the Proposed Silent Failure Detector.*

## 3.6 Module Description

The system is divided into the following modules.

### 3.6.1 Data Loading and Preprocessing Module

This module loads the CIFAR-10 dataset and prepares images for model training and inference.

The preprocessing operations include:

- Image resizing where required.
- Conversion into PyTorch tensors.
- Normalization using CIFAR-10 mean and standard deviation values.

The module also supports the preparation of external images for dashboard testing.

### 3.6.2 CNN Classification Module

This module contains the trained SmallCNN architecture.

It performs image classification and generates feature embeddings.

The CNN consists of convolutional layers, ReLU activation functions, max-pooling operations, adaptive average pooling, dropout, and a fully connected classification layer.

### 3.6.3 Monitoring Signal Extraction Module

This module extracts six monitoring signals from the CNN.

| Signal | Purpose |
|---|---|
| Predictive entropy | Measures uncertainty in the predicted class distribution |
| Low confidence | Indicates a low maximum class probability |
| MC dropout variance | Measures variation across stochastic predictions |
| Stochastic disagreement | Measures disagreement between stochastic predictions |
| Embedding distance | Measures distance from the nearest reference embedding |
| Mahalanobis distance | Measures statistical deviation from the reference embedding distribution |

These signals form the input features for the XGBoost Watchdog.

### 3.6.4 XGBoost Watchdog Module

This module contains the trained XGBoost classification model.

It receives the six monitoring signals and estimates whether the CNN prediction is likely to be incorrect.

The resulting score is compared with the failure-risk threshold.

The watchdog provides an additional reliability assessment without replacing the original CNN classifier.

### 3.6.5 Nearest-Neighbour OOD Detection Module

This module compares the input embedding with reference embeddings extracted from CIFAR-10 training images.

A nearest-neighbour index is used to identify the closest reference embedding.

If the calculated distance exceeds the configured threshold, the detector generates an OOD alert.

### 3.6.6 Mahalanobis OOD Detection Module

This module uses fitted covariance statistics to calculate the Mahalanobis distance of an input embedding.

A higher distance indicates that the embedding is less consistent with the fitted reference distribution.

The result is compared with the configured Mahalanobis threshold to determine whether an alert should be generated.

### 3.6.7 MSP Uncertainty Detection Module

This module calculates softmax probabilities from the CNN's classification logits.

The MSP uncertainty score is calculated as:

**MSP Uncertainty = 1 − Maximum Softmax Probability**

The resulting score is compared with the configured MSP threshold.

A higher uncertainty score indicates a lower maximum class probability.

### 3.6.8 Streamlit Dashboard Module

This module provides the user interface for interacting with the Silent Failure Detector.

It accepts image uploads and displays the outputs generated by the classification and monitoring modules.

The dashboard presents the results in an accessible format so that users can identify potentially unreliable predictions and unusual inputs.

## 3.7 System Workflow

The overall workflow of the proposed system is as follows:

1. The user uploads an image through the Streamlit Dashboard.
2. The image is preprocessed and normalized.
3. The preprocessed image is passed to the Base CNN Model.
4. The CNN generates classification logits and an embedding representation.
5. The predicted class and confidence are calculated.
6. Six monitoring signals are extracted from the CNN.
7. The monitoring signals are passed to the XGBoost Watchdog.
8. The watchdog generates an Estimated Failure-Risk Score.
9. The Nearest-Neighbour detector calculates embedding distance.
10. The Mahalanobis detector calculates statistical embedding distance.
11. The MSP detector calculates uncertainty from the softmax probabilities.
12. Each OOD detector compares its score with its respective threshold.
13. The three OOD results are combined using logical OR.
14. The dashboard displays classification, failure-risk, and OOD assessment results.

The system therefore produces two separate monitoring outcomes:

- **Failure-Risk Assessment:** Estimates the risk of an incorrect CNN prediction.
- **Combined OOD Assessment:** Identifies inputs that may differ from the reference data distribution.

Both outcomes contribute to the overall system assessment.

## 3.8 Summary

This chapter presented the system analysis and design of the proposed Silent Failure Detector.

The architecture integrates a CNN image classifier, six monitoring signals, an XGBoost Watchdog, and three OOD detection mechanisms.

The system performs Failure-Risk Assessment and OOD Detection as separate but complementary monitoring functions.

The Streamlit Dashboard brings the outputs together to provide users with additional information about classification reliability and unusual input data.

The design described in this chapter forms the foundation for the implementation and experimental evaluation presented in the following chapters.