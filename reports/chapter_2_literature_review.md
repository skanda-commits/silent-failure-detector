# CHAPTER 2: LITERATURE REVIEW

## 2.1 Introduction

This chapter reviews existing research and techniques related to image classification, prediction uncertainty, machine-learning-based error detection, and Out-of-Distribution (OOD) detection.

Deep-learning models have achieved significant success in image-classification tasks. However, their predictions may be incorrect or unreliable, particularly when they encounter unfamiliar inputs. Researchers have therefore explored different methods to estimate uncertainty and identify inputs that differ from the training distribution.

This project builds upon these research developments by combining a CNN classifier, an XGBoost-based watchdog, and multiple OOD detection mechanisms into a unified monitoring framework.

## 2.2 Convolutional Neural Networks

Convolutional Neural Networks (CNNs) are a class of deep-learning models commonly used for image-processing and computer-vision applications.

LeCun et al. (1998) demonstrated the effectiveness of convolutional neural networks for visual recognition through their work on gradient-based learning applied to document recognition.

CNNs automatically learn spatial features from images through convolutional layers, activation functions, and pooling operations. These features are progressively transformed into representations that can be used for classification.

Krizhevsky (2009) introduced the CIFAR-10 dataset, which became a widely used benchmark for evaluating image-classification algorithms.

In this project, a CNN is trained using CIFAR-10 to classify images into ten predefined categories. The learned feature representation is also used by the monitoring system for extracting additional signals and calculating embedding-based distances.

## 2.3 Prediction Uncertainty in Deep Learning

Although deep-learning models can achieve good classification performance, their confidence scores do not always accurately represent prediction reliability.

A neural network generally produces class probabilities using a softmax function. The class with the highest probability is selected as the predicted class.

However, a high softmax probability does not necessarily guarantee that the prediction is correct or that the input belongs to the training distribution.

Hendrycks and Gimpel (2017) investigated the detection of misclassified and out-of-distribution examples using maximum softmax probability. Their research demonstrated that the maximum softmax probability can serve as a useful baseline for identifying potentially incorrect and unfamiliar inputs.

This research provides an important foundation for the MSP uncertainty detector implemented in the proposed system.

## 2.4 MC Dropout for Uncertainty Estimation

Gal and Ghahramani (2016) proposed interpreting dropout in neural networks as an approximate Bayesian inference technique.

Their research demonstrated that performing multiple stochastic forward passes with dropout enabled can provide information about model uncertainty.

This approach is commonly known as Monte Carlo Dropout (MC Dropout).

Instead of relying on a single prediction, the model performs several forward passes with different dropout configurations. The resulting predictions can be analysed to estimate variation in model outputs.

In this project, MC Dropout is used to calculate monitoring signals such as predictive variation and stochastic disagreement.

These signals provide additional information about the stability of the CNN's predictions and are supplied to the XGBoost Watchdog.

## 2.5 XGBoost for Classification and Error Prediction

XGBoost is a machine-learning algorithm based on gradient-boosted decision trees.

Chen and Guestrin (2016) introduced XGBoost as a scalable tree-boosting system designed to provide efficient and effective predictive performance.

The algorithm builds an ensemble of decision trees sequentially, where additional trees help improve the predictions made by the existing ensemble.

XGBoost supports classification and regression tasks and can model complex relationships between input features.

In the Silent Failure Detector, XGBoost is used as a watchdog rather than as the primary image classifier.

The watchdog receives six monitoring signals extracted from the CNN:

1. Predictive entropy.
2. Low confidence.
3. MC dropout variance.
4. Stochastic disagreement.
5. Embedding distance.
6. Mahalanobis distance.

Using these signals, the watchdog estimates the risk that the CNN prediction is incorrect.

This provides an additional monitoring mechanism that operates alongside the original classification model.

## 2.6 Out-of-Distribution Detection

Out-of-Distribution detection refers to identifying input samples that differ from the distribution represented by the training data.

A machine-learning model is generally trained using a specific dataset. However, during practical deployment, it may encounter unfamiliar images, different image conditions, or data from entirely different categories.

Such inputs may cause the classifier to produce unreliable predictions.

OOD detection techniques attempt to identify these inputs by analysing classification probabilities, feature representations, or statistical properties of the training data.

The proposed system uses three complementary OOD detection mechanisms to assess whether an input may differ from the CIFAR-10 training distribution.

## 2.7 Existing OOD Detection Techniques

### 2.7.1 Maximum Softmax Probability

Hendrycks and Gimpel (2017) proposed using the maximum softmax probability as a baseline for detecting misclassified and OOD examples.

The method assumes that unfamiliar or incorrectly classified examples may produce lower maximum softmax probabilities than correctly classified in-distribution examples.

In this project, MSP uncertainty is calculated as:

**MSP Uncertainty = 1 − Maximum Softmax Probability**

A higher uncertainty score indicates a lower maximum class probability.

The method is computationally inexpensive because it uses the output probabilities of the existing CNN.

However, neural networks can sometimes produce highly confident predictions for unfamiliar inputs. Therefore, MSP uncertainty is not sufficient as the only OOD detection mechanism.

### 2.7.2 Mahalanobis Distance

Lee et al. (2018) proposed a Mahalanobis-distance-based approach for detecting OOD samples using feature representations extracted from neural networks.

Their method models feature distributions using class-conditional Gaussian distributions and calculates distance-based confidence scores.

Mahalanobis distance considers both the difference between a sample and the reference mean and the covariance structure of the reference data.

In the proposed system, Mahalanobis distance is calculated using CNN embeddings and a fitted covariance-based reference model.

Inputs with unusually large Mahalanobis distances are treated as potentially different from the reference distribution.

### 2.7.3 Nearest-Neighbour Distance

Nearest-neighbour methods identify unusual samples by comparing their feature representations with stored reference examples.

Instead of relying only on classification probabilities, these methods examine the similarity between an input and previously observed data.

In this project, CNN embeddings are extracted from CIFAR-10 reference images. A nearest-neighbour index is constructed using these embeddings.

For a new input, the distance to its nearest reference embedding is calculated. A sufficiently large distance indicates that the input may have an unusual representation relative to the reference data.

This method provides a direct feature-space comparison and complements the probability-based MSP detector.

## 2.8 Research Gap

Existing research provides several methods for estimating prediction uncertainty and detecting out-of-distribution inputs.

However, these methods often focus on individual aspects of model reliability.

For example, maximum softmax probability uses classification probabilities, while Mahalanobis distance and nearest-neighbour methods analyse feature representations.

Similarly, MC Dropout provides information about prediction variation, but it does not independently guarantee that every incorrect or unfamiliar input will be identified.

The Silent Failure Detector addresses this problem by integrating multiple monitoring approaches into a single framework.

The proposed system combines:

- CNN-based image classification.
- Six monitoring signals extracted from the CNN.
- An XGBoost Watchdog for estimating classification error risk.
- Nearest-Neighbour Distance-based OOD detection.
- Mahalanobis Distance-based OOD detection.
- MSP uncertainty-based OOD detection.
- A Combined OOD Assessment.
- A Streamlit Dashboard for presenting monitoring results.

The main contribution is the integration of these complementary mechanisms into an accessible monitoring framework.

The project also evaluates the behaviour of the individual OOD detectors using CIFAR-100 as an additional dataset.

## 2.9 Summary

This chapter reviewed the research foundations behind the Silent Failure Detector.

CNNs provide the primary image-classification capability, while uncertainty-estimation techniques provide additional information about prediction behaviour.

MC Dropout supports the extraction of stochastic prediction signals, and XGBoost provides a machine-learning-based watchdog for estimating classification error risk.

The reviewed OOD detection methods demonstrate different ways of identifying unfamiliar inputs using softmax probabilities and feature-space distances.

These techniques form the theoretical foundation of the proposed Silent Failure Detector, which combines classification, failure-risk monitoring, and OOD detection within a single system.