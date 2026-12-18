# CHAPTER 1: INTRODUCTION

## 1.1 Background

Machine Learning (ML) and Deep Learning (DL) have become important technologies in modern applications such as image recognition, medical imaging, autonomous systems, surveillance, and industrial automation.

Convolutional Neural Networks (CNNs) are widely used for image-classification tasks because they can automatically learn useful features from images and classify them into predefined categories.

However, a major challenge with deep-learning models is that they can produce incorrect predictions with high confidence. A model may also encounter input data that differs significantly from the data used during training. In such situations, the model may behave unpredictably without providing a clear indication that its prediction may be unreliable.

Traditional classification systems generally focus on producing the most likely class label. They do not necessarily provide an additional mechanism to assess whether the prediction should be trusted.

This creates a need for intelligent monitoring mechanisms that can identify potentially incorrect predictions and detect unusual inputs.

The Silent Failure Detector addresses this problem by combining image classification with additional reliability-monitoring techniques.

## 1.2 Problem Statement

Deep-learning image classifiers can silently produce incorrect predictions without explicitly indicating that their outputs may be unreliable.

This problem becomes more challenging when a model receives unfamiliar images or inputs that differ from its training distribution.

A conventional CNN classifier provides a predicted class and confidence score, but confidence alone may not reliably indicate whether a prediction is correct or whether an input belongs to the training distribution.

Therefore, the problem addressed in this project is:

**To develop a monitoring framework that identifies potentially incorrect image-classification predictions and detects unusual input data by analysing multiple monitoring signals and complementary OOD detection mechanisms.**

## 1.3 Motivation

The motivation behind this project is the need to improve trust and reliability in machine-learning-based classification systems.

A classifier should not only produce predictions but should also provide additional information about the reliability of those predictions.

For example, an image classifier may confidently identify an unfamiliar image as one of its known categories. Without additional monitoring, users may incorrectly assume that the prediction is reliable.

This project explores how multiple monitoring signals can be used to identify potentially unreliable predictions and how different OOD detection techniques can identify unusual inputs.

The goal is to create a system that provides more information than a conventional image classifier.

## 1.4 Objectives

The main objectives of the Silent Failure Detector are:

1. To develop a CNN-based image-classification model using the CIFAR-10 dataset.
2. To extract multiple monitoring signals from the CNN to analyse prediction behaviour.
3. To develop an XGBoost-based watchdog that estimates the risk of incorrect predictions.
4. To implement Nearest-Neighbour Distance-based OOD detection using CNN embeddings.
5. To implement Mahalanobis Distance-based OOD detection.
6. To implement Maximum Softmax Probability (MSP) uncertainty-based OOD detection.
7. To combine the OOD detector outputs into an overall OOD assessment.
8. To develop an interactive Streamlit dashboard for displaying predictions and monitoring results.

## 1.5 Scope of the Project

The project focuses on image-classification reliability monitoring using deep learning and machine-learning techniques.

The implementation uses CIFAR-10 to train and evaluate the CNN classifier. An XGBoost-based watchdog is developed to estimate the risk of incorrect predictions using six monitoring signals.

Three OOD detection mechanisms are implemented to identify inputs that may differ from the CIFAR-10 training distribution.

CIFAR-100 is used as an additional dataset for quantitative OOD evaluation. A small number of external images are also used for illustrative dashboard testing.

The project includes an interactive Streamlit application that displays classification predictions, confidence scores, estimated failure risk, and OOD warnings.

The current implementation is limited to image classification and does not establish reliability for all possible real-world image distributions or applications.

## 1.6 Proposed Solution

The proposed Silent Failure Detector consists of two complementary monitoring components built around a CNN image classifier.

First, an input image is preprocessed and passed to the Base CNN Model. The CNN produces classification logits, a predicted class, and an embedding representation.

The first monitoring component is the Failure-Risk Assessment system. Six monitoring signals are extracted from the CNN and supplied to an XGBoost Watchdog. The watchdog produces an Estimated Failure-Risk Score, which is compared with a predefined threshold to determine whether a failure-risk warning should be generated.

The second component is the OOD Detection system. It uses three separate mechanisms:

- Nearest-Neighbour Distance, which measures the distance between the input embedding and reference embeddings.
- Mahalanobis Distance, which measures how unusual the input embedding is relative to the reference distribution.
- MSP Uncertainty, which measures uncertainty using the maximum softmax probability.

The three detector results are combined using logical OR to generate a Combined OOD Assessment.

Finally, the Streamlit Dashboard displays the CNN prediction, confidence, Estimated Failure-Risk Score, individual OOD detector results, and overall assessment.

## 1.7 Organization of the Report

This report is organized into the following chapters:

- **Chapter 1 – Introduction:** Presents the background, problem statement, motivation, objectives, scope, and proposed solution.
- **Chapter 2 – Literature Review:** Discusses existing research and techniques related to image classification, prediction reliability, watchdog systems, and OOD detection.
- **Chapter 3 – System Analysis and Design:** Explains the system architecture, design, components, and workflow.
- **Chapter 4 – Implementation and Methodology:** Describes the datasets, model development, monitoring signals, algorithms, and implementation details.
- **Chapter 5 – Results and Discussion:** Presents the experimental results, performance evaluation, observations, and limitations.
- **Chapter 6 – Conclusion and Future Scope:** Summarizes the project contributions and discusses possible improvements and future extensions.