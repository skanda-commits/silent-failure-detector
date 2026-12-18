# CHAPTER 4: IMPLEMENTATION AND METHODOLOGY

## 4.1 Introduction

This chapter describes the implementation and methodology of the proposed Silent Failure Detector. It explains the datasets, development environment, CNN architecture, monitoring signal extraction, XGBoost Watchdog, OOD detection mechanisms, threshold calibration, and dashboard implementation.

The system was implemented using Python and several machine-learning libraries, including PyTorch, Scikit-learn, and XGBoost.

The implementation consists of two main monitoring components:

1. Failure-Risk Assessment using an XGBoost Watchdog.
2. OOD Detection using Nearest-Neighbour Distance, Mahalanobis Distance, and MSP Uncertainty.

The outputs of these components are presented through a Streamlit Dashboard.

## 4.2 Development Environment

The project was developed using the following software and technologies:

| Technology | Application |
|---|---|
| Python 3.11 | Main programming language |
| Visual Studio Code | Code development |
| Jupyter Notebook | Model training and experimentation |
| PyTorch | CNN implementation |
| Torchvision | Dataset loading and image transformations |
| NumPy | Numerical computations |
| Scikit-learn | Nearest-neighbour search and covariance estimation |
| XGBoost | Failure-risk watchdog |
| Joblib | Saving and loading trained artifacts |
| Matplotlib | Generating experimental plots |
| Streamlit | Interactive dashboard |

The project was developed and executed using CPU-based processing.

## 4.3 Dataset Description

### 4.3.1 CIFAR-10 Dataset

CIFAR-10 was used to train and evaluate the CNN classifier.

The dataset contains 60,000 colour images of size 32 × 32 pixels, divided into ten categories.

The dataset consists of:

- 50,000 training images.
- 10,000 test images.
- 10 image categories.

For model development, the 50,000 training images were divided into:

- 45,000 training images.
- 5,000 validation images.

The validation split was generated using a fixed random seed to ensure reproducibility.

The CNN was trained using the 45,000 training images, while the 5,000 validation images were used for validation.

The separate 10,000-image CIFAR-10 test dataset was used to evaluate the trained CNN.

### 4.3.2 CIFAR-100 Dataset

CIFAR-100 was used as an additional dataset for quantitative OOD evaluation.

It contains 60,000 colour images divided into 100 fine-grained categories.

The test set contains 10,000 images.

For the OOD experiment:

- CIFAR-10 test images were treated as in-distribution samples.
- CIFAR-100 test images were treated as OOD samples.

This experiment was used to compare the ability of the three OOD detection mechanisms to distinguish CIFAR-100 examples from CIFAR-10 examples.

## 4.4 Image Preprocessing

Image preprocessing is performed before images are passed to the CNN.

The preprocessing pipeline includes:

1. Loading the image.
2. Resizing the image to the required dimensions.
3. Converting the image into a PyTorch tensor.
4. Normalizing the image using CIFAR-10 dataset statistics.

The normalization parameters are:

| Channel | Mean | Standard Deviation |
|---|---:|---:|
| Red | 0.4914 | 0.2470 |
| Green | 0.4822 | 0.2435 |
| Blue | 0.4465 | 0.2616 |

Normalization helps maintain consistency between the input images and the data used during model training.

## 4.5 CNN Model Implementation

A Small Convolutional Neural Network was implemented using PyTorch.

The CNN acts as the primary image classifier and generates both classification outputs and feature embeddings.

The architecture consists of the following layers:

| Layer | Configuration |
|---|---|
| Input | 3-channel RGB image |
| Convolutional Layer 1 | 3 × 3 kernel, 32 filters |
| Activation | ReLU |
| Max Pooling | 2 × 2 |
| Convolutional Layer 2 | 3 × 3 kernel, 64 filters |
| Activation | ReLU |
| Max Pooling | 2 × 2 |
| Convolutional Layer 3 | 3 × 3 kernel, 128 filters |
| Activation | ReLU |
| Adaptive Average Pooling | 1 × 1 |
| Dropout | 0.35 |
| Fully Connected Layer | 128 input features, 10 output classes |

The CNN processes the input image through convolutional and pooling layers to extract useful visual features.

The extracted features are passed through dropout and a fully connected layer to generate classification logits.

Softmax is applied to the logits to obtain class probabilities.

The class with the highest probability is selected as the predicted class.

The CNN also provides a 128-dimensional feature representation that is used by the distance-based monitoring mechanisms.

### 4.5.1 Model Training

The CNN was trained using the CIFAR-10 training split.

The training configuration included:

- Training samples: 45,000.
- Validation samples: 5,000.
- Number of epochs: 10.
- Number of output classes: 10.

After training, the model checkpoint was saved as:

`artifacts/base_model.pt`

The trained model achieved 67.74% validation accuracy and 68.00% test accuracy.

## 4.6 Monitoring Signal Extraction

The monitoring signal extraction module calculates six signals from the CNN.

These signals provide additional information about prediction uncertainty and feature-space behaviour.

### 4.6.1 Predictive Entropy

Predictive entropy measures uncertainty in the CNN's predicted class distribution.

It is calculated as:

**H(p) = −Σ pᵢ log(pᵢ)**

Where:

- pᵢ represents the predicted probability of class i.
- H(p) represents predictive entropy.

Higher entropy indicates that the predicted probabilities are more distributed across multiple classes.

### 4.6.2 Low Confidence

Low confidence is calculated using the maximum softmax probability.

**Low Confidence = 1 − Maximum Softmax Probability**

A higher value indicates that the CNN has assigned a lower probability to its most likely class.

### 4.6.3 MC Dropout Variance

Monte Carlo Dropout is used to examine prediction variation across multiple stochastic forward passes.

Dropout is enabled during repeated inference passes so that different network units are randomly deactivated.

The resulting predictions are analysed to calculate the variance in model outputs.

In this implementation, eight stochastic forward passes are used.

Higher variance indicates greater variation across the predictions.

### 4.6.4 Stochastic Disagreement

Stochastic disagreement measures differences between predictions generated through repeated dropout-enabled forward passes.

It provides additional information about the consistency of the CNN's predictions.

Greater disagreement indicates that the predicted outputs are less consistent across stochastic passes.

### 4.6.5 Embedding Distance

Embedding distance measures the similarity between an input image and reference images in the CNN feature space.

The CNN generates embeddings for reference images, and a Nearest-Neighbour index is constructed using these representations.

The Euclidean distance between a new input embedding and its nearest reference embedding is calculated.

A larger distance indicates that the input representation is less similar to the stored reference embeddings.

### 4.6.6 Mahalanobis Distance

Mahalanobis distance measures how far an embedding is from the reference distribution while considering the covariance structure of the reference features.

It is calculated using:

**D(x) = √[(x − μ)ᵀ Σ⁻¹ (x − μ)]**

Where:

- x represents the input embedding.
- μ represents the reference mean.
- Σ⁻¹ represents the estimated inverse covariance matrix.

The Ledoit-Wolf covariance estimator from Scikit-learn is used to estimate the reference covariance statistics.

A higher Mahalanobis distance indicates a greater deviation from the fitted reference distribution.

## 4.7 XGBoost Watchdog Implementation

The XGBoost Watchdog is developed to estimate the risk of incorrect CNN predictions.

It receives the six monitoring signals as input features.

The watchdog is trained as a binary classification model:

- Class 0: Correct CNN prediction.
- Class 1: Incorrect CNN prediction.

### 4.7.1 Training Data Preparation

A subset of 2,500 CIFAR-10 test images was selected for watchdog development.

These images were divided into training and validation subsets using a 70:30 split and a fixed random seed.

For each selected image:

1. The CNN generates a prediction.
2. The predicted class is compared with the ground-truth label.
3. Six monitoring signals are extracted.
4. A binary label is assigned based on whether the CNN prediction is correct.

The extracted monitoring signals form the watchdog input features.

**Important methodological note:** The watchdog development used CIFAR-10 test images. Therefore, the watchdog validation results should not be interpreted as independent final test performance.

### 4.7.2 XGBoost Configuration

The following configuration was used:

| Parameter | Value |
|---|---:|
| Number of estimators | 250 |
| Maximum tree depth | 4 |
| Learning rate | 0.04 |
| Subsample | 0.85 |
| Column sample by tree | 0.90 |
| Evaluation metric | Log loss |
| Random state | 7 |
| Number of CPU threads | 4 |

The trained watchdog was saved as:

`artifacts/watchdog.joblib`

### 4.7.3 Failure-Risk Threshold

The watchdog generates a score representing the estimated risk of an incorrect CNN prediction.

A decision threshold was selected by optimizing the F2-score on the watchdog validation data.

The selected threshold was:

**Failure-Risk Threshold = 0.0986**

If the watchdog score is greater than or equal to this threshold, the system generates a failure-risk warning.

The watchdog score is an estimated model score and is not a calibrated probability of classification error.

## 4.8 OOD Detection Implementation

Three OOD detection mechanisms were implemented independently.

### 4.8.1 Nearest-Neighbour Distance Detector

The Nearest-Neighbour detector compares an input embedding with stored reference embeddings.

The reference index was constructed using 10,000 CIFAR-10 training images.

The distance to the nearest reference embedding is calculated using Euclidean distance.

The detector uses the following threshold:

**Nearest-Neighbour Threshold = 3.77415**

If the calculated distance exceeds the threshold, an OOD warning is generated.

### 4.8.2 Mahalanobis Distance Detector

The Mahalanobis detector calculates the statistical distance between an input embedding and the fitted reference distribution.

The Ledoit-Wolf estimator is used to obtain the reference mean and precision matrix.

The detector uses the following threshold:

**Mahalanobis Threshold = 17.27037**

If the calculated distance exceeds the threshold, an OOD warning is generated.

### 4.8.3 MSP Uncertainty Detector

The MSP detector uses the softmax probabilities generated by the CNN.

The uncertainty score is calculated as:

**MSP Uncertainty = 1 − Maximum Softmax Probability**

The detector uses the following threshold:

**MSP Threshold = 0.7765**

If the uncertainty score exceeds the threshold, an OOD warning is generated.

Unlike the distance-based detectors, MSP uncertainty is calculated directly from the CNN's classification output.

## 4.9 Threshold Calibration

The OOD thresholds were calibrated using clean CIFAR-10 validation images.

The 5,000 validation images were processed through the CNN, and the corresponding OOD scores were calculated.

The 99th percentile of the validation scores was selected as the threshold for each detector.

The resulting thresholds were:

| Detector | Calibration Method | Threshold |
|---|---|---:|
| Nearest-Neighbour Distance | 99th percentile | 3.77415 |
| Mahalanobis Distance | 99th percentile | 17.27037 |
| MSP Uncertainty | 99th percentile | 0.7765 |

This calibration strategy aims to limit alerts on clean validation data.

However, the thresholds are not guaranteed to provide the same false-positive rate on every future dataset or distribution.

The calibrated thresholds were saved in:

`artifacts/thresholds.json`

## 4.10 Combined OOD Assessment

The system combines the outputs of the three individual OOD detectors using logical OR.

The combined assessment follows this rule:

**Combined OOD Alert = NN Alert OR Mahalanobis Alert OR MSP Alert**

This means that if any one of the three detectors identifies an input as unusual, the system generates a Combined OOD Warning.

The purpose of this approach is to combine different forms of evidence:

- Nearest-Neighbour Distance analyses local feature-space similarity.
- Mahalanobis Distance analyses statistical feature-space deviation.
- MSP Uncertainty analyses classification confidence.

The combined assessment is separate from the XGBoost Watchdog's Failure-Risk Assessment.

## 4.11 CIFAR-100 OOD Evaluation Methodology

A separate experiment was conducted to compare the OOD detection performance of the three mechanisms.

The evaluation used:

- 10,000 CIFAR-10 test images as in-distribution samples.
- 10,000 CIFAR-100 test images as OOD samples.

The three detectors generated scores for both datasets.

Their performance was evaluated using:

### AUROC

Area Under the Receiver Operating Characteristic Curve measures the ability of a detector to rank OOD samples above in-distribution samples.

A higher AUROC generally indicates better ranking performance.

### Average Precision

Average Precision summarizes precision-recall performance across different score thresholds.

It is useful for evaluating how well the detector ranks positive OOD examples.

### False-Positive Rate

False-positive rate measures the proportion of in-distribution examples incorrectly identified as OOD.

### OOD Recall

OOD recall measures the proportion of actual OOD examples correctly identified by the detector.

These metrics provide different perspectives on OOD detection performance.

## 4.12 Streamlit Dashboard Implementation

A Streamlit-based dashboard was developed to provide an interactive interface for the Silent Failure Detector.

The dashboard loads the trained CNN, XGBoost Watchdog, reference embedding index, Mahalanobis statistics, and calibrated thresholds.

The user can upload an image for analysis.

The dashboard then performs the following operations:

1. Preprocesses the uploaded image.
2. Generates a CNN prediction.
3. Calculates classification confidence.
4. Extracts monitoring signals.
5. Generates an Estimated Failure-Risk Score.
6. Calculates Nearest-Neighbour Distance.
7. Calculates Mahalanobis Distance.
8. Calculates MSP Uncertainty.
9. Generates the Combined OOD Assessment.
10. Displays the overall system assessment.

The dashboard provides separate results for classification, failure-risk monitoring, and OOD detection.

This separation helps users understand whether an alert is related to a potentially incorrect prediction or an unusual input representation.

## 4.13 Summary

This chapter described the implementation and methodology of the Silent Failure Detector.

The CNN was trained using CIFAR-10 and used as the primary image classifier.

Six monitoring signals were extracted and supplied to an XGBoost Watchdog to estimate the risk of incorrect predictions.

Three OOD detection mechanisms were implemented using Nearest-Neighbour Distance, Mahalanobis Distance, and MSP Uncertainty.

The OOD thresholds were calibrated using clean CIFAR-10 validation examples, and the individual detector outputs were combined using logical OR.

Finally, a Streamlit Dashboard was developed to present classification predictions and monitoring assessments.

The implementation described in this chapter forms the basis for the experimental results discussed in Chapter 5.