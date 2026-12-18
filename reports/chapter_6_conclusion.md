# CHAPTER 6: CONCLUSION AND FUTURE SCOPE

## 6.1 Conclusion

The Silent Failure Detector was developed to improve the reliability of image-classification systems by monitoring potentially incorrect predictions and identifying unusual input data.

The proposed system combines a Convolutional Neural Network (CNN) classifier with an XGBoost-based watchdog and three Out-of-Distribution (OOD) detection mechanisms. The CNN performs image classification, while the watchdog analyses six monitoring signals to estimate the risk of an incorrect prediction.

The OOD detection component uses Nearest-Neighbour Distance, Mahalanobis Distance, and Maximum Softmax Probability (MSP) uncertainty to identify inputs that may differ from the CIFAR-10 training distribution. The results from these detectors are combined to generate an overall OOD assessment.

The CNN achieved a test accuracy of 68.00% on CIFAR-10. The illustrative dashboard experiments demonstrated that the watchdog could raise failure-risk warnings for selected inputs. The Toyota Corolla experiment also demonstrated that embedding-based detectors could flag an unusual external image even when the CNN produced a highly confident automobile prediction.

The CIFAR-100 evaluation showed that MSP uncertainty achieved better ranking performance than the two distance-based detectors, with an AUROC of 0.6809. However, the fixed-threshold detection recall remained low, highlighting the difficulty of reliable OOD detection.

A Streamlit-based dashboard was also implemented to present classification predictions, confidence scores, estimated failure risk, and OOD warnings in an accessible interface.

Overall, the project demonstrates a practical approach to combining classification, failure-risk monitoring, and OOD detection within a single framework. Although the current system has limitations, it provides a foundation for further research into more reliable image-classification systems.

## 6.2 Major Contributions

The major contributions of this project are:

1. **CNN-Based Image Classification:** Implemented a CNN model to classify images into the ten CIFAR-10 categories.

2. **Machine-Learning-Based Watchdog:** Developed an XGBoost watchdog that analyses six monitoring signals to estimate the risk of incorrect CNN predictions.

3. **Multiple OOD Detection Mechanisms:** Integrated Nearest-Neighbour Distance, Mahalanobis Distance, and MSP uncertainty to identify potentially unusual inputs.

4. **Combined OOD Assessment:** Implemented a logical OR-based mechanism that generates an OOD warning when at least one detector raises an alert.

5. **Interactive Monitoring Dashboard:** Developed a Streamlit application that presents classification results and monitoring assessments through a user-friendly interface.

## 6.3 Limitations of the Project

Despite demonstrating the feasibility of the proposed framework, the current implementation has several limitations:

1. **Classification Performance:** The CNN achieved 68.00% test accuracy, indicating that classification performance can be improved.

2. **Watchdog Generalization:** The watchdog was developed using signals extracted from CIFAR-10 test images. Its evaluation therefore does not represent a fully independent final test.

3. **Uncalibrated Risk Score:** The watchdog output is an estimated failure-risk score rather than a calibrated probability of classification error.

4. **OOD Detection Performance:** The distance-based detectors showed limited discrimination between CIFAR-10 and CIFAR-100. MSP performed better in ranking OOD examples, but its fixed-threshold recall remained low.

5. **Limited External Evaluation:** The quantitative OOD experiment used CIFAR-100. More diverse external datasets and real-world distribution shifts are needed to evaluate generalization.

6. **Limited Illustrative Testing:** The four manually tested dashboard images demonstrate selected system behaviours but are insufficient to establish overall statistical performance.

## 6.4 Future Scope

The project can be extended in several directions to improve classification accuracy, monitoring reliability, and practical usability.

**1. Improving CNN Architecture**

More advanced architectures, such as ResNet and EfficientNet, could be explored to improve classification accuracy and feature representation.

**2. Improving Watchdog Performance**

The watchdog could be trained using larger and more diverse datasets, including independently collected failure examples. Additional monitoring signals could also be investigated to improve its ability to identify incorrect predictions.

**3. Risk Score Calibration**

Calibration techniques could be applied to convert the watchdog's estimated scores into more meaningful probability estimates. This would require separate calibration data and independent evaluation.

**4. Advanced OOD Detection**

More advanced OOD detection techniques could be explored, including energy-based scoring, ensemble methods, and improved feature-space distance measures.

**5. Evaluation on Diverse Datasets**

The system could be evaluated using additional datasets containing different image categories, resolutions, lighting conditions, backgrounds, and real-world image variations. This would provide a more comprehensive assessment of its generalization capabilities.

**6. Improved Threshold Selection**

Thresholds could be selected using dedicated calibration datasets and evaluated on separate test datasets. This would help provide a more reliable estimate of false-positive and detection rates.

**7. Real-Time Monitoring**

The framework could be extended to monitor continuous image streams from cameras or other computer-vision applications, enabling ongoing reliability assessment.

**8. Deployment and Scalability**

The Streamlit application could be developed into a more scalable deployment system with model version tracking, monitoring logs, performance reports, and support for multiple classification models.

## 6.5 Final Remarks

The Silent Failure Detector highlights an important aspect of machine learning: producing a prediction is not the same as producing a reliable prediction.

By combining an image classifier with a machine-learning-based watchdog and multiple OOD detection mechanisms, the proposed framework provides additional information about the reliability of model outputs.

The project establishes a starting point for developing intelligent monitoring systems that can identify potentially unreliable predictions and unusual inputs. With improvements in model architecture, threshold calibration, independent evaluation, and OOD detection, the framework could be extended towards more robust and trustworthy machine-learning applications.