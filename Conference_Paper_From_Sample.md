# AI Based Pulmonary Disorder Detection, Explainability, and Triage Support Using Chest X-Ray Images and Patient Context

**C Nishanth Reddy**, **M Srujan**, **U Vamshi**  
Department of Information Technology  
MVSR Engineering College, Hyderabad, India

## Abstract

Pulmonary diseases such as COVID-19, viral pneumonia, and lung opacity require timely screening to support early clinical intervention. Chest X-ray imaging is widely used for preliminary diagnosis, but manual interpretation can be time-consuming and dependent on specialist availability. This paper presents an AI-based pulmonary disorder detection system that combines deep learning, explainable AI, and patient-context-aware triage assistance in a unified web application. The proposed system uses a DenseNet121-based transfer learning model to classify chest X-ray images into four categories: COVID-19, Lung Opacity, Viral Pneumonia, and Normal. A Flask-TensorFlow backend performs image preprocessing, irrelevant-image rejection, inference, and Grad-CAM heatmap generation, while a React frontend supports image upload, patient data entry, and interactive result visualization. The system further incorporates clinical context such as age, oxygen saturation, temperature, symptoms, smoking status, and comorbidities to produce triage-oriented suggestions and follow-up guidance. The implemented prototype demonstrates an accessible and explainable pulmonary screening workflow. The present work establishes the system design and implementation, while large-scale quantitative validation remains part of future work.

**Keywords:** pulmonary disorder detection, chest X-ray, DenseNet121, Grad-CAM, explainable AI, triage support, deep learning

## 1. Introduction

Pulmonary disorders continue to be a major healthcare concern because delayed diagnosis can lead to serious complications and increased clinical burden. Chest X-ray imaging is one of the most common and cost-effective tools for assessing lung conditions. However, traditional diagnosis relies on expert radiological interpretation, which may not always be immediately available in crowded hospitals, rural clinics, or emergency screening settings.

Artificial intelligence, particularly deep learning, has shown strong potential in automating medical image analysis. Convolutional neural networks can learn disease-specific features from chest X-rays and support rapid preliminary assessment. At the same time, clinical adoption requires trust, transparency, and contextual relevance. A useful decision-support system should not only provide predictions, but also explain its outputs and consider basic patient information when presenting risk cues.

This work presents an AI-based pulmonary disorder detection system developed as an integrated frontend-backend application. The system combines DenseNet121-based classification, irrelevant-image detection, Grad-CAM explainability, and patient-aware triage support to form an end-to-end prototype for preliminary pulmonary screening.

## 2. Problem Statement

The increasing number of pulmonary disease cases creates a need for fast and reliable chest X-ray analysis. Manual screening is effective but often time-intensive and susceptible to workload pressure and interpretation variability. Most conventional solutions also lack built-in explainability, automatic invalid-input rejection, and integrated patient-aware triage support. Therefore, there is a need for an intelligent and practical system that can automatically analyze chest X-ray images, classify major pulmonary abnormalities, provide interpretable results, and support better decision-making with basic patient context.

## 3. Objectives

The main objectives of the proposed system are:

1. To develop an AI-based pulmonary screening system using chest X-ray images.
2. To classify images into COVID-19, Lung Opacity, Viral Pneumonia, and Normal categories.
3. To improve prediction transparency through Grad-CAM heatmaps.
4. To reject irrelevant or non-X-ray image uploads before inference.
5. To use patient details to generate triage-oriented support and follow-up suggestions.
6. To provide a user-friendly web interface through frontend-backend integration.
7. To support retraining on custom medical image datasets.

## 4. Proposed System

The proposed system is a web-based healthcare support application that assists in pulmonary disorder screening from chest X-ray images. It consists of a React frontend and a Flask-TensorFlow backend. The frontend allows users to upload X-ray images, enter patient information, and view prediction results. The backend loads the trained model, validates the uploaded image, performs inference, generates explainability overlays, and returns structured findings.

The system also extends beyond image classification by combining model outputs with patient details such as:

- age,
- sex,
- oxygen saturation,
- temperature,
- smoking status,
- symptoms, and
- comorbidities.

This information is processed to derive triage levels and practical follow-up suggestions, making the output more clinically meaningful for preliminary support.

## 5. System Architecture

The architecture follows a modular client-server model with three major components:

### 5.1 Frontend Module

The frontend is built using React and Vite. It provides:

- image upload and preview,
- patient data collection,
- result display with confidence indicators,
- Grad-CAM visualization,
- local case-history support, and
- interactive user workflow for analysis.

### 5.2 Backend Module

The backend is implemented using Flask and TensorFlow. It is responsible for:

- model loading,
- image preprocessing,
- irrelevant-image detection,
- disease prediction,
- Grad-CAM generation,
- JSON response creation, and
- patient-context-aware triage and advice logic.

### 5.3 Deep Learning Module

The core classification engine uses DenseNet121 transfer learning with a custom classification head. The model is trained to distinguish four classes: COVID-19, Lung Opacity, Normal, and Viral Pneumonia.

## 6. Methodology

### 6.1 Dataset Preparation

The model training pipeline expects the dataset to be arranged in class-specific folders. Images are loaded through TensorFlow utilities with a configurable train-validation split.

### 6.2 Preprocessing and Augmentation

Input images are resized to the required model resolution and normalized before being passed to the network. During training, augmentation techniques such as random flipping, rotation, zoom, and contrast variation are applied to improve generalization.

### 6.3 Model Development

DenseNet121 pretrained on ImageNet is used as the backbone model. In the first phase, the pretrained convolutional base is frozen and only the classification head is trained. In the second phase, selected deeper layers are unfrozen and fine-tuned using a lower learning rate. This staged strategy helps adapt pretrained features to pulmonary imaging while maintaining stable convergence.

### 6.4 Class Imbalance Handling

The system computes class weights from dataset distribution and supplies them during training to reduce bias toward majority categories.

### 6.5 Inference Workflow

During prediction:

1. the uploaded image is received by the backend,
2. the image is converted to RGB,
3. handcrafted validation features are extracted,
4. irrelevant images are filtered out,
5. valid images are resized and normalized,
6. the model predicts class probabilities, and
7. the response is returned with findings and confidence values.

### 6.6 Explainability

Grad-CAM is used to visualize the important image regions responsible for the model’s predicted class. The heatmap is overlaid on the original image and returned to the frontend for direct display.

### 6.7 Triage Support

The system incorporates patient context to calculate a rule-based risk score. Factors such as low oxygen saturation, fever, respiratory symptoms, age, comorbidities, and smoking history contribute to triage levels such as Low, Moderate, High, and Critical. Based on the combined image and context interpretation, the system generates supportive follow-up guidance.

## 7. Technology Stack

The implementation uses the following technologies:

- **Frontend:** React, Vite, JavaScript, HTML, CSS
- **Backend:** Python, Flask, Flask-CORS
- **Deep Learning:** TensorFlow, Keras, DenseNet121
- **Image Processing:** NumPy, Pillow, Matplotlib
- **Development Environment:** VS Code, Node.js, Python virtual environment

This stack was selected because it supports rapid development, modular integration, and straightforward deployment for an AI-enabled web application.

## 8. Results and Discussion

The developed system successfully demonstrates the complete workflow of pulmonary image screening through a web interface. The application can upload chest X-ray images, classify them into one of four target classes, visualize Grad-CAM overlays, reject invalid images, and provide patient-aware triage guidance.

From an implementation perspective, the project confirms that explainable classification and rule-based contextual support can be integrated in a lightweight and accessible architecture. The frontend improves usability, while the backend centralizes model inference and clinical-support logic.

At the same time, the current project materials do not provide a detailed benchmark section with performance metrics such as accuracy, precision, recall, F1-score, AUC, confusion matrix, or external validation experiments. Therefore, the present paper should be interpreted as a strong systems-and-methodology paper for an academic project, rather than a fully validated clinical research study.

## 9. Advantages

The proposed system offers the following advantages:

- faster preliminary chest X-ray screening,
- explainable predictions through Grad-CAM,
- rejection of irrelevant or invalid uploaded images,
- integration of patient context with model output,
- retraining support for future datasets,
- modular web deployment, and
- usefulness for educational and prototype healthcare applications.

## 10. Limitations

The current implementation has several limitations:

- it is not a replacement for radiologists or clinicians,
- the triage and guidance module is rule-based and not a validated prescription engine,
- evaluation metrics are not comprehensively documented in the available artifacts,
- the system is limited to four pulmonary classes,
- dataset diversity and external generalization are not fully established, and
- prospective real-world clinical validation has not yet been performed.

## 11. Future Scope

Future improvements may include:

1. expanding the number of detectable pulmonary conditions,
2. benchmarking against other deep learning architectures,
3. adding confusion matrices and full evaluation metrics,
4. incorporating uncertainty estimation,
5. integrating with hospital information systems and EHR workflows,
6. adding CT image support,
7. validating recommendation logic with domain experts, and
8. deploying the application on cloud and mobile platforms for wider access.

## 12. Conclusion

This paper presented an AI-based pulmonary disorder detection system that combines chest X-ray classification, explainable AI, irrelevant-image filtering, and patient-context-aware triage support in a single web application. The project shows how DenseNet121-based medical image analysis can be integrated with React and Flask to create an effective proof-of-concept decision-support platform. The system demonstrates clear academic and practical value for preliminary pulmonary screening, while future work should focus on rigorous experimental validation and broader clinical applicability.

## References

1. TensorFlow Documentation. Available: https://www.tensorflow.org/
2. Flask Documentation. Available: https://flask.palletsprojects.com/
3. React Documentation. Available: https://react.dev/
4. P. Rajpurkar et al., “Deep Learning for Chest Radiograph Diagnosis: A Retrospective Comparison of the CheXNeXt Algorithm to Practicing Radiologists.”
5. R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.”
6. G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, “Densely Connected Convolutional Networks,” CVPR 2017.
