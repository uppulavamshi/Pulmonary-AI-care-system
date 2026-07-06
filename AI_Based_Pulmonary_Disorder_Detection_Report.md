# AI Based Pulmonary Disorder Detection, Precaution, and Prescription Using Patient and Imaging Data

## Project Report

A Project Report submitted in partial fulfillment of the academic requirements for the award of the Degree of

**BACHELOR OF ENGINEERING**

in

**INFORMATION TECHNOLOGY**

by

| Name | Roll Number |
|---|---|
| C Nishanth Reddy | 2451-22-737-088 |
| M Srujan | 2451-22-737-098 |
| U Vamshi | 2451-22-737-313 |

Under the Guidance of

**S. CH. Vijaya Bhaskar**  
**Sr. Assistant Professor & AHOD, ITD**

Department of Information Technology  
**MVSR ENGINEERING COLLEGE**  
(An Autonomous Institution)  
Affiliated to Osmania University & Recognized by AICTE  
Nadergul, Hyderabad - 501510  
AY: 2025-26

---

## Certificate

This is to certify that the project report entitled **"AI Based Pulmonary Disorder Detection, Precaution, and Prescription Using Patient and Imaging Data"** is a bonafide work carried out by **C Nishanth Reddy (2451-22-737-088), M Srujan (2451-22-737-098), and U Vamshi (2451-22-737-313)** in partial fulfillment of the requirements for the award of the degree of **Bachelor of Engineering in Information Technology** from **MVSR Engineering College** during the academic year **2025-26**, under my guidance and supervision.

**Guide**  
S. CH. Vijaya Bhaskar  
Sr. Assistant Professor & AHOD, ITD

**Head of the Department**  
Department of Information Technology  
MVSR Engineering College

---

## Declaration

We hereby declare that the project work entitled **"AI Based Pulmonary Disorder Detection, Precaution, and Prescription Using Patient and Imaging Data"** submitted by us is an original work carried out under the guidance of **S. CH. Vijaya Bhaskar**, Sr. Assistant Professor & AHOD, ITD, Department of Information Technology, MVSR Engineering College. This report has not been submitted earlier, either in full or in part, for the award of any degree or diploma in any institution.

**Students**

- C Nishanth Reddy - 2451-22-737-088
- M Srujan - 2451-22-737-098
- U Vamshi - 2451-22-737-313

---

## Acknowledgement

We express our sincere gratitude to **S. CH. Vijaya Bhaskar**, Sr. Assistant Professor & AHOD, Department of Information Technology, MVSR Engineering College, for his valuable guidance, encouragement, and continuous support throughout the development of this project. We also thank the faculty members of the Information Technology Department for their suggestions and technical support. We are grateful to our institution, **MVSR Engineering College**, for providing the necessary environment and facilities to complete this work successfully. Finally, we thank our family members and friends for their motivation and encouragement during the course of this project.

---

## Abstract

The AI Based Pulmonary Disorder Detection, Precaution, and Prescription Using Patient and Imaging Data system is an intelligent healthcare application developed to assist in the early identification of pulmonary diseases from chest X-ray images. The system uses deep learning, specifically a DenseNet121-based classification model, to analyze X-ray images and classify them into categories such as COVID-19, Lung Opacity, Viral Pneumonia, and Normal. A React-based frontend and a Flask-TensorFlow backend are integrated to provide a smooth workflow for image upload, prediction, and result visualization. The system also generates Grad-CAM heatmaps to improve interpretability by highlighting the image regions influencing the prediction. In addition, it supports patient-context-aware triage insights, precautionary suggestions, and basic prescription-oriented guidance to make the output more clinically meaningful. The model can also be retrained on custom datasets, making the proposed solution adaptable and useful for future medical imaging applications.

---

## Keywords

- Artificial Intelligence
- Deep Learning
- Pulmonary Disease Detection
- Chest X-ray Analysis
- DenseNet121
- Grad-CAM

---

## Table of Contents

1. Introduction
2. Problem Statement
3. Objectives
4. Existing System
5. Proposed System
6. System Requirements
7. System Architecture
8. Modules Description
9. Methodology
10. Results and Discussion
11. Advantages
12. Applications
13. Future Scope
14. Conclusion
15. References

---

## 1. Introduction

Pulmonary diseases such as COVID-19, viral pneumonia, and lung opacity affect a large number of people and require timely diagnosis for effective treatment. Chest X-ray imaging is one of the most widely used methods for preliminary assessment of lung conditions. However, manual interpretation of X-rays depends heavily on the expertise and availability of radiologists, which can lead to delays in diagnosis, especially in busy hospitals or low-resource settings. To address this issue, this project presents an AI-based pulmonary disorder detection system that uses deep learning to analyze chest X-ray images and produce fast, accurate, and explainable predictions. The system also incorporates patient-related details to generate precautionary and prescription-oriented support, making it more useful for practical healthcare assistance.

## 2. Problem Statement

The growing number of pulmonary disease cases has created a need for faster and more reliable diagnosis from chest X-ray images. Traditional diagnosis depends on manual interpretation, which can be time-consuming and may vary between specialists. There is a need for an intelligent system that can automatically detect major pulmonary disorders, provide interpretable results, and support timely medical decision-making.

## 3. Objectives

1. To develop an AI-based system for analyzing chest X-ray images.
2. To detect pulmonary diseases such as COVID-19, viral pneumonia, and lung opacity.
3. To classify X-ray images into normal and abnormal categories accurately.
4. To provide visual explanations of predictions using Grad-CAM.
5. To support faster and more informed clinical decision-making.
6. To reduce the manual workload of radiologists and healthcare professionals.
7. To enable retraining of the model using custom medical image datasets.

## 4. Existing System

In the existing system, pulmonary diseases are generally identified through manual examination of chest X-rays by radiologists and physicians. Although this method is clinically standard, it requires expert knowledge, consumes time, and may be affected by human error or workload. Traditional systems also provide limited automation and do not usually include explainable AI support, automatic triage, or integrated digital recommendations. As a result, there is a need for a more efficient and intelligent diagnostic support solution.

## 5. Proposed System

The proposed system is an AI-powered pulmonary disease detection platform that analyzes chest X-ray images to identify conditions such as COVID-19, viral pneumonia, lung opacity, and normal cases. It uses a DenseNet121-based deep learning model for classification and integrates a React frontend with a Flask and TensorFlow backend for smooth interaction. The system generates Grad-CAM heatmaps for explainable predictions, rejects irrelevant image uploads, and uses patient information such as age, symptoms, oxygen saturation, temperature, smoking status, and comorbidities to provide triage insights, precautions, and supportive prescription-oriented recommendations.

### Proposed System in Points

- Upload chest X-ray images through a web-based interface.
- Process images using a Flask and TensorFlow backend.
- Classify images into COVID-19, Lung Opacity, Viral Pneumonia, or Normal.
- Use a DenseNet121-based deep learning model for prediction.
- Generate Grad-CAM heatmaps for visual explanation of results.
- Reject irrelevant or non-X-ray image uploads.
- Provide patient-based triage insights to support clinical decisions.

## 6. System Requirements

### Hardware Requirements

- Processor: Intel Core i5 or above
- RAM: 8 GB or above
- Storage: 20 GB free disk space
- System: Laptop/Desktop

### Software Requirements

- Operating System: Windows / macOS / Linux
- Frontend: React, Vite, HTML, CSS, JavaScript
- Backend: Python, Flask
- Libraries: TensorFlow, NumPy, Pillow, Matplotlib, Flask-CORS
- IDE/Editor: VS Code or equivalent
- Browser: Google Chrome / Microsoft Edge

## 7. System Architecture

The system consists of two major layers: the frontend and the backend. The frontend is developed using React and Vite, where the user uploads a chest X-ray image and enters patient information. The backend is implemented using Flask and TensorFlow. Once an image is received, the backend preprocesses it, validates whether it is a relevant chest X-ray, and passes it to the trained DenseNet121 model for prediction. The model returns the disease class and confidence scores. A Grad-CAM heatmap is then generated to highlight the image regions influencing the decision. The system further combines prediction results with patient context to provide precautionary notes, triage levels, and supportive clinical guidance. Finally, all results are displayed on the frontend dashboard.

## 8. Modules Description

### 8.1 Image Upload Module

This module allows users to upload chest X-ray images through the web interface. It supports image file selection and preview before analysis.

### 8.2 Image Validation Module

This module checks whether the uploaded image is a valid chest X-ray. Irrelevant or non-medical images are rejected to ensure meaningful predictions.

### 8.3 Disease Classification Module

This module uses a trained DenseNet121 deep learning model to classify the X-ray image into one of the pulmonary disease categories: COVID-19, Lung Opacity, Viral Pneumonia, or Normal.

### 8.4 Explainability Module

This module generates Grad-CAM heatmaps to visually explain which regions of the chest X-ray influenced the prediction.

### 8.5 Patient Context and Triage Module

This module considers additional patient details such as age, symptoms, oxygen saturation, temperature, smoking history, and comorbidities to provide triage-level insights and risk awareness.

### 8.6 Recommendation Module

This module provides precautionary suggestions and supportive prescription-oriented guidance based on the predicted condition and patient context. It is designed as an assistance feature and not as a replacement for professional medical advice.

### 8.7 Model Training Module

This module supports retraining of the model on custom datasets using transfer learning, class balancing, data augmentation, and fine-tuning.

## 9. Methodology

The project follows a deep learning based methodology for pulmonary disorder detection. First, a chest X-ray dataset containing multiple disease categories is organized into class folders. The input images are resized and normalized before being passed to the model. A DenseNet121 architecture pretrained on ImageNet is used as the base model, and transfer learning is applied for efficient training. The classification head is trained initially, followed by fine-tuning of the later layers of the DenseNet backbone. Class weights are used to handle dataset imbalance, and data augmentation techniques such as random flip, rotation, zoom, and contrast adjustment are applied to improve generalization. During inference, the trained model predicts the disease category and confidence values. A Grad-CAM heatmap is generated for explainability, and patient information is used to compute triage context and recommendation outputs.

## 10. Results and Discussion

The developed system successfully performs pulmonary disease classification from chest X-ray images and displays the result through an interactive web interface. It produces the predicted class, confidence scores, and disease-wise findings for each uploaded image. The Grad-CAM visualization improves transparency by highlighting the lung regions that influenced the model's output. The irrelevant-image detection feature prevents misuse by rejecting unrelated images. In addition, the patient-context-aware advice module improves practical usefulness by generating triage-related suggestions. The system demonstrates how AI can support faster preliminary screening and provide interpretable assistance in pulmonary healthcare applications.

## 11. Advantages

- Provides faster preliminary analysis of chest X-ray images.
- Reduces dependency on fully manual screening.
- Improves interpretability through Grad-CAM visualizations.
- Supports triage and patient-context-aware decision assistance.
- Detects multiple pulmonary conditions in a single platform.
- Rejects irrelevant image uploads to improve reliability.
- Can be retrained with custom datasets for future improvement.

## 12. Applications

- Hospitals and diagnostic centers
- Radiology assistance systems
- Telemedicine platforms
- Clinical decision support tools
- Medical research and academic projects
- Preliminary pulmonary disease screening systems

## 13. Future Scope

The project can be extended in several ways to improve accuracy and real-world usability. More pulmonary conditions can be added to the classification system using larger and more diverse datasets. The platform can be integrated with electronic health records and hospital information systems for end-to-end workflow support. Real prescription generation can be enhanced with doctor-in-the-loop validation and medically verified protocols. Future versions can also support CT scan analysis, multilingual interfaces, cloud deployment, mobile access, and stronger performance evaluation using larger clinical datasets.

## 14. Conclusion

The AI Based Pulmonary Disorder Detection, Precaution, and Prescription Using Patient and Imaging Data system demonstrates how artificial intelligence can be effectively used to detect lung diseases from chest X-ray images in a fast and reliable manner. By applying deep learning techniques, the system classifies conditions such as COVID-19, viral pneumonia, and lung opacity while also providing visual explanations through Grad-CAM for better transparency. It supports healthcare professionals by offering quicker diagnostic assistance and reducing manual effort. The project highlights the importance of explainable AI in medical imaging and shows strong potential for improving pulmonary disease screening and clinical decision-making.

## 15. References

1. TensorFlow Documentation, https://www.tensorflow.org/
2. Flask Documentation, https://flask.palletsprojects.com/
3. React Documentation, https://react.dev/
4. Rajpurkar, P. et al., "Deep Learning for Chest Radiograph Diagnosis: A Retrospective Comparison of the CheXNeXt Algorithm to Practicing Radiologists."
5. Selvaraju, R. R. et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization."

---

## Note

The title was normalized as **"Using Patient and Imaging Data"** because the provided text appeared truncated. If you want, I can update it to any exact title wording you prefer.
