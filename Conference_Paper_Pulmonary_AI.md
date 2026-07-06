# AI-Based Pulmonary Disorder Detection with Explainable Triage Support Using Chest X-Ray Images and Patient Context

**C Nishanth Reddy**, **M Srujan**, **U Vamshi**  
Department of Information Technology  
MVSR Engineering College, Hyderabad, India

## Abstract

Early screening of pulmonary disorders from chest X-ray images can help clinicians prioritize patients and reduce reporting delays, particularly in resource-constrained settings. This paper presents an AI-based pulmonary disorder detection system that combines deep learning image classification, explainable visual feedback, and patient-context-aware triage support in a single web application. The proposed system uses a DenseNet121-based transfer learning model to classify chest X-ray images into four categories: COVID-19, Lung Opacity, Viral Pneumonia, and Normal. A Flask and TensorFlow backend performs preprocessing, inference, irrelevant-image rejection, and Grad-CAM generation, while a React frontend provides image upload, result visualization, and structured patient data entry. In addition to image-based prediction, the system uses patient information such as age, symptoms, oxygen saturation, smoking history, temperature, and comorbidities to generate rule-based triage cues and follow-up recommendations. The implementation demonstrates how explainable AI and lightweight clinical context can be integrated into an accessible diagnostic support workflow. The present project report and codebase establish the system design and end-to-end functionality; however, large-scale quantitative clinical validation remains future work.

**Keywords:** pulmonary disorder detection, chest X-ray, DenseNet121, Grad-CAM, explainable AI, triage support, medical imaging

## 1. Introduction

Pulmonary diseases remain a major public health concern due to their prevalence, diagnostic complexity, and potential for rapid clinical deterioration. Chest radiography is one of the most widely used first-line imaging modalities for identifying respiratory abnormalities such as pneumonia, lung opacity, and viral infections. However, accurate interpretation depends on specialist availability and sustained clinical attention, both of which may be limited in busy hospitals and rural healthcare environments.

Recent advances in deep learning have shown strong promise for automated medical image analysis. Convolutional neural networks, particularly transfer-learning models pretrained on large image corpora, can capture discriminative imaging patterns and support preliminary diagnosis. At the same time, clinical adoption requires more than raw prediction accuracy. Healthcare-facing systems should also provide interpretability, input validation, and clinically meaningful output presentation.

This project addresses those needs through a web-based AI support system for pulmonary disorder detection from chest X-ray images. The system integrates image classification, irrelevant-image rejection, Grad-CAM-based explainability, and patient-context-aware triage assistance into a unified workflow. Rather than positioning the model as a replacement for radiologists, the proposed system is intended as a decision-support layer for preliminary screening and prioritization.

## 2. Problem Statement

Manual review of chest X-ray images is effective but time-consuming and dependent on expert interpretation. High patient volume, limited radiology access, and inter-observer variability can delay early identification of pulmonary abnormalities. Conventional workflows also do not typically provide built-in explainability or lightweight patient-specific triage support. There is therefore a need for a practical AI-assisted system that can:

- analyze chest X-ray images automatically,
- identify major pulmonary disease categories,
- provide interpretable visual evidence,
- reject invalid inputs, and
- combine image prediction with simple patient context for improved screening support.

## 3. Objectives

The objectives of the proposed work are as follows:

1. To design a deep learning-based pulmonary disorder detection system using chest X-ray images.
2. To classify images into COVID-19, Lung Opacity, Viral Pneumonia, and Normal categories.
3. To improve model transparency through Grad-CAM visualization.
4. To reject irrelevant or non-X-ray images before inference.
5. To incorporate patient context for triage-oriented output and follow-up suggestions.
6. To deliver the solution through a usable web application with frontend-backend integration.
7. To support retraining on custom datasets using transfer learning.

## 4. Related Context and Motivation

Deep learning has been widely applied to chest radiograph interpretation because convolutional models can learn disease-related spatial features directly from image data. Transfer learning with architectures such as DenseNet has become especially effective when medical datasets are limited, since pretrained backbones can be adapted to domain-specific tasks with reduced training cost. In explainable AI, Grad-CAM is commonly used to visualize the image regions that contribute most to a classifier’s decision, thereby improving trust and interpretability.

Although many academic systems focus only on disease classification, practical screening tools benefit from additional safeguards. Invalid image upload detection can reduce erroneous use, while patient-aware risk assessment can improve the relevance of the final output. This project is motivated by the need to bring these pieces together into a compact, educational, and deployment-friendly prototype.

## 5. Proposed System

The proposed system is a web-based pulmonary screening platform with two main layers:

- **Frontend:** Developed using React and Vite for image upload, patient data entry, case review, and result presentation.
- **Backend:** Implemented using Flask, TensorFlow, NumPy, Pillow, and Matplotlib for model loading, preprocessing, inference, explainability, and triage logic.

The system workflow is summarized below:

1. A user uploads a chest X-ray image through the web interface.
2. The backend validates whether the image resembles a chest radiograph.
3. If valid, the image is resized and passed to the trained DenseNet121 classifier.
4. The model predicts one of four pulmonary classes and returns confidence scores.
5. A Grad-CAM heatmap is generated for visual explanation.
6. Patient data is normalized and processed by rule-based triage logic.
7. The application displays the predicted disease, confidence, findings, Grad-CAM result, and triage-oriented clinical guidance.

## 6. System Architecture

The architecture follows a modular client-server design.

### 6.1 Frontend Layer

The React-based user interface provides:

- chest X-ray upload and preview,
- patient information entry,
- result rendering with confidence bars,
- Grad-CAM visualization,
- recent case history management, and
- batch-oriented interaction support in the UI layer.

The frontend determines the backend endpoint dynamically and communicates with the Flask API using `fetch` and `FormData`.

### 6.2 Backend Layer

The backend is responsible for:

- loading the trained Keras model,
- validating uploaded files,
- resizing and normalizing images,
- running disease prediction,
- generating Grad-CAM overlays,
- building structured JSON responses, and
- producing patient-context-aware advice and triage cues.

### 6.3 Model Layer

The classification engine is based on DenseNet121 with transfer learning. A custom softmax head is added for four-class output. Training includes augmentation, class weighting, and staged fine-tuning.

## 7. Methodology

### 7.1 Dataset Organization

The training pipeline expects a directory containing class-wise subfolders:

- `COVID/`
- `Lung_Opacity/`
- `Normal/`
- `Viral Pneumonia/`

Images are loaded using TensorFlow’s `image_dataset_from_directory`, with a configurable validation split.

### 7.2 Preprocessing

Input images are resized to the model’s expected resolution and normalized. During training, data augmentation is applied through random horizontal flipping, slight rotation, zoom, and contrast variation to improve robustness.

### 7.3 Transfer Learning Strategy

DenseNet121 pretrained on ImageNet is used as the base network. The initial training stage freezes the pretrained backbone and optimizes only the classification head. In the second stage, part of the DenseNet backbone is unfrozen for fine-tuning at a lower learning rate. This two-phase approach balances convergence speed and task-specific adaptation.

### 7.4 Class Imbalance Handling

The training script computes class weights from folder-wise image counts. These weights are passed to the training loop to reduce bias toward majority classes.

### 7.5 Inference Pipeline

During inference, the backend:

1. receives the uploaded file,
2. converts it to RGB format,
3. extracts heuristic image features,
4. rejects irrelevant inputs if they fail chest X-ray similarity checks,
5. resizes and normalizes the valid image,
6. performs model prediction, and
7. returns structured findings and confidence values.

### 7.6 Explainability with Grad-CAM

To improve interpretability, the system locates the last convolutional layer of the network, computes gradients with respect to the predicted class, pools the gradients, and produces a heatmap over the original image. The result is returned as a base64-encoded overlay that can be rendered directly in the frontend.

### 7.7 Patient-Context-Aware Triage

The project extends pure image classification by incorporating patient attributes such as:

- age,
- oxygen saturation,
- temperature,
- symptoms,
- smoking status, and
- comorbidities.

A rule-based scoring mechanism derives triage levels such as Low, Moderate, High, or Critical. The system also generates follow-up suggestions and risk factors from the combined imaging and patient context.

## 8. Implementation Details

### 8.1 Software Stack

- **Frontend:** React, Vite, JavaScript, HTML, CSS
- **Backend:** Python, Flask, Flask-CORS
- **Deep Learning:** TensorFlow / Keras
- **Image Processing:** Pillow, NumPy, Matplotlib

### 8.2 Model Training Workflow

The training module provides:

- dataset validation,
- train/validation split generation,
- normalization and prefetching,
- DenseNet121 transfer learning,
- early stopping,
- learning rate reduction on plateau, and
- best-model checkpointing.

### 8.3 API Endpoints

The backend exposes the following routes:

- `/predict` for chest X-ray prediction,
- `/ai-advice` for structured recommendation and triage output,
- `/health` for service and model metadata checks.

### 8.4 Input Validation

The system includes an irrelevant-image filter based on image characteristics such as symmetry, grayscale distribution, brightness spread, bounding-box fill, and radiograph-like density structure. This reduces misuse from accidental uploads of unrelated pictures.

## 9. Results and Discussion

The implemented prototype successfully demonstrates end-to-end pulmonary disorder screening support through a browser-based interface. The system can:

- accept chest X-ray uploads,
- identify one of four pulmonary classes,
- display disease-wise confidence values,
- generate Grad-CAM visual evidence,
- reject irrelevant images, and
- produce patient-aware triage guidance.

From a systems perspective, the project shows that explainable classification and structured patient context can be combined in a lightweight clinical support workflow. The React frontend and Flask backend integration also make the solution easy to demonstrate, extend, and retrain.

However, the currently available project materials do not include a complete quantitative benchmark table with metrics such as accuracy, precision, recall, F1-score, AUC, or external validation performance. As a result, the present paper focuses on system design, methodology, and implemented capabilities rather than making unsupported performance claims. A formal conference submission would be strengthened by controlled experiments on a well-documented dataset and comparison against baseline architectures.

## 10. Advantages

The proposed system offers several practical advantages:

- rapid preliminary screening support for pulmonary abnormalities,
- explainability through Grad-CAM overlays,
- irrelevant-image rejection before inference,
- integration of patient context with image prediction,
- modular web-based deployment,
- retraining support for future datasets, and
- educational value for AI-in-healthcare prototyping.

## 11. Limitations

Despite its strengths, the current implementation has important limitations:

- it is not a substitute for clinician or radiologist judgment,
- clinical recommendation logic is rule-based and not medically validated treatment planning,
- quantitative evaluation is not fully documented in the current project artifacts,
- the system is limited to four target classes,
- dataset composition and external generalization are not fully characterized in the report, and
- prospective or hospital-based validation has not yet been performed.

## 12. Future Work

The project can be extended in several directions:

1. Add more pulmonary conditions and abnormality categories.
2. Perform rigorous evaluation using larger and more diverse public or institutional datasets.
3. Compare DenseNet121 against alternative architectures such as EfficientNet, ResNet, and vision transformers.
4. Introduce calibrated uncertainty estimation for safer decision support.
5. Integrate hospital systems, electronic health records, and clinician review workflows.
6. Support CT images and multimodal medical analysis.
7. Improve recommendation generation with medically reviewed protocols and doctor-in-the-loop validation.
8. Deploy the system to cloud or mobile platforms for broader accessibility.

## 13. Conclusion

This paper presented an AI-based pulmonary disorder detection system that combines DenseNet121-based chest X-ray classification, Grad-CAM explainability, irrelevant-image filtering, and patient-context-aware triage support in a unified web application. The system demonstrates a practical design for explainable preliminary pulmonary screening and shows how frontend usability, backend inference, and lightweight clinical reasoning can be integrated into a single workflow. While the current implementation establishes a solid proof of concept, future work should focus on quantitative benchmarking, broader disease coverage, and clinical validation before real-world deployment.

## References

1. TensorFlow, “TensorFlow Documentation.” [Online]. Available: https://www.tensorflow.org/
2. Flask, “Flask Documentation.” [Online]. Available: https://flask.palletsprojects.com/
3. React, “React Documentation.” [Online]. Available: https://react.dev/
4. P. Rajpurkar et al., “Deep Learning for Chest Radiograph Diagnosis: A Retrospective Comparison of the CheXNeXt Algorithm to Practicing Radiologists.”
5. R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,” *International Journal of Computer Vision*, 2020.
6. G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, “Densely Connected Convolutional Networks,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 2017.

## Suggested Submission Note

If you plan to submit this as an actual conference paper, add the following before finalizing:

- a dataset description table,
- experimental setup details,
- quantitative metrics,
- confusion matrix and sample Grad-CAM figures,
- comparison with at least one baseline model,
- and an ethics/clinical-use disclaimer section if required by the venue.
