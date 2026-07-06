import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

app = Flask(__name__)
CORS(app)

# ── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = os.environ.get("MODEL_FILENAME", "densenet121_covid_final.keras")
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)
CLASSES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]
DISPLAY_NAMES = {
    "COVID": "COVID-19",
    "Lung_Opacity": "Lung Opacity",
    "Normal": "Normal",
    "Viral Pneumonia": "Viral Pneumonia",
}
SEVERITY = {
    "COVID": "High",
    "Lung_Opacity": "Moderate",
    "Normal": "Low",
    "Viral Pneumonia": "High",
}

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model_input_shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
INPUT_HEIGHT = int(model_input_shape[1])
INPUT_WIDTH = int(model_input_shape[2])
print("Model loaded ✓")
print(f"Model input size: {INPUT_WIDTH}x{INPUT_HEIGHT}")
MODEL_VERSION = "DenseNet121-COVID-v1.0" if "densenet" in MODEL_FILENAME.lower() else "CNN-COVID-v1.0"


# ── GRAD-CAM ──────────────────────────────────────────────────────────────────
def get_gradcam_heatmap(model, img_array, pred_index=None):
    try:
        last_conv_layer = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer = layer.name
                break
        if last_conv_layer is None:
            return None

        grad_model = tf.keras.models.Model(
            inputs=model.input,
            outputs=[model.get_layer(last_conv_layer).output, model.output]
        )

        img_tensor = tf.cast(img_array, tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(img_tensor)
            conv_outputs, predictions = grad_model(img_tensor)
            tape.watch(conv_outputs)
            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        return None


def overlay_gradcam(original_img, heatmap, alpha=0.4):
    heatmap_resized = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_resized]
    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((original_img.shape[1], original_img.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)
    superimposed = jet_heatmap * alpha + original_img
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    return superimposed


def build_irrelevant_response(confidence):
    return {
        "predicted": "Irrelevant Image",
        "predicted_class_display": "Irrelevant Image",
        "confidence": float(confidence),
        "findings": [{
            "name": "Irrelevant Image",
            "confidence": f"{float(confidence):.4f}",
            "severity": "Info",
            "predicted": True,
        }],
        "gradcam": None,
        "model_version": MODEL_VERSION,
        "is_irrelevant": True,
        "message": "Uploaded image is not a valid chest X-ray. Please upload a chest X-ray image for analysis.",
    }


def normalize_patient_context(patient_context):
    patient_context = patient_context or {}
    symptoms = patient_context.get("symptoms", [])
    if isinstance(symptoms, str):
        symptoms = [item.strip() for item in symptoms.split(",") if item.strip()]

    comorbidities = patient_context.get("comorbidities", [])
    if isinstance(comorbidities, str):
        comorbidities = [item.strip() for item in comorbidities.split(",") if item.strip()]

    def to_float(value):
        try:
            if value in (None, ""):
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    return {
        "name": str(patient_context.get("name", "")).strip(),
        "age": to_float(patient_context.get("age")),
        "sex": str(patient_context.get("sex", "")).strip(),
        "id": str(patient_context.get("id", "")).strip(),
        "oxygen_saturation": to_float(patient_context.get("oxygenSaturation")),
        "temperature": to_float(patient_context.get("temperature")),
        "smoking_status": str(patient_context.get("smokingStatus", "")).strip(),
        "symptoms": symptoms,
        "comorbidities": comorbidities,
    }


def build_triage_context(disease, confidence, patient_context, findings):
    age = patient_context.get("age")
    spo2 = patient_context.get("oxygen_saturation")
    temperature = patient_context.get("temperature")
    symptoms = {item.lower() for item in patient_context.get("symptoms", [])}
    comorbidities = patient_context.get("comorbidities", [])
    smoking_status = patient_context.get("smoking_status", "").lower()

    risk_score = 0
    risk_factors = []
    red_flags = []
    recommended_tests = []

    if age is not None and age >= 60:
        risk_score += 2
        risk_factors.append("Age 60 or older")
    elif age is not None and age >= 45:
        risk_score += 1
        risk_factors.append("Age 45 or older")

    if spo2 is not None and spo2 <= 93:
        risk_score += 3
        red_flags.append("Low oxygen saturation reported")
    elif spo2 is not None and spo2 <= 95:
        risk_score += 2
        risk_factors.append("Borderline oxygen saturation")

    if temperature is not None and temperature >= 38:
        risk_score += 1
        risk_factors.append("Fever reported")

    if "shortness of breath" in symptoms or "breathlessness" in symptoms:
        risk_score += 2
        red_flags.append("Shortness of breath reported")
    if "chest pain" in symptoms:
        risk_score += 2
        red_flags.append("Chest pain reported")
    if "persistent cough" in symptoms or "cough" in symptoms:
        risk_score += 1
        risk_factors.append("Respiratory symptoms present")

    if comorbidities:
        risk_score += 1
        risk_factors.append("Relevant comorbidities present")

    if smoking_status in {"current", "former"}:
        risk_score += 1
        risk_factors.append("Smoking history increases pulmonary risk")

    if disease in {"COVID-19", "Viral Pneumonia"}:
        recommended_tests.extend([
            "Pulse oximetry trend review",
            "Clinician assessment of respiratory status",
        ])
    if disease == "COVID-19":
        recommended_tests.append("Condition-appropriate infectious workup if clinically indicated")
    if disease == "Lung Opacity":
        recommended_tests.extend([
            "Radiology review for differential diagnosis",
            "Repeat imaging or CT if clinically indicated",
        ])
    if disease == "Normal" and confidence < 75:
        recommended_tests.append("Clinical reassessment if symptoms remain significant despite near-normal imaging output")

    top_alt = sorted(findings, key=lambda item: float(item.get("confidence", 0)), reverse=True)[1:3]
    if top_alt:
        recommended_tests.append(
            "Review alternative model outputs: " +
            ", ".join(f"{item['name']} {float(item['confidence']) * 100:.1f}%" for item in top_alt)
        )

    if risk_score >= 6 or len(red_flags) >= 2:
        triage_level = "Critical"
    elif risk_score >= 4:
        triage_level = "High"
    elif risk_score >= 2:
        triage_level = "Moderate"
    else:
        triage_level = "Low"

    return {
        "triage_level": triage_level,
        "risk_score": risk_score,
        "risk_factors": risk_factors,
        "red_flags": red_flags,
        "recommended_tests": recommended_tests,
    }


def build_ai_advice(disease, confidence, findings, patient_context=None):
    patient_context = normalize_patient_context(patient_context)
    confidence_note = (
        "Model confidence is limited, so correlate closely with symptoms and formal radiology review."
        if confidence < 70
        else "Model confidence is relatively stronger, but this still requires clinician confirmation."
    )

    advice_map = {
        "COVID-19": {
            "summary": (
                f"Chest X-ray pattern is more consistent with COVID-19-related air-space disease. "
                f"{confidence_note}"
            ),
            "urgency": "High",
            "precautions": [
                "Correlate with symptoms, oxygen saturation, temperature, and exposure history.",
                "Use infection-control precautions if the patient is clinically suspected to have COVID-19.",
                "Escalate promptly if there is hypoxia, tachypnea, chest pain, or worsening respiratory distress.",
                "Confirm with clinician review and appropriate laboratory testing where indicated.",
                "Compare with prior chest imaging if available to assess progression.",
            ],
            "medications": [
                {
                    "name": "Supportive care",
                    "dosage": "Per treating clinician",
                    "frequency": "As indicated",
                    "purpose": "Symptom relief, hydration, and monitoring rather than automatic drug prescribing",
                },
                {
                    "name": "Condition-specific therapy",
                    "dosage": "Per local protocol",
                    "frequency": "Clinician directed",
                    "purpose": "Only if confirmed clinically appropriate after physician assessment",
                },
            ],
            "lifestyle": [
                "Rest, maintain hydration, and monitor breathing symptoms closely.",
                "Follow isolation or infection-prevention advice if COVID-19 remains clinically suspected.",
                "Seek urgent medical care if oxygen saturation drops or symptoms worsen.",
            ],
            "followUp": "Same-day clinician review is appropriate, especially if symptoms are moderate to severe or oxygen saturation is reduced.",
        },
        "Viral Pneumonia": {
            "summary": (
                f"Chest X-ray findings may fit a viral pneumonia pattern. "
                f"{confidence_note}"
            ),
            "urgency": "High",
            "precautions": [
                "Correlate with fever, cough, breathlessness, and oxygen saturation.",
                "Assess for respiratory compromise and dehydration.",
                "Review for alternative causes or mixed infection if clinical status is worsening.",
                "Use clinician review to determine whether additional testing or repeat imaging is needed.",
                "Escalate urgently if work of breathing or oxygen requirements increase.",
            ],
            "medications": [
                {
                    "name": "Supportive treatment",
                    "dosage": "Per treating clinician",
                    "frequency": "As indicated",
                    "purpose": "Hydration, fever control, and symptom management",
                },
                {
                    "name": "Etiology-directed treatment",
                    "dosage": "Only if prescribed",
                    "frequency": "Clinician directed",
                    "purpose": "Depends on confirmed infectious cause and overall assessment",
                },
            ],
            "lifestyle": [
                "Rest and maintain adequate oral fluids unless medically restricted.",
                "Avoid smoking and respiratory irritants during recovery.",
                "Monitor for worsening cough, fever, or breathlessness.",
            ],
            "followUp": "Prompt clinician review is recommended; urgent review is needed if symptoms are worsening or oxygen saturation is low.",
        },
        "Lung Opacity": {
            "summary": (
                f"The X-ray shows an opacity pattern that is nonspecific and needs clinical correlation. "
                f"{confidence_note}"
            ),
            "urgency": "Moderate",
            "precautions": [
                "Interpret in the context of symptoms, exam findings, and prior imaging.",
                "Consider whether the opacity could reflect infection, atelectasis, edema, or other pathology.",
                "Escalate if the patient has hypoxia, fever, or significant respiratory symptoms.",
                "Formal radiology review is important because this label is broad and not a final diagnosis.",
                "Additional imaging or clinical tests may be needed depending on presentation.",
            ],
            "medications": [
                {
                    "name": "No automatic medication recommendation",
                    "dosage": "Not applicable",
                    "frequency": "Not applicable",
                    "purpose": "Management depends on the underlying cause of the opacity",
                }
            ],
            "lifestyle": [
                "Monitor symptoms and avoid delaying in-person assessment if breathing problems are present.",
                "Avoid smoke exposure and other respiratory irritants.",
                "Keep prior imaging and clinical records available for comparison.",
            ],
            "followUp": "Clinician or radiology review is recommended to determine the cause and whether repeat imaging is needed.",
        },
        "Normal": {
            "summary": (
                f"The chest X-ray does not show a strong abnormality within the model's target classes. "
                f"{confidence_note}"
            ),
            "urgency": "Low",
            "precautions": [
                "A normal AI result does not exclude disease if symptoms are significant.",
                "Correlate with history, physical exam, and vital signs.",
                "Seek clinician review if cough, fever, chest pain, or shortness of breath persists.",
                "Compare with prior imaging when clinically relevant.",
                "Use this as decision support only, not a standalone medical conclusion.",
            ],
            "medications": [
                {
                    "name": "No medication suggested from imaging alone",
                    "dosage": "Not applicable",
                    "frequency": "Not applicable",
                    "purpose": "Treatment should follow the overall clinical picture, not imaging alone",
                }
            ],
            "lifestyle": [
                "Continue general respiratory health measures such as hydration and avoiding smoke exposure.",
                "Follow up clinically if symptoms persist despite a normal result.",
                "Maintain routine care and preventive health measures as appropriate.",
            ],
            "followUp": "Routine follow-up is reasonable unless symptoms are ongoing or worsening, in which case clinician review is advised.",
        },
    }

    base = advice_map.get(
        disease,
        {
            "summary": f"The predicted class is {disease}. This output should be clinically reviewed before acting on it.",
            "urgency": "Moderate",
            "precautions": [
                "Use clinician review before treatment decisions.",
                "Correlate with symptoms, exam, and prior imaging.",
                "Escalate if the patient has significant respiratory compromise.",
            ],
            "medications": [
                {
                    "name": "No automatic medication recommendation",
                    "dosage": "Not applicable",
                    "frequency": "Not applicable",
                    "purpose": "Treatment depends on clinical confirmation",
                }
            ],
            "lifestyle": [
                "Monitor symptoms and follow clinician guidance.",
                "Avoid smoke exposure and other respiratory irritants.",
            ],
            "followUp": "Formal review is recommended.",
        },
    )

    top_findings = sorted(
        findings,
        key=lambda item: float(item.get("confidence", 0)),
        reverse=True,
    )[:2]
    if top_findings:
        finding_summary = ", ".join(
            f"{item['name']} {float(item['confidence']) * 100:.1f}%"
            for item in top_findings
        )
        base["summary"] = f"{base['summary']} Top model outputs: {finding_summary}."

    triage_context = build_triage_context(disease, confidence, patient_context, findings)
    display_name = patient_context.get("name") or "the patient"
    personalized_note = []
    if patient_context.get("age") is not None:
        personalized_note.append(f"age {int(patient_context['age'])}")
    if patient_context.get("oxygen_saturation") is not None:
        personalized_note.append(f"SpO2 {patient_context['oxygen_saturation']:.0f}%")
    if patient_context.get("symptoms"):
        personalized_note.append("symptoms: " + ", ".join(patient_context["symptoms"][:3]))
    if personalized_note:
        base["summary"] = (
            f"For {display_name} ({'; '.join(personalized_note)}), "
            f"{base['summary'][0].lower() + base['summary'][1:]}"
        )

    if triage_context["triage_level"] in {"High", "Critical"} and disease == "Normal":
        base["followUp"] = (
            "Despite a near-normal image prediction, the clinical context raises concern; urgent clinician review is appropriate."
        )
    elif triage_context["triage_level"] == "Critical":
        base["followUp"] = "Immediate in-person clinical assessment is recommended."

    base.update(triage_context)
    base["patient_context_used"] = patient_context

    return base


def analyze_image_features(img):
    rgb = np.array(img.convert("RGB"), dtype=np.float32)
    gray = np.array(img.convert("L"), dtype=np.float32)
    height, width = gray.shape
    gray = gray / 255.0
    rgb_spread = float(
        np.abs(rgb[:, :, 0] - rgb[:, :, 1]).mean()
        + np.abs(rgb[:, :, 1] - rgb[:, :, 2]).mean()
    )
    aspect_ratio = float(width / height) if height else 1.0
    std = float(gray.std())

    left = gray[:, : width // 2]
    right = np.fliplr(gray[:, width - (width // 2):])
    overlap_width = min(left.shape[1], right.shape[1])
    symmetry_diff = float(
        np.mean(np.abs(left[:, :overlap_width] - right[:, :overlap_width]))
    )
    bright_ratio = float((gray > 0.92).mean())
    foreground_mask = gray < 0.92
    foreground_rows = np.where(foreground_mask.any(axis=1))[0]
    foreground_cols = np.where(foreground_mask.any(axis=0))[0]
    if len(foreground_rows) and len(foreground_cols):
        y0, y1 = foreground_rows[0], foreground_rows[-1]
        x0, x1 = foreground_cols[0], foreground_cols[-1]
        bbox_fill = float(((y1 - y0 + 1) * (x1 - x0 + 1)) / (height * width))
    else:
        bbox_fill = 0.0

    resized = np.array(img.convert("L").resize((256, 256)), dtype=np.float32) / 255.0
    center = resized[32:224, 32:224]
    margins = np.concatenate([
        resized[:32, :].ravel(),
        resized[-32:, :].ravel(),
        resized[:, :32].ravel(),
        resized[:, -32:].ravel(),
    ])
    dark_ratio_85 = float((resized < 0.85).mean())
    center_dark_ratio_85 = float((center < 0.85).mean())
    margin_dark_ratio_85 = float((margins < 0.85).mean())

    return {
        "rgb_spread": rgb_spread,
        "aspect_ratio": aspect_ratio,
        "std": std,
        "symmetry_diff": symmetry_diff,
        "bright_ratio": bright_ratio,
        "bbox_fill": bbox_fill,
        "dark_ratio_85": dark_ratio_85,
        "center_dark_ratio_85": center_dark_ratio_85,
        "margin_dark_ratio_85": margin_dark_ratio_85,
    }


def is_irrelevant_image(features):
    is_strongly_colored = features["rgb_spread"] > 14
    has_extreme_shape = (
        features["aspect_ratio"] < 0.68 or features["aspect_ratio"] > 1.42
    )
    has_flat_tone_profile = features["std"] < 0.08
    has_low_xray_symmetry = features["symmetry_diff"] > 0.24
    has_large_blank_margins = (
        features["bright_ratio"] > 0.35 and features["bbox_fill"] < 0.75
    )
    lacks_full_frame_radiograph_density = (
        features["dark_ratio_85"] < 0.82
        or features["center_dark_ratio_85"] < 0.90
        or features["margin_dark_ratio_85"] < 0.78
    )

    return (
        is_strongly_colored
        or has_extreme_shape
        or has_flat_tone_profile
        or has_low_xray_symmetry
        or has_large_blank_margins
        or lacks_full_frame_radiograph_density
    )


# ── PREDICT ROUTE ─────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    print("✅ Predict request received!")
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    img = Image.open(file.stream).convert("RGB")
    image_features = analyze_image_features(img)
    print(f"Image validation features: {image_features}")

    if is_irrelevant_image(image_features):
        return jsonify(build_irrelevant_response(1.0))

    img_resized = img.resize((INPUT_WIDTH, INPUT_HEIGHT))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)[0]
    pred_index = int(np.argmax(preds))
    pred_class = CLASSES[pred_index]
    pred_confidence = float(preds[pred_index])

    print(f"Raw predictions: {preds}")
    print(f"Predicted index: {pred_index}")
    print(f"Predicted class: {pred_class}")

    # Grad-CAM
    gradcam_b64 = None
    try:
        heatmap = get_gradcam_heatmap(model, img_array, pred_index)
        if heatmap is not None:
            original_arr = np.array(img_resized)
            overlaid = overlay_gradcam(original_arr, heatmap)
            pil_img = Image.fromarray(overlaid)
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            gradcam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        print(f"Grad-CAM generation failed: {e}")

    findings = []
    for i, cls in enumerate(CLASSES):
        findings.append({
            "name": DISPLAY_NAMES[cls],
            "confidence": f"{float(preds[i]):.4f}",
            "severity": SEVERITY[cls],
            "predicted": i == pred_index,
        })

    return jsonify({
        "predicted": DISPLAY_NAMES[pred_class],
        "predicted_class_display": DISPLAY_NAMES[pred_class],
        "confidence": pred_confidence,
        "findings": findings,
        "gradcam": gradcam_b64,
        "model_version": MODEL_VERSION,
        "is_irrelevant": False,
    })


# ── AI ADVICE ROUTE ───────────────────────────────────────────────────────────
@app.route("/ai-advice", methods=["POST"])
def ai_advice():
    data = request.get_json()
    disease = data.get("disease", "")
    confidence = data.get("confidence", 0)
    findings = data.get("findings", [])
    patient_context = data.get("patientContext", {})
    return jsonify(build_ai_advice(disease, confidence, findings, patient_context))


# ── HEALTH CHECK ──────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": os.path.basename(MODEL_PATH),
        "model_version": MODEL_VERSION,
        "input_size": [INPUT_WIDTH, INPUT_HEIGHT],
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
