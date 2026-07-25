"""
Day 8: FastAPI backend for the Multimodal Clinical Risk Prediction model.

Run with:
    uvicorn app:app --reload --port 8000

Then test at:
    http://127.0.0.1:8000/docs   (FastAPI's built-in interactive test UI)
"""

import io
import json

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

from model import FusionModel, GradCAM

# -----------------------------
# App & model setup (runs once, at startup)
# -----------------------------
app = FastAPI(title="Multimodal Clinical Risk Prediction API")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TABULAR_INPUT_DIM = 13  # must match training: len(numeric_cols + categorical_cols)
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
ALL_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

model = FusionModel(tabular_input_dim=TABULAR_INPUT_DIM).to(device)
model.load_state_dict(torch.load("fusion_model_best.pt", map_location=device))
model.eval()

# Same scaler stats used in Day 2 training — needed to normalize incoming
# requests the exact same way the training data was normalized.
# Loaded from a small JSON you'll export once from your notebook (see note below).
with open("scaler_params.json") as f:
    scaler_params = json.load(f)  # {"mean": {...}, "scale": {...}} per numeric column

image_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

target_layer = model.vision_head.backbone[7]
gradcam = GradCAM(model, target_layer)


# -----------------------------
# Request schema for tabular fields
# -----------------------------
class TabularInput(BaseModel):
    age: float
    sex: int
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


def preprocess_tabular(data: TabularInput) -> torch.Tensor:
    row = data.dict()
    values = []
    for col in ALL_COLS:
        val = row[col]
        if col in NUMERIC_COLS:
            mean = scaler_params["mean"][col]
            scale = scaler_params["scale"][col]
            val = (val - mean) / scale
        values.append(val)
    return torch.tensor([values], dtype=torch.float32).to(device)


def preprocess_image(file_bytes: bytes) -> torch.Tensor:
    image = Image.open(io.BytesIO(file_bytes))
    tensor = image_transform(image).unsqueeze(0).to(device)
    return tensor


def generate_gradcam_overlay(img_tensor: torch.Tensor, predicted_class: int) -> str:
    """Returns a base64-encoded PNG of the Grad-CAM overlay, ready to send in JSON."""
    heatmap = gradcam.generate(
        torch.zeros(1, TABULAR_INPUT_DIM).to(device),  # placeholder, gradient flows through image branch regardless
        img_tensor,
        predicted_class
    )
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)

    img_display = img_tensor[0].detach().cpu().permute(1, 2, 0).numpy()
    img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min() + 1e-8)
    img_display = np.uint8(255 * img_display)

    overlay = cv2.addWeighted(img_display, 0.6, heatmap_colored, 0.4, 0)

    import base64
    success, buffer = cv2.imencode(".png", overlay)
    return base64.b64encode(buffer).decode("utf-8")


def build_summary(risk_label: str, prob_critical: float) -> str:
    """Simplified version of the Day 7 summary generator — full SHAP version
    is slower (needs many forward passes) so this endpoint uses a lighter
    rule-based summary suited for real-time API responses. The notebook's
    SHAP-based version remains available for offline/batch report generation."""
    display_confidence = prob_critical if risk_label == "Critical" else (1 - prob_critical)
    return (
        f"Risk Assessment: {risk_label} (confidence: {display_confidence:.1%}). "
        f"This is an automatically generated summary, not a clinician-reviewed diagnosis."
    )


# -----------------------------
# Endpoint
# -----------------------------
@app.post("/predict")
async def predict(
    tabular_json: str = Form(...),
    image: UploadFile = File(...)
):
    try:
        tabular_data = TabularInput(**json.loads(tabular_json))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid tabular_json: {e}")

    tab_tensor = preprocess_tabular(tabular_data)
    img_bytes = await image.read()
    img_tensor = preprocess_image(img_bytes)

    with torch.no_grad():
        outputs = model(tab_tensor, img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        prob_critical = probs[1].item()
        predicted_class = int(torch.argmax(probs).item())

    risk_label = "Critical" if predicted_class == 1 else "Low"

    # Grad-CAM needs its own forward+backward pass, done separately from the
    # no_grad prediction above since it requires gradients to flow.
    img_tensor.requires_grad_(False)
    gradcam_b64 = generate_gradcam_overlay(img_tensor, predicted_class)

    summary = build_summary(risk_label, prob_critical)

    return JSONResponse({
        "risk_label": risk_label,
        "probability_critical": round(prob_critical, 4),
        "summary": summary,
        "gradcam_overlay_base64": gradcam_b64
    })


@app.get("/health")
async def health():
    return {"status": "ok", "device": str(device)}
