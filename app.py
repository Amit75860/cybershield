from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import joblib
import uvicorn
import numpy as np
import cv2
import easyocr
from PIL import Image

app = FastAPI(title="Unified Fraud Detection API")

# =========================
# LOAD MODELS
# =========================

n1_model = joblib.load("phishing_model(n1).pkl")
n2_model = joblib.load("phishing_model(n2).pkl")

n3_model = joblib.load("n3_model.pkl")

n4_vectorizer = joblib.load("n4_vectorizer.pkl")
n4_model = joblib.load("model(n4).pkl")

n5_model = joblib.load("n5_qr_fraud_model.pkl")

n6_model = joblib.load("n6_payment_model.pkl")
n6_encoder = joblib.load("n6_label_encoder.pkl")

reader = easyocr.Reader(['en'])

# =========================
# REQUEST MODELS (IMPORTANT FIX)
# =========================

class TextRequest(BaseModel):
    text: str

class QRRequest(BaseModel):
    features: list

# =========================
# HOME
# =========================
@app.get("/")
def home():
    return {"message": "Fraud Detection API Running 🚀"}

# =========================
# n1 URL MODEL
# =========================
@app.post("/predict-url")
def predict_url(req: TextRequest):
    pred = n1_model.predict([req.text])[0]
    return {"model": "n1", "result": str(pred)}

# =========================
# n2 WEBSITE MODEL
# =========================
@app.post("/predict-website")
def predict_website(req: TextRequest):
    pred = n2_model.predict([req.text])[0]
    return {"model": "n2", "result": str(pred)}

# =========================
# n3 IMAGE MODEL
# =========================
@app.post("/predict-image-n3")
async def predict_image_n3(file: UploadFile = File(...)):

    contents = await file.read()
    img_array = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    results = reader.readtext(img)
    text = " ".join([r[1] for r in results]).lower()

    pred = n3_model.predict([text])[0]

    return {
        "model": "n3",
        "ocr_text": text,
        "prediction": str(pred)
    }

# =========================
# n4 TF-IDF MODEL
# =========================
@app.post("/predict-text-n4")
def predict_text_n4(req: TextRequest):

    vector = n4_vectorizer.transform([req.text])
    pred = n4_model.predict(vector)[0]

    return {
        "model": "n4",
        "prediction": str(pred)
    }

# =========================
# n5 QR MODEL
# =========================
@app.post("/predict-qr")
def predict_qr(req: QRRequest):

    features = np.array(req.features).reshape(1, -1)
    pred = n5_model.predict(features)[0]

    return {
        "model": "n5",
        "prediction": str(pred)
    }

# =========================
# n6 PAYMENT MODEL
# =========================
@app.post("/predict-payment")
def predict_payment(req: TextRequest):

    pred = n6_model.predict([req.text])[0]
    label = n6_encoder.inverse_transform([pred])[0]

    return {
        "model": "n6",
        "prediction": label
    }

# =========================
# RUN SERVER
# =========================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)