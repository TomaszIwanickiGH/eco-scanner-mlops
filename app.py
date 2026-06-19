from fastapi import FastAPI, File, UploadFile
import onnxruntime as ort
import numpy as np
from PIL import Image
import io

app = FastAPI(title="Eco-Scanner API", description="Klasyfikacja odpadów przy użyciu ONNX Runtime")

# Lista klas
CLASSES = ['carton', 'glass', 'metal', 'paper', 'plastic', 'trash']

# Inicjalizacja sesji ONNX
MODEL_PATH = "garbage_resnet18.onnx"
ort_session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = ort_session.get_inputs()[0].name

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Przygotowanie zdjęcia: zmiana rozmiaru i normalizacja"""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))

    # Zamiana na tablicę numpy i skalowanie do zakresu [0, 1]
    img_arr = np.array(image).astype(np.float32) / 255.0

    # Normalizacja ImageNet
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_arr = (img_arr - mean) / std

    img_arr = img_arr.transpose(2, 0, 1)

    img_arr = np.expand_dims(img_arr, axis=0)
    return img_arr


@app.get("/")
def index():
    return {"status": "running", "message": "Eco-Scanner API działa. Przejdź do /docs aby przetestować."}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Odczyt surowych bajtów przesłanego zdjęcia
    image_bytes = await file.read()

    # Przetwarzanie obrazu
    input_tensor = preprocess_image(image_bytes)

    # Inferencja w ONNX Runtime
    outputs = ort_session.run(None, {input_name: input_tensor})
    logits = outputs[0][0]

    # Wyznaczenie indeksu o najwyższym prawdopodobieństwie
    predicted_idx = int(np.argmax(logits))
    predicted_class = CLASSES[predicted_idx]

    return {
        "filename": file.filename,
        "prediction": predicted_class,
        "class_index": predicted_idx
    }