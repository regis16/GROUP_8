import os
import io
from tempfile import template
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.requests import Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

app= FastAPI()

app.mount("/templates", StaticFiles(directory="templates"), name="templates")

@app.get("/")
async def root(request: Request):
    return template.TemplateResponse("index.html", {"request": request})

# --- 1. Model and Class Setup ---
# NOTE: This path assumes api_server.py is in the root directory
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'waste_sorter_project', 'classifier_app', 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'best_waste_classifier_model.keras')
CLASSES_PATH = os.path.join(MODEL_DIR, "class_names.txt")

# Global variables for the model and class names
global_model = None
waste_classes = []

try:
    # Load Class Names
    with open(CLASSES_PATH, 'r') as f:
        waste_classes = [line.strip() for line in f if line.strip()]

    # Load the Model
    # We set compile=False because we only need inference (prediction)
    global_model = load_model(MODEL_PATH, compile=False) 
    print("--- FastAPI: Successfully loaded model and classes. Server ready. ---")

except FileNotFoundError:
   
    # Fallback for testing
    waste_classes = ['cardboard', 'glass', 'plastic', 'Simulated_Prediction']
    global_model = None
except Exception as e:
    print(f"--- FastAPI CRITICAL ERROR during model load: {e} ---")
    global_model = None


# --- 2. FastAPI Application Initialization ---
# CRITICAL: This is where the 'app' attribute is created!
app = FastAPI(
    title="Waste Sorter API",
    description="REST API for predicting waste classification using a trained model."
)

# CORS middleware allows your Django frontend (port 8000) to talk to this API (port 8001)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 3. Pydantic Response Model ---
class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    is_simulated: bool = False

# --- 4. Helper Function for Image Preprocessing ---
def preprocess_image(image_bytes: bytes):
    """Loads image bytes, resizes, and normalizes for the model."""
    try:
        # Open image from bytes
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # NOTE: This MUST match the input size your model expects (e.g., 224x224)
        image = image.resize((224, 224)) 
        
        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0) # Add batch dimension
        image_array = image_array / 255.0 # Normalize pixel values to [0, 1]

        return image_array
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image preprocessing failed: {e}")

# --- 5. Prediction Endpoint ---
@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """Accepts an image file and returns the classification prediction."""
    image_bytes = await file.read()
    
    # Simulation Mode Fallback
    if global_model is None:
        # Placeholder logic: Return a random class from the list if the model is missing
        import random
        simulated_class = random.choice(waste_classes)
        return PredictionResponse(
            predicted_class=simulated_class,
            confidence=random.uniform(0.9, 0.99),
            is_simulated=True
        )

    # Real Inference Mode
    try:
        # 1. Preprocess Image
        image_input = preprocess_image(image_bytes)
        
        # 2. Predict
        predictions = global_model.predict(image_input)
        
        # 3. Process Results
        predicted_index = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        
        predicted_class = waste_classes[predicted_index]

        return PredictionResponse(
            predicted_class=predicted_class,
            confidence=confidence,
            is_simulated=False
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

@app.get("/")
def read_root():
    return {"message": "Waste Sorter API is operational. See /docs for endpoints."}