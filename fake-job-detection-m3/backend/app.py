from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import json
import numpy as np
from datetime import datetime
import time
import os

app = FastAPI(title="Fake Job Detection API", version="1.0.0")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Load models and metadata =====
print("Loading models...")

# Load vectorizer (for classical ML)
with open('models/tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Load best model
with open('models/best_model_m2.pkl', 'rb') as f:
    best_model = pickle.load(f)

# Load metadata
with open('models/model_metadata_m2.pkl', 'rb') as f:
    metadata = pickle.load(f)

print("Models loaded successfully!")

# ===== Store flagged posts (in-memory for demo; use DB in production) =====
flagged_posts = []

# ===== Request/Response models =====
class JobInput(BaseModel):
    description: str  # required: job description text

class PredictionResponse(BaseModel):
    classification: str  # "Real" or "Fake"
    confidence: float    # 0-100%
    processing_time: float  # seconds
    timestamp: str

class FlagInput(BaseModel):
    description: str
    reason: str        # why user flagged it
    comment: str       # optional comment
    email: str         # optional user email

# ===== Endpoints =====

@app.get("/")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Fake Job Detection API",
        "version": "1.0.0"
    }

@app.get("/model-info")
def model_info():
    """Return model metadata and performance stats."""
    return {
        "model_name": metadata.get('best_model', 'Unknown'),
        "version": metadata.get('version', 'v1.0'),
        "metrics": metadata.get('metrics', {}),
        "deployment_date": datetime.now().isoformat()
    }

@app.post("/predict")
def predict(job_input: JobInput):
    """
    Main prediction endpoint.
    Input: JSON with 'description' field
    Output: JSON with classification, confidence, processing time
    """
    start_time = time.time()
    
    try:
        # Validate input
        description = job_input.description.strip()
        if not description:
            raise HTTPException(status_code=400, detail="Description cannot be empty")
        if len(description) < 10:
            raise HTTPException(status_code=400, detail="Description too short (min 10 chars)")
        if len(description) > 10000:
            raise HTTPException(status_code=400, detail="Description too long (max 10000 chars)")
        
        # Vectorize (TF-IDF)
        X = vectorizer.transform([description])
        
        # Predict
        prediction = best_model.predict(X)[0]  # 0 or 1
        
        # Get confidence (probability)
        if hasattr(best_model, 'predict_proba'):
            proba = best_model.predict_proba(X)[0]
            confidence = max(proba) * 100  # convert to percentage
        else:
            confidence = 50.0  # fallback
        
        classification = "Fake" if prediction == 1 else "Real"
        processing_time = time.time() - start_time
        
        return PredictionResponse(
            classification=classification,
            confidence=round(confidence, 2),
            processing_time=round(processing_time, 3),
            timestamp=datetime.now().isoformat()
        )
    
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/flag")
def flag_post(flag_input: FlagInput):
    """
    Flag a suspicious post for review.
    Stores flagged post and sends feedback.
    """
    try:
        flagged_entry = {
            "description": flag_input.description[:100],  # store first 100 chars
            "reason": flag_input.reason,
            "comment": flag_input.comment,
            "email": flag_input.email,
            "timestamp": datetime.now().isoformat(),
            "id": len(flagged_posts) + 1
        }
        
        flagged_posts.append(flagged_entry)
        
        return {
            "status": "success",
            "message": "Thank you for flagging. Our team will review this post.",
            "flag_id": flagged_entry['id']
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Flag error: {str(e)}")

@app.get("/flagged-posts")
def get_flagged_posts():
    """
    Return all flagged posts (for admin review in future milestones).
    """
    return {
        "total_flagged": len(flagged_posts),
        "posts": flagged_posts
    }

# ===== Run server =====
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
