from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import pandas as pd
import pickle
import os
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification
import torch
import io
import json
from typing import Optional

# Import conversion functions
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../src/data"))
from convert_source_to_preprocessed import load_dataset, create_preprocessed_pairs

app = FastAPI(title="DeepX Sentiment Analysis API")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data lazily
df = None
data_path = os.path.join(os.path.dirname(__file__), "../../data/raw/DeepX_train.xlsx")

# Load model
model = None
tokenizer = None
vectorizer = None
clf = None
fast_local_path = os.path.join(os.path.dirname(__file__), "../../models/fast_local/best_model")
model_path = os.path.join(os.path.dirname(__file__), "../../models/final_transformer/best_model")
baseline_path = os.path.join(os.path.dirname(__file__), "../../models/baseline")

def load_model():
    global model, tokenizer, vectorizer, clf
    if model is None:
        chosen_path = None
        if os.path.exists(fast_local_path):
            chosen_path = fast_local_path
            print('Loading fast local model from', fast_local_path)
        elif os.path.exists(model_path):
            chosen_path = model_path
            print('Loading final transformer model from', model_path)

        if chosen_path is not None:
            try:
                tokenizer = XLMRobertaTokenizer.from_pretrained(chosen_path)
                model = XLMRobertaForSequenceClassification.from_pretrained(chosen_path).to(device)
                model.eval()
                print('XLM-R model loaded successfully from', chosen_path)
                return
            except Exception as e:
                print(f'Transformer model load failed ({chosen_path}): {e}')

        print('Falling back to baseline model')
        try:
            import joblib
            vectorizer = joblib.load(os.path.join(baseline_path, 'tfidf_vectorizer.pkl'))
            clf = joblib.load(os.path.join(baseline_path, 'svm_classifier.pkl'))
            print('Baseline model loaded successfully')
        except Exception as e2:
            print(f'No baseline model found: {e2}')
        model = None

def load_data():
    global df
    if df is None:
        try:
            df = pd.read_excel(data_path)
        except ImportError:
            # Fallback if openpyxl not available
            try:
                csv_path = data_path.replace('.xlsx', '.csv')
                df = pd.read_csv(csv_path)
            except FileNotFoundError:
                df = None
        except FileNotFoundError:
            df = None
    return df

# Placeholder for model loading
# Assume model is loaded here, e.g., model = load_model(model_path)

class ReviewInput(BaseModel):
    review_text: str
    business_category: str

class PredictionOutput(BaseModel):
    aspects: dict  # e.g., {"food": "positive", "service": "negative"}

@app.get("/")
def read_root():
    return {"message": "DeepX Sentiment Analysis API"}

@app.get("/categories")
def get_categories():
    data = load_data()
    if data is not None:
        categories = data['business_category'].unique().tolist()
        return {"categories": categories}

@app.post("/convert")
def convert_data(file: UploadFile = File(...), label_from_rating: Optional[bool] = False):
    """
    Convert uploaded data file to preprocessed format.
    Supports CSV, XLSX, JSON, TXT files.
    Returns the preprocessed data as JSON.
    """
    try:
        # Read file content
        content = file.file.read()
        
        # Create a temporary file-like object
        file_like = io.BytesIO(content)
        file_like.name = file.filename
        
        # Load dataset
        df = load_dataset(file_like)
        
        # Create preprocessed pairs
        preprocessed = create_preprocessed_pairs(df, label_from_rating=label_from_rating)
        
        # Convert to dict for JSON response
        result = preprocessed.to_dict(orient='records')
        
        return {"converted_data": result, "count": len(result)}
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Conversion failed: {str(e)}")
    return {"categories": ["مطعم", "كافيه", "صيدلية"]}  # Default Arabic categories

@app.get("/aspects")
def get_aspects():
    # Placeholder aspects
    return {"aspects": ["food", "service", "ambiance", "price", "delivery"]}

@app.post("/predict", response_model=PredictionOutput)
def predict_sentiment(input: ReviewInput):
    load_model()
    if model and tokenizer:
        aspects = ["food", "service", "ambiance", "price", "delivery"]
        predictions = {}
        for aspect in aspects:
            text = f"{input.review_text} [SEP] {aspect} [SEP] 3 [SEP] {input.business_category}"
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                pred = torch.argmax(logits, dim=1).item()
                sentiment = ['negative', 'neutral', 'positive'][pred]
                predictions[aspect] = sentiment
        return PredictionOutput(aspects=predictions)
    else:
        # Placeholder prediction logic
        prediction = {
            "food": "positive",
            "service": "neutral",
            "ambiance": "negative"
        }
        return PredictionOutput(aspects=prediction)