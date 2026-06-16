import joblib
from src.preprocessing import clean_text
from config import MODEL_PATH
from tqdm import tqdm

# Module-level cache for the model
_model = None

def load_model():
    """Loads the model from disk and caches it in memory."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                "Please run training first using 'python main.py train'."
            )
        _model = joblib.load(MODEL_PATH)
    return _model

def predict_email(text: str) -> dict:
    """
    Cleans and classifies a single email body.
    
    Returns:
        dict: Contains label, encoded label, confidence, and spam probability.
    """
    model = load_model()
    cleaned_text = clean_text(text)
    
    # Get prediction and probabilities
    prediction = model.predict([cleaned_text])[0]
    probabilities = model.predict_proba([cleaned_text])[0]
    
    # Map prediction back to labels
    label = "spam" if prediction == 1 else "ham"
    spam_prob = probabilities[1]
    confidence = probabilities[prediction]
    
    return {
        "label": label,
        "label_encoded": int(prediction),
        "confidence": float(confidence),
        "spam_probability": float(spam_prob),
    }

def predict_batch(texts: list[str]) -> list[dict]:
    """Classifies a list of emails with a progress bar."""
    # We load the model once before the loop to ensure it's cached
    load_model()
    return [predict_email(t) for t in tqdm(texts, desc="Classifying batch")]