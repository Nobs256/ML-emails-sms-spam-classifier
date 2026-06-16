import pytest
from src.predict import predict_email
from config import MODEL_PATH

@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model file not found. Run training first.")
def test_predict_spam():
    text = "Congratulations you won a million dollars click here to claim your prize"
    result = predict_email(text)
    assert result["label"] == "spam"
    assert "confidence" in result
    assert 0 <= result["confidence"] <= 1

@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model file not found. Run training first.")
def test_predict_ham():
    text = "Hi John, can we reschedule the meeting to 3pm? Let me know if that works for you."
    result = predict_email(text)
    assert result["label"] == "ham"
    assert result["label_encoded"] == 0

@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model file not found. Run training first.")
def test_predict_structure():
    text = "Test email"
    result = predict_email(text)
    keys = {"label", "label_encoded", "confidence", "spam_probability"}
    assert all(key in result for key in keys)