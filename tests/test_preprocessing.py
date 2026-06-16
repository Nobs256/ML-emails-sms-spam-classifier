import pytest
import pandas as pd
from src.preprocessing import clean_text, clean_dataframe

def test_clean_text_basic():
    text = "Buy cheap meds now!!! http://spam.com"
    cleaned = clean_text(text)
    assert "http" not in cleaned
    assert "meds" in cleaned
    assert cleaned == cleaned.lower()

def test_clean_text_empty():
    assert clean_text("") == ""
    assert clean_text(None) == ""

def test_clean_text_non_ascii():
    text = "Hello World 😊"
    cleaned = clean_text(text)
    assert "hello world" in cleaned
    assert "😊" not in cleaned

def test_clean_dataframe():
    df = pd.DataFrame({
        "label": ["spam", "ham"],
        "text": ["Get rich quick!", "Hey, how are you?"]
    })
    cleaned_df = clean_dataframe(df)
    assert "label_encoded" in cleaned_df.columns
    assert "text_length" in cleaned_df.columns
    assert "word_count" in cleaned_df.columns
    assert not cleaned_df["text"].isnull().any()