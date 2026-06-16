import re
import pandas as pd
import nltk
from tqdm import tqdm
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from config import NLTK_RESOURCES, CLEANED_CSV_PATH
from src.data_loader import load_combined_dataset

# Silently download required NLTK resources
for resource in NLTK_RESOURCES:
    nltk.download(resource, quiet=True)

def clean_text(text: str) -> str:
    """Applies 14 cleaning steps to raw text in specific order."""
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()
    # 2. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    # 3. Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    # 4. Remove phone numbers
    text = re.sub(r'\b\d[\d\s\-\(\)]{7,}\d\b', ' ', text)
    # 5. Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # 6. Replace non-ASCII with space
    text = text.encode("ascii", "ignore").decode("ascii")
    # 7. Remove punctuation (keep only [a-z0-9\s])
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # 8. Tokenize
    tokens = word_tokenize(text)
    # 9. Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    # 10. Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    # 11. Remove tokens with length < 2
    tokens = [t for t in tokens if len(t) >= 2]
    # 12. Join tokens back
    text = " ".join(tokens)
    # 13. Strip leading/trailing whitespace
    text = text.strip()
    # 14. Return cleaned string
    return text

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans the dataset, generates features, and saves the result."""
    initial_rows = len(df)
    
    # Drop rows where text is null or empty string
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    
    # Apply clean_text using tqdm progress bar
    tqdm.pandas(desc="Cleaning emails")
    df["text"] = df["text"].progress_apply(clean_text)
    
    # Drop rows where cleaned text becomes empty
    df = df[df["text"].str.strip() != ""]
    
    # Encode label: spam -> 1, ham -> 0
    df["label_encoded"] = df["label"].map({"spam": 1, "ham": 0})
    
    # Add metadata columns
    df["text_length"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()
    
    final_rows = len(df)
    dropped_rows = initial_rows - final_rows
    
    print(f"\nCleaning Stats:")
    print(f"  Rows before : {initial_rows}")
    print(f"  Rows after  : {final_rows}")
    print(f"  Rows dropped: {dropped_rows}")

    # Ensure processed directory exists and save
    CLEANED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED_CSV_PATH, index=False)
    
    return df

def load_cleaned_data() -> pd.DataFrame:
    """Loads processed data from disk or runs the cleaning pipeline if missing."""
    if CLEANED_CSV_PATH.exists():
        return pd.read_csv(CLEANED_CSV_PATH)
    
    print("Cleaned data not found. Initializing cleaning pipeline...")
    return clean_dataframe(load_combined_dataset())