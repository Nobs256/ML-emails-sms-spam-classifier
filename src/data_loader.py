import pandas as pd
import requests
import io
import zipfile
import os
from config import RAW_DATA_DIR, COMBINED_RAW_CSV_PATH

def download_sms_spam() -> pd.DataFrame:
    """Loads or downloads the SMS Spam Collection dataset."""
    local_path = RAW_DATA_DIR / "SMSSpamCollection"
    
    if local_path.exists():
        print("Loading local SMS dataset...")
        df = pd.read_csv(local_path, sep='\t', names=["label", "text"])
        return df

    print("Downloading SMS dataset from UCI...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    try:
        r = requests.get(url)
        z = zipfile.ZipFile(io.BytesIO(r.content))
        # Extracting specifically the main data file
        with z.open('SMSSpamCollection') as f:
            df = pd.read_csv(f, sep='\t', names=["label", "text"])
        
        # Save a copy locally for future runs
        df.to_csv(local_path, sep='\t', index=False, header=False)
        return df
    except Exception as e:
        print(f"Warning: Failed to download SMS dataset: {e}")
        return pd.DataFrame(columns=["label", "text"])

def download_enron_dataset() -> pd.DataFrame:
    """Loads or downloads the Enron Email dataset."""
    local_path = RAW_DATA_DIR / "enron_spam_data.csv"
    
    if local_path.exists():
        print("Loading local Enron dataset...")
        df = pd.read_csv(local_path)
    else:
        print("Downloading Enron dataset from GitHub...")
        url = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.csv"
        try:
            df = pd.read_csv(url)
            df.to_csv(local_path, index=False)
        except Exception as e:
            print(f"Warning: Failed to download Enron dataset: {e}")
            return pd.DataFrame(columns=["label", "text"])

    # Mapping: Message -> text, Spam/Ham -> label
    df = df.rename(columns={"Message": "text", "Spam/Ham": "label"})
    
    # Normalize labels to lowercase
    df["label"] = df["label"].str.lower()
    
    # Drop rows where text is null
    df = df.dropna(subset=["text"])
    
    return df[["label", "text"]]

def load_combined_dataset() -> pd.DataFrame:
    """Combines SMS and Enron datasets into one unified DataFrame."""
    df_sms = download_sms_spam()
    df_enron = download_enron_dataset()

    if df_sms.empty and df_enron.empty:
        raise RuntimeError("No dataset could be loaded. Check internet connection or local files.")

    combined_df = pd.concat([df_sms, df_enron], axis=0).reset_index(drop=True)
    
    # Ensure final columns are correct
    combined_df = combined_df[["label", "text"]]
    
    # Summary Statistics
    total = len(combined_df)
    counts = combined_df["label"].value_counts()
    spam_count = counts.get("spam", 0)
    ham_count = counts.get("ham", 0)
    spam_ratio = (spam_count / total) * 100 if total > 0 else 0

    print("-" * 30)
    print("Dataset Summary:")
    print(f"  Total rows: {total}")
    print(f"  Spam count: {spam_count}")
    print(f"  Ham count : {ham_count}")
    print(f"  Spam ratio: {spam_ratio:.2f}%")
    print("-" * 30)

    # Save combined raw data
    combined_df.to_csv(COMBINED_RAW_CSV_PATH, index=False)
    print(f"Raw combined dataset saved to: {COMBINED_RAW_CSV_PATH}")

    return combined_df