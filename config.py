# config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
CREDENTIALS_DIR = BASE_DIR / "credentials"

CLEANED_CSV_PATH = PROCESSED_DATA_DIR / "cleaned_emails.csv"
COMBINED_RAW_CSV_PATH = RAW_DATA_DIR / "combined_raw.csv"
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODELS_DIR / "spam_model.pkl"))
LABEL_ENCODER_PATH = Path(os.getenv("LABEL_ENCODER_PATH", MODELS_DIR / "label_encoder.pkl"))
MODEL_REPORT_PATH = MODELS_DIR / "model_report.txt"

GMAIL_CREDENTIALS_PATH = Path(os.getenv("GMAIL_CREDENTIALS_PATH", CREDENTIALS_DIR / "credentials.json"))
GMAIL_TOKEN_PATH = Path(os.getenv("GMAIL_TOKEN_PATH", CREDENTIALS_DIR / "token.json"))

# ── Gmail settings ────────────────────────────────────────────────────────────
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]
MAX_EMAILS_TO_SCAN = int(os.getenv("MAX_EMAILS_TO_SCAN", 50))
GMAIL_QUERY = "is:unread -in:spam"   # Fetch unread emails NOT already in spam

# ── Model hyperparameters ─────────────────────────────────────────────────────
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)          # Unigrams + bigrams
TFIDF_MIN_DF = 2
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ── NLTK resources ────────────────────────────────────────────────────────────
NLTK_RESOURCES = ["stopwords", "punkt", "wordnet", "averaged_perceptron_tagger"]

# ── Ensure output dirs exist ──────────────────────────────────────────────────
for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, CREDENTIALS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)