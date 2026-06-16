# 📧 Email Spam Detection Classifier — AI Agent Build Spec

> **For AI Agents (e.g., GitHub Copilot, Cursor, Claude Dev):**
> Read this entire document before writing any code.
> Follow each phase in order. Do not skip steps.
> Every file path, function name, and dependency is intentional.

---

## 📁 Final Project Structure

Build the project to match this exact layout:

```
spam-detector/
│
├── data/
│   ├── raw/                        # Downloaded raw datasets go here
│   │   └── .gitkeep
│   ├── processed/
│   │   ├── cleaned_emails.csv      # Output of cleaning step
│   │   └── .gitkeep
│   └── README.md                   # Describes dataset sources
│
├── models/
│   ├── spam_model.pkl              # Trained sklearn pipeline (TF-IDF + classifier)
│   ├── label_encoder.pkl           # Label encoder (spam=1, ham=0)
│   └── model_report.txt            # Classification report saved to disk
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Downloads and loads datasets
│   ├── preprocessing.py            # Text cleaning functions
│   ├── train.py                    # Model training + evaluation
│   ├── predict.py                  # Single-email prediction helper
│   └── gmail_integration.py       # Gmail API fetch + label logic
│
├── notebooks/
│   └── exploration.ipynb           # EDA notebook (optional but helpful)
│
├── credentials/
│   ├── .gitkeep
│   └── README.md                   # Instructs user to place credentials.json here
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_predict.py
│   └── test_gmail.py
│
├── .env.example                    # Template for environment variables
├── .gitignore                      # Must exclude credentials/, models/*.pkl, data/raw/
├── requirements.txt
├── setup.py
├── config.py                       # Central config (paths, model params, Gmail scopes)
├── main.py                         # CLI entrypoint: train | predict | run-gmail
└── README.md                       # Full user-facing setup guide
```

---

## ⚙️ Phase 0 — Project Bootstrap

### 0.1 Create the folder structure

Create every folder and file listed above. For empty folders, add a `.gitkeep` file.

### 0.2 Create `requirements.txt`

```txt
# Data & ML
pandas>=2.2.3
numpy>=2.1.2
scikit-learn>=1.5.2
nltk==3.8.1
imbalanced-learn>=0.13.0
joblib==1.4.2
matplotlib==3.9.0
seaborn==0.13.2
wordcloud==1.9.3

# Gmail API
google-auth==2.29.0
google-auth-oauthlib==1.2.0
google-auth-httplib2==0.2.0
google-api-python-client==2.127.0

# Utilities
python-dotenv==1.0.1
tqdm==4.66.4
colorama==0.4.6
tabulate==0.9.0

# Testing
pytest==8.2.0
pytest-mock==3.14.0
```

### 0.3 Create `setup.py`

```python
from setuptools import setup, find_packages

setup(
    name="spam-detector",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.9",
)
```

### 0.4 Create `.gitignore`

```
# Secrets & credentials
credentials/credentials.json
credentials/token.json
.env

# Model artifacts (regeneratable)
models/*.pkl

# Raw data
data/raw/

# Python
__pycache__/
*.pyc
.pytest_cache/
dist/
*.egg-info/

# Notebooks
.ipynb_checkpoints/
```

### 0.5 Create `.env.example`

```env
# Copy this file to .env and fill in values
GMAIL_CREDENTIALS_PATH=credentials/credentials.json
GMAIL_TOKEN_PATH=credentials/token.json
MODEL_PATH=models/spam_model.pkl
LABEL_ENCODER_PATH=models/label_encoder.pkl
MAX_EMAILS_TO_SCAN=50
```

---

## ⚙️ Phase 1 — Central Configuration (`config.py`)

Create `config.py` in the project root. This is the single source of truth for all paths and parameters.

```python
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
```

---

## ⚙️ Phase 2 — Dataset Loading (`src/data_loader.py`)

### Dataset Strategy

Use **two datasets** combined for better coverage:

| Dataset | Source | Format | Size |
|---|---|---|---|
| SMS Spam Collection | UCI ML Repository | TSV | ~5,574 messages |
| Enron Email Dataset (subset) | Kaggle / GitHub mirror | CSV | ~33,716 emails |

### Implementation

Build `src/data_loader.py` with the following functions:

#### `download_sms_spam() -> pd.DataFrame`
- Download from: `https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip`
- Extract the ZIP in memory
- Parse the TSV (tab-separated): columns are `label` and `text`
- Return DataFrame with columns: `["label", "text"]`
- `label` values: `"spam"` or `"ham"`

#### `download_enron_dataset() -> pd.DataFrame`
- Download from this GitHub mirror (no login required):
  `https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.csv`
- Columns to use: `Message` → rename to `text`, `Spam/Ham` → rename to `label`
- Normalize `label` to lowercase: `"spam"` or `"ham"`
- Drop rows where `text` is null

#### `load_combined_dataset() -> pd.DataFrame`
- Call both download functions
- Concatenate into one DataFrame
- Reset index
- Ensure final columns are exactly: `["label", "text"]`
- Print dataset summary: total rows, spam count, ham count, spam ratio
- Save raw combined CSV to `data/raw/combined_raw.csv`
- Return the DataFrame

#### Error handling
- Wrap each download in try/except
- If a download fails, print a warning and continue with the other dataset
- If both fail, raise `RuntimeError("No dataset could be loaded. Check internet connection.")`

---

## ⚙️ Phase 3 — Text Preprocessing (`src/preprocessing.py`)

### NLTK Setup

At module load time, download required NLTK resources silently:

```python
import nltk
from config import NLTK_RESOURCES

for resource in NLTK_RESOURCES:
    nltk.download(resource, quiet=True)
```

### Functions to implement

#### `clean_text(text: str) -> str`
Apply all of the following in this exact order:
1. Lowercase the entire string
2. Remove URLs: regex pattern `r'https?://\S+|www\.\S+'`
3. Remove email addresses: regex `r'\S+@\S+'`
4. Remove phone numbers: regex `r'\b\d[\d\s\-\(\)]{7,}\d\b'`
5. Remove HTML tags: regex `r'<[^>]+>'`
6. Replace non-ASCII with space
7. Remove punctuation (keep only `[a-z0-9\s]`)
8. Tokenize with `nltk.word_tokenize()`
9. Remove stopwords using `nltk.corpus.stopwords.words('english')`
10. Lemmatize each token with `WordNetLemmatizer`
11. Remove tokens with length < 2
12. Join tokens back with a single space
13. Strip leading/trailing whitespace
14. Return cleaned string

#### `clean_dataframe(df: pd.DataFrame) -> pd.DataFrame`
- Accept a DataFrame with columns `["label", "text"]`
- Drop rows where `text` is null or empty string
- Apply `clean_text()` to `text` column using `tqdm` progress bar
- Drop rows where cleaned text becomes empty
- Encode `label`: `spam → 1`, `ham → 0` in a new column `label_encoded`
- Add a `text_length` column: length of cleaned text
- Add a `word_count` column: number of words in cleaned text
- Save cleaned DataFrame to `CLEANED_CSV_PATH`
- Print stats: rows before, rows after, rows dropped
- Return cleaned DataFrame

#### `load_cleaned_data() -> pd.DataFrame`
- If `CLEANED_CSV_PATH` exists, load and return it
- Otherwise call `clean_dataframe(load_combined_dataset())`
- Return the DataFrame

---

## ⚙️ Phase 4 — Model Training (`src/train.py`)

### `train_model() -> tuple[Pipeline, dict]`

Build and train an sklearn Pipeline. Follow these steps exactly:

#### Step 1: Load data
```python
from src.preprocessing import load_cleaned_data
df = load_cleaned_data()
X = df["text"]
y = df["label_encoded"]
```

#### Step 2: Train/test split
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
```

#### Step 3: Handle class imbalance
Use `imblearn.over_sampling.SMOTE` on the TF-IDF matrix (apply SMOTE after vectorizing inside a cross-val loop, OR use `imblearn.pipeline.Pipeline`). If SMOTE is too slow for the dataset size, use `class_weight='balanced'` in the classifier instead and add a comment explaining the choice.

#### Step 4: Build the Pipeline
```python
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

pipeline = ImbPipeline([
    ("tfidf", TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=True,
        strip_accents='unicode',
    )),
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("clf", LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        C=1.0,
    ))
])
```

> **Note to agent:** Also implement a `MultinomialNB` variant as a comparison. Train both, compare accuracy and F1, save only the better model. Print a comparison table.

#### Step 5: Cross-validation
```python
from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='f1')
print(f"Cross-val F1 scores: {cv_scores}")
print(f"Mean CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
```

#### Step 6: Fit final model and evaluate
```python
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
```

#### Step 7: Metrics to compute and print
- `accuracy_score`
- `precision_score(average='binary')`
- `recall_score(average='binary')`
- `f1_score(average='binary')`
- `confusion_matrix` — print as formatted table
- Full `classification_report` with labels `["ham", "spam"]`
- ROC AUC score using `predict_proba`

#### Step 8: Save model artifacts
```python
import joblib
joblib.dump(pipeline, MODEL_PATH)
print(f"Model saved → {MODEL_PATH}")
```

Also save the classification report text to `MODEL_REPORT_PATH`.

#### Step 9: Return value
Return a tuple: `(trained_pipeline, metrics_dict)` where `metrics_dict` contains all computed metric values.

### `plot_evaluation(pipeline, X_test, y_test)`

Create and save the following plots to `models/`:
1. `confusion_matrix.png` — heatmap via seaborn
2. `roc_curve.png` — ROC curve with AUC score annotated
3. `top_spam_words.png` — bar chart of top 20 TF-IDF features for spam class
4. `top_ham_words.png` — bar chart of top 20 TF-IDF features for ham class

For the feature importance plots, extract coefficients from the `LogisticRegression` step and map them back to TF-IDF feature names.

---

## ⚙️ Phase 5 — Prediction Module (`src/predict.py`)

### `load_model() -> Pipeline`
- Load model from `MODEL_PATH` using `joblib.load()`
- Raise `FileNotFoundError` with helpful message if model not found
- Cache the loaded model in a module-level variable `_model` (don't reload on every call)

### `predict_email(text: str) -> dict`
```python
def predict_email(text: str) -> dict:
    """
    Returns:
        {
            "label": "spam" | "ham",
            "label_encoded": 1 | 0,
            "confidence": float,          # probability of predicted class
            "spam_probability": float,    # always the probability of spam
        }
    """
```
Steps:
1. Load model (from cache)
2. Clean `text` using `clean_text()` from `preprocessing.py`
3. Run `pipeline.predict([cleaned_text])`
4. Run `pipeline.predict_proba([cleaned_text])`
5. Build and return the result dict above

### `predict_batch(texts: list[str]) -> list[dict]`
- Apply `predict_email()` to a list of texts
- Use `tqdm` for progress display
- Return list of result dicts

---

## ⚙️ Phase 6 — Gmail Integration (`src/gmail_integration.py`)

### Authentication: `get_gmail_service()`

```python
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from config import GMAIL_SCOPES, GMAIL_CREDENTIALS_PATH, GMAIL_TOKEN_PATH

def get_gmail_service():
    """
    Authenticates via OAuth2 and returns an authorized Gmail API service.
    - Loads token from GMAIL_TOKEN_PATH if it exists and is valid
    - Refreshes expired token automatically
    - Opens browser for first-time OAuth login if no valid token
    - Saves token to GMAIL_TOKEN_PATH after login
    """
```

Implement using the standard Google OAuth2 flow:
1. Check if `token.json` exists → load `Credentials.from_authorized_user_file()`
2. If credentials expired and refresh token available → call `creds.refresh(Request())`
3. If no valid credentials → run `InstalledAppFlow.from_client_secrets_file(...).run_local_server(port=0)`
4. Save refreshed/new token to `GMAIL_TOKEN_PATH`
5. Return `build('gmail', 'v1', credentials=creds)`

### Email Fetching: `fetch_unread_emails(service, max_results: int) -> list[dict]`

```python
def fetch_unread_emails(service, max_results: int = MAX_EMAILS_TO_SCAN) -> list[dict]:
    """
    Returns list of dicts:
    [
        {
            "id": str,
            "thread_id": str,
            "subject": str,
            "sender": str,
            "snippet": str,
            "body": str,       # plain text body, decoded from base64
            "date": str,
        },
        ...
    ]
    """
```

Implementation notes:
- Use `service.users().messages().list(userId='me', q=GMAIL_QUERY, maxResults=max_results)`
- For each message ID, call `.get(userId='me', id=..., format='full')`
- Extract `subject`, `from`, `date` from `payload.headers`
- Extract body: handle both `payload.body.data` (simple) and `payload.parts` (multipart)
- For multipart messages, recursively find `text/plain` parts
- Decode base64url body with `base64.urlsafe_b64decode(...).decode('utf-8', errors='replace')`
- If body is empty, use `snippet` as fallback
- Skip messages that raise exceptions (log the error, continue)

### Email Labeling: `mark_as_spam(service, message_id: str)`

```python
def mark_as_spam(service, message_id: str):
    """
    Moves email to Gmail SPAM folder.
    Adds SPAM label, removes INBOX label.
    """
    service.users().messages().modify(
        userId='me',
        id=message_id,
        body={
            'addLabelIds': ['SPAM'],
            'removeLabelIds': ['INBOX']
        }
    ).execute()
```

### Main Scanning Function: `scan_inbox(dry_run: bool = True) -> dict`

```python
def scan_inbox(dry_run: bool = True) -> dict:
    """
    Full pipeline: authenticate → fetch → classify → optionally label.

    Args:
        dry_run: If True, only predict but do NOT modify any emails in Gmail.
                 Always default to True for safety.

    Returns:
        {
            "total_scanned": int,
            "spam_detected": int,
            "ham_detected": int,
            "spam_emails": [{"id", "subject", "sender", "spam_probability"}, ...],
            "dry_run": bool,
        }
    """
```

Steps:
1. Call `get_gmail_service()`
2. Call `fetch_unread_emails(service)`
3. For each email, call `predict_email(email["body"])`
4. If prediction is spam AND `dry_run=False` → call `mark_as_spam(service, email["id"])`
5. Print a formatted table of results using `tabulate`
6. Return the results dict

---

## ⚙️ Phase 7 — CLI Entrypoint (`main.py`)

Build a command-line interface with three commands:

```
python main.py train           # Run data download + clean + train + evaluate
python main.py predict         # Interactive: type/paste an email, get prediction
python main.py gmail           # Scan Gmail inbox (dry-run by default)
python main.py gmail --apply   # Scan Gmail inbox AND move spam to spam folder
```

### Implementation

Use Python's `argparse`:

```python
import argparse
import sys
from colorama import Fore, Style, init

init(autoreset=True)

def cmd_train(args):
    print(Fore.CYAN + "=== Phase 1: Loading & Cleaning Dataset ===")
    from src.preprocessing import load_cleaned_data
    df = load_cleaned_data()
    print(Fore.GREEN + f"Dataset ready: {len(df)} emails")

    print(Fore.CYAN + "\n=== Phase 2: Training Model ===")
    from src.train import train_model, plot_evaluation
    from sklearn.model_selection import train_test_split
    from config import TEST_SIZE, RANDOM_STATE
    pipeline, metrics = train_model()
    print(Fore.GREEN + f"\nTraining complete!")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  F1 Score : {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")

def cmd_predict(args):
    print(Fore.CYAN + "=== Email Spam Predictor ===")
    print("Type or paste an email body. Enter a blank line when done. Type 'quit' to exit.\n")
    from src.predict import predict_email
    while True:
        print(Fore.YELLOW + "Email body (blank line to submit):")
        lines = []
        while True:
            line = input()
            if line.lower() == 'quit':
                sys.exit(0)
            if line == "":
                break
            lines.append(line)
        text = "\n".join(lines)
        if not text.strip():
            continue
        result = predict_email(text)
        color = Fore.RED if result["label"] == "spam" else Fore.GREEN
        print(color + f"\nResult: {result['label'].upper()}")
        print(f"  Spam probability : {result['spam_probability']:.2%}")
        print(f"  Confidence       : {result['confidence']:.2%}\n")

def cmd_gmail(args):
    dry_run = not args.apply
    mode = "DRY RUN (no changes will be made)" if dry_run else "LIVE MODE — spam will be moved!"
    print(Fore.CYAN + f"=== Gmail Spam Scan — {mode} ===\n")
    if not dry_run:
        confirm = input(Fore.RED + "Are you sure you want to modify emails? (yes/no): ")
        if confirm.lower() != 'yes':
            print("Aborted.")
            sys.exit(0)
    from src.gmail_integration import scan_inbox
    results = scan_inbox(dry_run=dry_run)
    print(Fore.GREEN + f"\nScan complete.")
    print(f"  Total scanned : {results['total_scanned']}")
    print(f"  Spam detected : {results['spam_detected']}")
    print(f"  Ham detected  : {results['ham_detected']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Email Spam Detector CLI")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("train", help="Download data, clean, and train model")
    subparsers.add_parser("predict", help="Interactively predict spam for pasted email text")

    gmail_parser = subparsers.add_parser("gmail", help="Scan Gmail inbox for spam")
    gmail_parser.add_argument("--apply", action="store_true",
                              help="Actually move spam emails (default: dry run)")

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "predict":
        cmd_predict(args)
    elif args.command == "gmail":
        cmd_gmail(args)
    else:
        parser.print_help()
```

---

## ⚙️ Phase 8 — Tests (`tests/`)

### `tests/test_preprocessing.py`

Write `pytest` unit tests for:
- `clean_text("Buy cheap meds now!!! http://spam.com")` → assert no URLs, lowercase, no punctuation
- `clean_text("")` → returns `""`
- `clean_text("Hello World")` → returns non-empty string
- `clean_dataframe(df)` with mock DataFrame → assert columns `text`, `label`, `label_encoded` exist
- `clean_dataframe(df)` → assert no null values in `text` column

### `tests/test_predict.py`

Write tests for:
- `predict_email("Congratulations you won a million dollars click here")` → label is `"spam"`
- `predict_email("Hi John, can we reschedule the meeting to 3pm?")` → label is `"ham"`
- `predict_email(text)` return dict has keys: `label`, `confidence`, `spam_probability`
- `predict_email(text)` confidence is between 0 and 1
- Skip test with `pytest.mark.skipif` if model file does not exist

### `tests/test_gmail.py`

Write tests using `unittest.mock.MagicMock` for:
- `fetch_unread_emails(mock_service)` → returns list of dicts with required keys
- `mark_as_spam(mock_service, "msg123")` → verifies `.modify()` is called with correct label IDs
- `scan_inbox(dry_run=True)` → verifies `mark_as_spam` is NOT called even if spam detected
- Mock the Gmail API service; do not make real API calls in tests

---

## ⚙️ Phase 9 — Documentation

### `README.md` (root)

Write a user-facing README with these sections:

1. **Overview** — what the project does
2. **Requirements** — Python 3.9+, pip
3. **Installation**
   ```bash
   git clone <repo>
   cd spam-detector
   pip install -r requirements.txt
   pip install -e .
   ```
4. **Training the Model**
   ```bash
   python main.py train
   ```
5. **Predicting Spam (interactive)**
   ```bash
   python main.py predict
   ```
6. **Gmail Integration Setup** — step-by-step:
   - Go to [Google Cloud Console](https://console.cloud.google.com)
   - Create project → Enable Gmail API
   - OAuth consent screen → Desktop app credentials
   - Download `credentials.json` → place in `credentials/` folder
   - First run opens browser for Google sign-in
7. **Scanning Gmail**
   ```bash
   python main.py gmail           # Dry run — see what would be flagged
   python main.py gmail --apply   # Actually move spam emails
   ```
8. **Project Structure** — reference to the tree above
9. **Privacy Note** — all processing is local, emails never leave the machine

### `data/README.md`

Describe the two datasets: SMS Spam Collection and Enron subset — their sources, licenses, and sizes.

### `credentials/README.md`

Write step-by-step instructions for getting `credentials.json` from Google Cloud Console.

---

## ✅ Agent Checklist

Before marking this project as complete, verify each item:

- [ ] All folders and files in the project structure exist
- [ ] `requirements.txt` is complete and pinned
- [ ] `config.py` uses `pathlib.Path` throughout — no hardcoded strings
- [ ] `data_loader.py` handles download failures gracefully
- [ ] `preprocessing.py` applies all 13 cleaning steps in `clean_text()`
- [ ] `train.py` trains and compares at least 2 classifiers
- [ ] `train.py` prints cross-validation scores before final fit
- [ ] `train.py` saves model and report to `models/`
- [ ] `predict.py` caches the loaded model (no redundant disk reads)
- [ ] `gmail_integration.py` handles multipart email bodies
- [ ] `gmail_integration.py` defaults `dry_run=True` for safety
- [ ] `main.py` CLI works for all three commands
- [ ] All tests in `tests/` pass with `pytest`
- [ ] `.gitignore` excludes `credentials.json`, `token.json`, `*.pkl`, `data/raw/`
- [ ] `README.md` has complete Gmail setup instructions
- [ ] No API keys or secrets are hardcoded anywhere in source files

---

## 🚨 Important Notes for the Agent

1. **Never hardcode credentials.** All secrets come from `.env` or the `credentials/` folder.
2. **`dry_run=True` is the default** in `scan_inbox()`. The agent must not change this default.
3. **SMOTE requires dense arrays.** If using SMOTE with TF-IDF (sparse), convert with `.toarray()` or use `imblearn.pipeline.Pipeline` which handles this internally.
4. **Gmail API scopes.** The scope `gmail.modify` is needed to move emails to spam. If only predicting, use `gmail.readonly` in tests to reduce required permissions.
5. **Token refresh.** The OAuth token in `token.json` expires. The `get_gmail_service()` function must handle refresh automatically.
6. **Multipart emails.** Many real Gmail emails are multipart MIME. The body extraction must recursively walk `payload.parts` to find `text/plain` content.
7. **Install order matters.** `imblearn` depends on `scikit-learn`. Install `scikit-learn` first.
8. **NLTK data** must be downloaded before any preprocessing runs. This is handled in `preprocessing.py` at import time.
9. **`setup.py`** must be installed with `pip install -e .` for `src.*` imports to work across the project.
