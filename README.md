# 📧 Email Spam Detection Classifier

An end-to-end Machine Learning pipeline to detect and filter spam emails, with direct Gmail integration.

## 🚀 Features
- **Hybrid Dataset:** Combined SMS and Enron email datasets for robust training.
- **Advanced NLP:** 14-step text cleaning process including lemmatization and URL removal.
- **Balanced Training:** Uses SMOTE to handle class imbalance.
- **Comparison:** Automatically compares Logistic Regression and Naive Bayes to pick the best model.
- **Gmail Integration:** Scan your inbox and automatically move detected spam to the Junk folder.
- **Interactive CLI:** Test individual email snippets directly from your terminal.

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd MLemailspam
   ```

2. **Set up environment:**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

3. **Configure Gmail API:**
   - Follow instructions in `credentials/README.md` to get your `credentials.json`.

4. **Environment Variables:**
   ```bash
   cp .env.example .env
   ```

## 📖 Usage

### 1. Train the Model
Download datasets, clean text, and train the classifier.
```bash
python main.py train
```

### 2. Interactive Prediction
Paste email content to see if it's flagged as spam.
```bash
python main.py predict
```

### 3. Scan Gmail
Check your unread emails for spam (dry run by default).
```bash
python main.py gmail
```
To actually move spam emails:
```bash
python main.py gmail --apply
```

## 🧪 Testing
Run the test suite using pytest:
```bash
pytest
```