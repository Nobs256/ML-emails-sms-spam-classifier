# Project Overview: Email Spam Detection System

## 1. Introduction
This project is a comprehensive Machine Learning solution designed to classify and manage email spam. It integrates a custom NLP pipeline with the Gmail API to provide real-time protection and batch processing capabilities.

## 2. System Architecture
The system is divided into four primary layers:

### A. Data Layer
*   **Sources:** Combines the UCI SMS Spam Collection and the Enron Email Dataset.
*   **Storage:** Raw data is stored in CSV/TSV formats, while processed data is persisted for rapid model iteration.

### B. Processing Layer (NLP Pipeline)
The system implements a 14-step cleaning process using `NLTK` and `Regex`:
1.  Normalization (Lowercasing)
2.  Sanitization (URL, Email, Phone, and HTML removal)
3.  Tokenization & Stopword Removal
4.  Lemmatization (Reducing words to their dictionary base)

### C. Modeling Layer
*   **Vectorization:** TF-IDF (Term Frequency-Inverse Document Frequency) with Unigrams and Bigrams.
*   **Imbalance Handling:** Utilizes **SMOTE** (Synthetic Minority Over-sampling Technique) to ensure the model isn't biased towards the more frequent 'Ham' class.
*   **Classifiers:** Employs an ensemble approach, comparing **Logistic Regression** and **Multinomial Naive Bayes**, selecting the model with the highest F1-Score.

### D. Integration Layer
*   **Gmail API:** Uses OAuth2 authentication to securely access user inboxes.
*   **Automation:** Capable of scanning unread messages and automatically applying the `SPAM` label to threats.

## 3. Data Flow
1.  **Ingestion:** `data_loader.py` fetches and merges raw datasets.
2.  **Transformation:** `preprocessing.py` converts raw text into clean tokens.
3.  **Optimization:** `train.py` builds the pipeline, handles class imbalance, and serializes the model.
4.  **Inference:** `predict.py` loads the cached model to classify new text inputs.
5.  **Action:** `main.py` provides the CLI interface for the user to trigger training or Gmail scans.

## 4. Key Performance Indicators (KPIs)
The model is evaluated based on:
*   **Precision:** Minimizing False Positives (preventing legitimate emails from being marked as spam).
*   **Recall:** Maximizing detections of actual spam.
*   **F1-Score:** The harmonic mean of Precision and Recall, used as our primary selection metric.

## 5. Security & Privacy
*   **Local Processing:** All email classification happens on the local machine.
*   **Credential Management:** Secrets and OAuth tokens are excluded from version control via `.gitignore`.
*   **Dry-Run Mode:** The Gmail integration defaults to a non-destructive mode for safety.

---
*Created by: Senior AI Engineer*