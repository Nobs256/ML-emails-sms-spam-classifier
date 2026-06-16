import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report, 
                             roc_auc_score, roc_curve)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from tabulate import tabulate

from config import (TEST_SIZE, RANDOM_STATE, TFIDF_MAX_FEATURES, 
                    TFIDF_NGRAM_RANGE, TFIDF_MIN_DF, MODEL_PATH, 
                    MODEL_REPORT_PATH, MODELS_DIR)
from src.preprocessing import load_cleaned_data

def plot_evaluation(pipeline, X_test, y_test):
    """Generates and saves model evaluation plots."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # 1. Confusion Matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(MODELS_DIR / "confusion_matrix.png")
    plt.close()

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.savefig(MODELS_DIR / "roc_curve.png")
    plt.close()

    # 3. Top Features (Assuming Logistic Regression)
    clf = pipeline.named_steps['clf']
    tfidf = pipeline.named_steps['tfidf']
    feature_names = tfidf.get_feature_names_out()

    if isinstance(clf, (LogisticRegression, MultinomialNB)):
        if isinstance(clf, LogisticRegression):
            coeffs = clf.coef_[0]
        else:  # MultinomialNB
            # For NB, we use the difference in log-probabilities as a proxy for feature importance
            coeffs = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
            
        feat_importances = pd.Series(coeffs, index=feature_names)
        
        # Top Spam Words
        plt.figure(figsize=(10, 8))
        feat_importances.nlargest(20).plot(kind='barh', color='salmon')
        plt.title(f'Top 20 Features for Spam ({clf.__class__.__name__})')
        plt.savefig(MODELS_DIR / "top_spam_words.png")
        plt.close()

        # Top Ham Words
        plt.figure(figsize=(10, 8))
        feat_importances.nsmallest(20).abs().plot(kind='barh', color='skyblue')
        plt.title(f'Top 20 Features for Ham ({clf.__class__.__name__})')
        plt.savefig(MODELS_DIR / "top_ham_words.png")
        plt.close()

def train_model():
    """Trains multiple models, compares them, and saves the best one."""
    df = load_cleaned_data()
    X = df["text"].astype(str)
    y = df["label_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Define vectorizer
    tfidf = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=True,
        strip_accents='unicode'
    )

    # Candidate Models
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE),
        "MultinomialNB": MultinomialNB()
    }

    best_f1 = 0
    best_pipeline = None
    comparison_data = []

    for name, clf in models.items():
        pipeline = ImbPipeline([
            ("tfidf", tfidf),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", clf)
        ])
        
        # Cross-validation
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='f1')
        mean_f1 = cv_scores.mean()
        
        # Final fit and test evaluation
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        metrics = {
            "Model": name,
            "CV_F1": f"{mean_f1:.4f}",
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred)
        }
        comparison_data.append(metrics)

        if metrics["F1"] > best_f1:
            best_f1 = metrics["F1"]
            best_pipeline = pipeline

    # Print comparison table
    print("\nModel Comparison:")
    print(tabulate(comparison_data, headers="keys", tablefmt="grid"))

    # Save best model
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\nBest model ({best_pipeline.named_steps['clf'].__class__.__name__}) saved → {MODEL_PATH}")

    # Generate and save report
    y_pred = best_pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=["ham", "spam"])
    with open(MODEL_REPORT_PATH, "w") as f:
        f.write("Model Evaluation Report\n")
        f.write("="*30 + "\n")
        f.write(report)
    
    # Plots
    plot_evaluation(best_pipeline, X_test, y_test)

    return best_pipeline, {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred)
    }