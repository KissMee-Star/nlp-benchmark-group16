"""
MSC Business Analytics – Text Analytics Group Project
Group 16: NLP Model Benchmarking

Structure followed exactly:
1. Data cleaning (Regular Expression)
2. Text preprocessing
3. Exploratory text analytics
4. Text representation: TF-IDF (Word embeddings / vectorisation)
5. Building models: Model 1 (Logistic Regression) & Model 2 (Linear SVM)
6. Model evaluation: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
7. Model comparison
8. Best model
9. Interpretation

Dataset: UCI Sentiment Labelled Sentences
(Amazon + IMDb + Yelp, 3,000 binary sentiment sentences)
"""

import pandas as pd
import numpy as np
import re
import warnings
import json
import joblib
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
DATA_DIR = Path(__file__).parent
RAW_CSV = DATA_DIR / "sentiment_data.csv"
OUTPUT_DIR = DATA_DIR

# ----------------------------------------------------------------------
# 1. DATA CLEANING – Regular Expression
# ----------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Clean raw sentence using regular expressions."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)          # URLs
    text = re.sub(r"\S+@\S+", "", text)                   # emails
    text = re.sub(r"\d+", "", text)                       # numbers
    text = re.sub(r"[^a-zA-Z\s!?\'\"]", " ", text)        # keep letters + basic punct
    text = re.sub(r"\s+", " ", text).strip()              # collapse whitespace
    return text


# ----------------------------------------------------------------------
# 2. TEXT PREPROCESSING
# ----------------------------------------------------------------------
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can't cannot could couldn't did didn't do does
doesn't doing don't down during each few for from further had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's
whom why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())


def preprocess(text: str) -> str:
    """Tokenise, remove stop-words, keep tokens longer than 2 characters."""
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


# ----------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------
def run_pipeline():
    print("=" * 70)
    print("GROUP 16 – NLP MODEL BENCHMARKING")
    print("=" * 70)

    # ----- Load -----
    df = pd.read_csv(RAW_CSV)
    print(f"\n[1] DATA CLEANING (Regular Expression)")
    print(f"    Raw shape: {df.shape}")
    print(f"    Label distribution:\n{df['label'].value_counts().to_string()}")

    df["cleaned"] = df["sentence"].apply(clean_text)
    print("\n    Sample after cleaning:")
    for i in range(2):
        print(f"      Orig : {df['sentence'].iloc[i][:70]}")
        print(f"      Clean: {df['cleaned'].iloc[i][:70]}")

    # ----- Preprocess -----
    print(f"\n[2] TEXT PREPROCESSING")
    df["processed"] = df["cleaned"].apply(preprocess)
    df = df[df["processed"].str.len() > 0].reset_index(drop=True)
    print(f"    Documents after removing empty: {len(df)}")

    # ----- EDA -----
    print(f"\n[3] EXPLORATORY TEXT ANALYTICS")
    print(f"    Total documents : {len(df)}")
    print(f"    Positive (1)    : {(df['label'] == 1).sum()}")
    print(f"    Negative (0)    : {(df['label'] == 0).sum()}")
    print("\n    By source:")
    print(df.groupby("source")["label"].value_counts().unstack(fill_value=0).to_string())

    df["char_len"] = df["cleaned"].str.len()
    df["word_len"] = df["processed"].str.split().str.len()
    print(f"\n    Mean chars : {df['char_len'].mean():.1f}  |  Median: {df['char_len'].median():.1f}")
    print(f"    Mean words : {df['word_len'].mean():.1f}  |  Median: {df['word_len'].median():.1f}")

    all_words = " ".join(df["processed"]).split()
    pos_words = " ".join(df.loc[df["label"] == 1, "processed"]).split()
    neg_words = " ".join(df.loc[df["label"] == 0, "processed"]).split()
    print(f"\n    Top 10 overall : {Counter(all_words).most_common(10)}")
    print(f"    Top 10 positive: {Counter(pos_words).most_common(10)}")
    print(f"    Top 10 negative: {Counter(neg_words).most_common(10)}")

    # ----- TF-IDF -----
    print(f"\n[4] TEXT REPRESENTATION – TF-IDF")
    X = df["processed"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    print(f"    Train matrix shape : {X_train_tfidf.shape}")
    print(f"    Vocabulary size    : {len(tfidf.vocabulary_)}")
    sparsity = 100 * (1 - X_train_tfidf.nnz / np.prod(X_train_tfidf.shape))
    print(f"    Sparsity           : {sparsity:.2f}%")

    # ----- Models -----
    print(f"\n[5] BUILDING MODELS")
    # Model 1 – Logistic Regression
    lr = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42)
    lr.fit(X_train_tfidf, y_train)
    y_pred_lr = lr.predict(X_test_tfidf)
    y_prob_lr = lr.predict_proba(X_test_tfidf)[:, 1]

    # Model 2 – Linear SVM
    svm = LinearSVC(C=1.0, max_iter=2000, random_state=42, dual=False)
    svm.fit(X_train_tfidf, y_train)
    y_pred_svm = svm.predict(X_test_tfidf)
    y_score_svm = svm.decision_function(X_test_tfidf)
    print("    Logistic Regression (Model 1) trained.")
    print("    Linear SVM          (Model 2) trained.")

    # ----- Evaluation -----
    print(f"\n[6] MODEL EVALUATION")

    def evaluate(name, y_true, y_pred, y_score):
        metrics = {
            "model": name,
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(precision_score(y_true, y_pred), 4),
            "recall": round(recall_score(y_true, y_pred), 4),
            "f1": round(f1_score(y_true, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_true, y_score), 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }
        print(f"\n    --- {name} ---")
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            print(f"      {k:12s}: {metrics[k]:.4f}")
        print(f"      Confusion Matrix:\n{np.array(metrics['confusion_matrix'])}")
        return metrics

    results_lr = evaluate("Logistic Regression (Model 1)", y_test, y_pred_lr, y_prob_lr)
    results_svm = evaluate("Linear SVM (Model 2)", y_test, y_pred_svm, y_score_svm)

    print("\n    Classification Report – Logistic Regression")
    print(classification_report(y_test, y_pred_lr, target_names=["Negative", "Positive"]))
    print("    Classification Report – Linear SVM")
    print(classification_report(y_test, y_pred_svm, target_names=["Negative", "Positive"]))

    # ----- Comparison & Best -----
    print(f"\n[7] MODEL COMPARISON")
    comparison = pd.DataFrame([results_lr, results_svm]).set_index("model")
    print(comparison[["accuracy", "precision", "recall", "f1", "roc_auc"]].to_string())

    best_name = comparison["f1"].idxmax()
    print(f"\n[8] BEST MODEL → {best_name} (highest F1-Score)")

    # ----- Interpretation -----
    print(f"\n[9] INTERPRETATION – Most influential features")
    feature_names = np.array(tfidf.get_feature_names_out())

    coef_lr = lr.coef_[0]
    top_pos_lr = feature_names[np.argsort(coef_lr)[-15:][::-1]].tolist()
    top_neg_lr = feature_names[np.argsort(coef_lr)[:15]].tolist()
    print("    LR – strongest POSITIVE indicators:", top_pos_lr)
    print("    LR – strongest NEGATIVE indicators:", top_neg_lr)

    coef_svm = svm.coef_[0]
    top_pos_svm = feature_names[np.argsort(coef_svm)[-15:][::-1]].tolist()
    top_neg_svm = feature_names[np.argsort(coef_svm)[:15]].tolist()
    print("    SVM – strongest POSITIVE indicators:", top_pos_svm)
    print("    SVM – strongest NEGATIVE indicators:", top_neg_svm)

    # ----- Persist artefacts -----
    joblib.dump(tfidf, OUTPUT_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(lr, OUTPUT_DIR / "model_lr.joblib")
    joblib.dump(svm, OUTPUT_DIR / "model_svm.joblib")

    metrics = {
        "lr": results_lr,
        "svm": results_svm,
        "best_model": best_name,
        "top_pos_lr": top_pos_lr,
        "top_neg_lr": top_neg_lr,
        "top_pos_svm": top_pos_svm,
        "top_neg_svm": top_neg_svm,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "vocab_size": int(len(tfidf.vocabulary_)),
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nArtefacts saved: tfidf_vectorizer.joblib | model_lr.joblib | model_svm.joblib | metrics.json")
    print("=" * 70)
    print("Pipeline finished successfully.")
    return metrics


if __name__ == "__main__":
    run_pipeline()
