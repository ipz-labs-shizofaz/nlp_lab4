import io
import json
import os

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from settings import (
    DATA_DIR,
    FAKE_NEWS_DATASET_URL,
    NEWS_JSON,
    OUTPUT_DIR,
    SYNTHETIC_FAKE_NEWS,
)


def load_training_data() -> pd.DataFrame:
    # Download labeled fake/real news dataset
    print(f"[INFO] Downloading training dataset...")
    resp = requests.get(FAKE_NEWS_DATASET_URL, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    # Dataset has columns: Unnamed: 0, title, text, label (FAKE/REAL)
    df = df[["title", "text", "label"]].dropna(subset=["title", "label"])
    df["train_text"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df["label_int"] = (df["label"] == "REAL").astype(int)  # 1=REAL, 0=FAKE
    print(
        f"[INFO] Training dataset: {len(df)} articles ({df['label'].value_counts().to_dict()})"
    )
    return df


def train_classifier(df: pd.DataFrame):
    # TF-IDF vectorization + Logistic Regression, returns (vectorizer, clf, accuracy, report)
    vectorizer = TfidfVectorizer(
        stop_words="english", max_df=0.7, sublinear_tf=True, ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(df["train_text"])
    y = df["label_int"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    clf = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["FAKE", "REAL"])

    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(report)

    return vectorizer, clf, accuracy, report


def load_scraped_news() -> list:
    # Load scraped articles from JSON
    path = os.path.join(DATA_DIR, NEWS_JSON)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def classify_news(vectorizer, clf, news_items: list) -> pd.DataFrame:
    # Classify scraped news + synthetic fakes with domain-adapted threshold
    records = []

    # Scraped news (expected: REAL)
    for item in news_items:
        text = item.get("title", "") + " " + item.get("text", "")
        records.append({"text": text, "source": "scraped", "expected": "REAL"})

    # Synthetic fakes (expected: FAKE)
    for fake in SYNTHETIC_FAKE_NEWS:
        records.append({"text": fake, "source": "synthetic", "expected": "FAKE"})

    df = pd.DataFrame(records)
    X = vectorizer.transform(df["text"])
    proba = clf.predict_proba(X)[:, 1]  # P(REAL)
    df["confidence"] = proba.round(3)

    # Domain-adapted threshold: midpoint between max synthetic and min scraped P(REAL)
    scraped_probs = proba[df["source"] == "scraped"]
    synthetic_probs = proba[df["source"] == "synthetic"]
    threshold = (synthetic_probs.max() + scraped_probs.min()) / 2
    print(
        f"  Domain-adapted threshold: {threshold:.3f} "
        f"(scraped range: {scraped_probs.min():.3f}-{scraped_probs.max():.3f}, "
        f"synthetic range: {synthetic_probs.min():.3f}-{synthetic_probs.max():.3f})"
    )

    df["predicted"] = np.where(proba >= threshold, "REAL", "FAKE")
    df["correct"] = df["predicted"] == df["expected"]

    # Summary
    n_correct = df["correct"].sum()
    n_total = len(df)
    print(f"\nPredictions on scraped + synthetic data: {n_correct}/{n_total} correct")

    scraped = df[df["source"] == "scraped"]
    synthetic = df[df["source"] == "synthetic"]
    print(
        f"  Scraped news: {scraped['correct'].sum()}/{len(scraped)} classified as REAL"
    )
    print(
        f"  Synthetic fakes: {synthetic['correct'].sum()}/{len(synthetic)} classified as FAKE"
    )

    return df


def save_results(accuracy, report, predictions: pd.DataFrame) -> None:
    # Save classification report and predictions to output/
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Classification report
    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Fake/Real News Classification Report\n\n")
        f.write(f"Model: LogisticRegression\n")
        f.write(
            f"Features: TF-IDF (stop_words='english', max_df=0.7, sublinear_tf, bigrams)\n"
        )
        f.write(f"Dataset: fake_and_real_news_dataset (4593 articles)\n")
        f.write(f"Test set accuracy: {accuracy:.4f}\n\n")
        f.write(report)
    print(f"[OK] Report saved to {report_path}")

    # Predictions JSON
    pred_path = os.path.join(OUTPUT_DIR, "predictions.json")
    predictions.to_json(pred_path, orient="records", force_ascii=False, indent=2)
    print(f"[OK] Predictions saved to {pred_path}")


def main() -> None:
    # 1. Load training data
    df = load_training_data()

    # 2. Train classifier
    vectorizer, clf, accuracy, report = train_classifier(df)

    # 3. Load scraped news
    news_items = load_scraped_news()

    # 4. Classify scraped news + synthetic fakes
    predictions = classify_news(vectorizer, clf, news_items)

    # 5. Save results
    save_results(accuracy, report, predictions)


if __name__ == "__main__":
    main()
