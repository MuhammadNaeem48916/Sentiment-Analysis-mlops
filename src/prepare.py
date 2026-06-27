# src/prepare.py
"""
Text preprocessing for sentiment analysis.
Handles cleaning, normalization, and feature extraction.
"""

import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_text(text):
    """
    Clean and normalize review text.
    Order matters — apply transformations sequentially.
    """
    # lowercase
    text = text.lower()

    # remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def load_and_prepare(path, test_size=0.2, random_state=42):
    """
    Load reviews CSV, clean text, split into train/test.
    Returns X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(path)

    print(f"Loaded {len(df)} reviews")
    print(f"Class distribution:\n{df['sentiment'].value_counts()}\n")

    # clean text
    df["clean_text"] = df["review_text"].apply(clean_text)

    X = df["clean_text"]
    y = df["sentiment"]

    # stratify ensures all 3 classes in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_prepare(
        "data/raw/reviews.csv"
    )
    print("\nSample cleaned text:")
    print(X_train.iloc[0])