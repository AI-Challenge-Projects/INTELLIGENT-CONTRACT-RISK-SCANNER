import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

sys.path.append(str(Path(__file__).parent))
from preprocessing import clean_batch  # noqa: E402

# ============================================================
# >>> PASTE THE PATH TO YOUR CSV FILE HERE  <<<
DATA_PATH = Path(__file__).parent / "clauses.csv"
# ============================================================

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_and_inspect_dataset(data_path: Path) -> pd.DataFrame:
    """Step 1: Prepare and inspect the dataset."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"CSV not found at: {data_path}\n"
            f"-> Edit DATA_PATH near the top of train.py, or run with "
            f"'python train.py --data \"path/to/your.csv\"'"
        )

    df = pd.read_csv(data_path)

    required_cols = {"clause_text", "category"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Your CSV must have columns {required_cols}, but found {set(df.columns)}. "
            f"Rename your columns (or adjust this script) to match."
        )

    df = df.dropna(subset=["clause_text", "category"])
    df["clause_text"] = df["clause_text"].astype(str).str.strip()
    df = df[df["clause_text"].str.len() > 0]

    print("=" * 60)
    print("DATASET INSPECTION")
    print("=" * 60)
    print(f"Loaded from: {data_path}")
    print(f"Total rows: {len(df)}")
    print(f"Categories: {df['category'].nunique()}")
    print("\nRows per category:")
    print(df["category"].value_counts())
    print()
    return df


def build_and_train(df: pd.DataFrame):
    """Step 2: Build preprocessing + baseline model(s)."""
    X_text = clean_batch(df["clause_text"].tolist())
    y = df["category"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        min_df=1,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=5.0),
        "MultinomialNB": MultinomialNB(),
    }

    best_name, best_model, best_f1 = None, None, -1.0
    print("=" * 60)
    print("MODEL COMPARISON (macro F1 on held-out test set)")
    print("=" * 60)
    for name, model in candidates.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        macro_f1 = f1_score(y_test, preds, average="macro")
        print(f"{name}: macro F1 = {macro_f1:.3f}")
        if macro_f1 > best_f1:
            best_name, best_model, best_f1 = name, model, macro_f1

    print(f"\nSelected model: {best_name} (macro F1 = {best_f1:.3f})")
    return vectorizer, best_model, best_name, X_test_vec, y_test


def evaluate(model, X_test_vec, y_test):
    """Step 3: Evaluate on unseen data."""
    preds = model.predict(X_test_vec)
    print("=" * 60)
    print("EVALUATION ON HELD-OUT TEST SET")
    print("=" * 60)
    print(classification_report(y_test, preds))
    print("Confusion matrix (rows = actual, columns = predicted):")
    labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, preds, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    print(cm_df)
    print()


def save_artifacts(vectorizer, model, model_name: str):
    """Step 4: Save the model and preprocessing (vectorizer) info."""
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(model, MODELS_DIR / "clause_classifier.joblib")

    metadata = {
        "model_name": model_name,
        "classes": sorted(model.classes_.tolist()),
        "sklearn_pipeline": "TF-IDF (1-2 grams, 5000 features) -> " + model_name,
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 60)
    print(f"Saved vectorizer  -> {MODELS_DIR / 'tfidf_vectorizer.joblib'}")
    print(f"Saved classifier  -> {MODELS_DIR / 'clause_classifier.joblib'}")
    print(f"Saved metadata    -> {MODELS_DIR / 'model_metadata.json'}")


def main():
    parser = argparse.ArgumentParser(description="Train the clause classifier.")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to your labeled CSV (columns: clause_text, category). "
             "Overrides the DATA_PATH constant at the top of this file.",
    )
    args = parser.parse_args()

    data_path = Path(args.data) if args.data else DATA_PATH

    df = load_and_inspect_dataset(data_path)
    vectorizer, model, model_name, X_test_vec, y_test = build_and_train(df)
    evaluate(model, X_test_vec, y_test)
    save_artifacts(vectorizer, model, model_name)


if __name__ == "__main__":
    main()
