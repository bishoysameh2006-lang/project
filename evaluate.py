"""Standalone evaluation for an existing pipeline artifact."""

import json
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

from src.data_loader import load_data
from src.config import TARGET_COL, MODEL_PATH, METADATA_PATH
from sklearn.model_selection import train_test_split
from src.config import RANDOM_STATE, TEST_SIZE


def evaluate(model_path=MODEL_PATH):
    df = load_data().drop_duplicates()
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    _, X_test, _, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    model = joblib.load(model_path)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    y_test_bin = (y_test == "Yes").astype(int)
    y_pred_bin = (y_pred == "Yes").astype(int)

    print(f"Accuracy: {accuracy_score(y_test_bin, y_pred_bin):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test_bin, y_proba):.4f}")
    print(confusion_matrix(y_test_bin, y_pred_bin))
    print(classification_report(y_test_bin, y_pred_bin, target_names=["No", "Yes"]))


if __name__ == "__main__":
    evaluate()
