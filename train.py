"""Train RF churn pipeline — replaces notebook manual + GridSearch duplication."""

import json
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

from src.data_loader import load_data
from src.config import TARGET_COL, PARAM_GRID, MODEL_PATH, METADATA_PATH, RANDOM_STATE, TEST_SIZE
from src.preprocessing import build_preprocessor
from sklearn.pipeline import Pipeline


def main():
    df = load_data()
    # Drop duplicates after customerID removal (found 22 in M1 verification)
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    if before != after:
        print(f"Dropped {before - after} duplicate rows after customerID removal")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]  # Keep as Yes/No for pipeline; no external LabelEncoder needed

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train churn: {y_train.value_counts().to_dict()}")
    print(f"Test churn: {y_test.value_counts().to_dict()}")

    preprocessor = build_preprocessor()

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("rf", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
    ])

    grid = GridSearchCV(pipe, PARAM_GRID, cv=5, scoring="roc_auc", n_jobs=-1, verbose=1)
    print("Running GridSearchCV (81 fits)...")
    grid.fit(X_train, y_train)

    print(f"Best params: {grid.best_params_}")
    print(f"Best CV ROC-AUC: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_  # already refit on full train (no need to refit again)
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    # Map Yes/No to 1/0 for metrics that need numeric
    y_test_bin = (y_test == "Yes").astype(int)
    y_pred_bin = (y_pred == "Yes").astype(int)

    acc = accuracy_score(y_test_bin, y_pred_bin)
    roc_auc = roc_auc_score(y_test_bin, y_proba)
    cm = confusion_matrix(y_test_bin, y_pred_bin).tolist()
    report = classification_report(y_test_bin, y_pred_bin, target_names=["No", "Yes"], output_dict=True)

    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test ROC-AUC: {roc_auc:.4f}")
    print(f"Confusion Matrix: {cm}")
    print(classification_report(y_test_bin, y_pred_bin, target_names=["No", "Yes"]))

    # Save artifact with correct .joblib extension (notebook used .csv)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    try:
        size = MODEL_PATH.stat().st_size
        print(f"Saved pipeline to {str(MODEL_PATH)} ({size} bytes)")
    except Exception as e:
        print(f"Saved pipeline ({e})")

    metadata = {
        "best_params": grid.best_params_,
        "best_cv_roc_auc": float(grid.best_score_),
        "test_accuracy": float(acc),
        "test_roc_auc": float(roc_auc),
        "confusion_matrix": cm,
        "classification_report": report,
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "feature_cols": list(X.columns),
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {str(METADATA_PATH)}")

    return best_model


if __name__ == "__main__":
    main()
