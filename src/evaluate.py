
import json
from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


FEATURE_DETAILS = {
    "entropy": ("Shannon Entropy", "Randomness of characters across the URL string"),
    "url_length": ("URL Length", "Total character length of the submitted URL"),
    "domain_length": ("Domain Length", "Character length of the resolved hostname"),
    "special_char_count": ("Special Characters", "Count of non-alphanumeric symbols in the URL"),
    "hyphen_count": ("Hyphen Count", "Total '-' characters (often abused in lookalike domains)"),
    "subdomain_count": ("Subdomain Depth", "Extra domain labels beyond root domain + TLD"),
    "digit_count": ("Digit Count", "Numeric characters embedded inside the URL"),
    "path_length": ("Path Length", "Character length of the URL path segment"),
    "trusted_tld": ("Trusted TLD", "1 if TLD is in com/org/net/edu/gov/mil/int, else 0"),
    "path_depth": ("Path Depth", "Number of non-empty directory segments in path"),
    "protocol_exists": ("Explicit Protocol", "1 when scheme (http:// or https://) is present"),
    "tld_length": ("TLD Length", "Character length of the top-level domain"),
    "query_param_count": ("Query Parameters", "Number of query key-value segments after '?'"),
    "is_domain_ip": ("IP Hostname", "1 if hostname is a raw IPv4 address instead of a domain"),
    "has_at_symbol": ("Contains @ Symbol", "1 if '@' appears in the URL (credential/redirect trick)"),
    "has_double_slash_redirect": ("Double-Slash Redirect", "1 if '//' appears inside the URL path"),
}


def compute_model_metrics(model, X_test, y_test):
    """Compute classification metrics and confusion matrix for a fitted binary classifier."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, predictions)

    return {
        "predictions": predictions,
        "probabilities": probabilities,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions)),
        "recall": float(recall_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": cm,
    }


def evaluate_models(rf, lr, X_test, y_test):

    models = [
        ("Random Forest", rf),
        ("Logistic Regression", lr)
    ]

    print("\n========== MODEL EVALUATION ==========")

    for name, model in models:
        metrics = compute_model_metrics(model, X_test, y_test)
        predictions = metrics["predictions"]

        print(f"\n{name}")
        print("-" * 40)

        print("Accuracy:", metrics["accuracy"])
        print("Precision:", metrics["precision"])
        print("Recall:", metrics["recall"])
        print("F1 Score:", metrics["f1_score"])
        print("ROC-AUC:", metrics["roc_auc"])

        print("\nConfusion Matrix:")
        print(metrics["confusion_matrix"])

        print("\nClassification Report:")
        print(classification_report(y_test, predictions))


def feature_importance(rf, features):

    importance = pd.Series(
        rf.feature_importances_,
        index=features
    )

    print("\n========== FEATURE IMPORTANCE ==========")

    print(importance.sort_values(ascending=False))


def _format_model_entry(model_id, name, is_primary, metrics, notes):
    """Format model evaluation metrics into the frontend ModelMetrics schema."""
    cm = metrics["confusion_matrix"]
    return {
        "id": model_id,
        "name": name,
        "isPrimary": is_primary,
        "accuracy": round(metrics["accuracy"], 4),
        "precision": round(metrics["precision"], 4),
        "recall": round(metrics["recall"], 4),
        "f1Score": round(metrics["f1_score"], 4),
        "rocAuc": round(metrics["roc_auc"], 4),
        "confusionMatrix": {
            "trueNegative": int(cm[0][0]),
            "falsePositive": int(cm[0][1]),
            "falseNegative": int(cm[1][0]),
            "truePositive": int(cm[1][1]),
        },
        "notes": notes,
    }


def build_performance_payload(rf, lr, X_train, X_test, y_test, feature_names):
    """Build the full ModelPerformancePayload dictionary expected by the frontend."""
    rf_metrics = compute_model_metrics(rf, X_test, y_test)
    lr_metrics = compute_model_metrics(lr, X_test, y_test)

    importances = sorted(
        zip(feature_names, rf.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )

    feature_importance_items = []
    for feat, imp in importances:
        label, description = FEATURE_DETAILS.get(feat, (feat, feat))
        feature_importance_items.append(
            {
                "feature": feat,
                "label": label,
                "importance": round(float(imp), 6),
                "description": description,
            }
        )

    train_samples = len(X_train)
    test_samples = len(X_test)

    return {
        "datasetName": "phishtrap_full.csv (80/20 stratified split)",
        "totalSamples": train_samples + test_samples,
        "trainSamples": train_samples,
        "testSamples": test_samples,
        "models": [
            _format_model_entry(
                "random_forest",
                "Random Forest Classifier",
                True,
                rf_metrics,
                "Saved production artifact (models/phishing_model.pkl) trained on 16 lexical URL features.",
            ),
            _format_model_entry(
                "logistic_regression",
                "Logistic Regression (Baseline)",
                False,
                lr_metrics,
                "Linear baseline evaluated alongside Random Forest in src/evaluate.py.",
            ),
        ],
        "featureImportances": feature_importance_items,
    }


def save_performance_metrics(payload, output_path: Path):
    """Persist computed evaluation metrics as JSON for instant API serving."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
