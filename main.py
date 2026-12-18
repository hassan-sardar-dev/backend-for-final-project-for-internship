
import joblib

from pathlib import Path

from src.data_loader import load_data
from src.preprocessing import prepare_data, features
from src.train import train_models
from src.evaluate import (
    evaluate_models,
    feature_importance,
    build_performance_payload,
    save_performance_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "phishing_model.pkl"
METRICS_PATH = MODEL_DIR / "performance_metrics.json"


def main():

    # Step 1: Load dataset
    df = load_data()

    # Step 2: Prepare training and testing data
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Step 3: Train machine learning models
    rf, lr = train_models(X_train, y_train)

    # Step 4: Evaluate both models
    evaluate_models(rf, lr, X_test, y_test)

    # Step 5: Feature importance
    feature_importance(rf, features)

    # Step 6: Save trained Random Forest model and evaluation metrics
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(rf, MODEL_PATH)
    metrics_payload = build_performance_payload(
        rf, lr, X_train, X_test, y_test, features
    )
    save_performance_metrics(metrics_payload, METRICS_PATH)

    print("\n========== MODEL SAVED ==========")
    print("Model location:", MODEL_PATH)
    print("Metrics location:", METRICS_PATH)

    print("\nProject execution completed!")


if __name__ == "__main__":
    main()
