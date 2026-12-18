
import joblib
import pandas as pd

from pathlib import Path
from src.preprocessing import features
from src.feature_extractor import extract_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "phishing_model.pkl"


def predict_url(url):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run main.py first."
        )

    model = joblib.load(MODEL_PATH)

    X_new = pd.DataFrame(
        [extract_features(url)],
        columns=features
    )

    probability = model.predict_proba(X_new)[0][1]

    label = (
        "Phishing"
        if probability >= 0.5
        else "Legitimate"
    )

    print("\n========== URL PREDICTION ==========")
    print("URL:", url)
    print("Prediction:", label)
    print(
        "Phishing Probability:",
        round(probability * 100, 1),
        "%"
    )

    return label, probability


if __name__ == "__main__":

    predict_url("https://www.google.com")

    predict_url(
        "http://paypal-secure-login-verify-account.com/login"
    )
