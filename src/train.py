
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def train_models(X_train, y_train):

    print("\n========== MODEL TRAINING ==========")

    # Random Forest
    print("\nTraining Random Forest...")

    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    rf.fit(X_train, y_train)

    print("Random Forest training completed!")

    # Logistic Regression
    print("\nTraining Logistic Regression...")

    lr = LogisticRegression(
        max_iter=1000
    )

    lr.fit(X_train, y_train)

    print("Logistic Regression training completed!")

    return rf, lr
