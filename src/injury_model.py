from pyexpat import features, model

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score


def train_injury_model(data):

    features = [
        "match_load",
        "acute_load",
        "chronic_load",
        "rolling_dismissal_rate"
    ]

    X = data[features].fillna(0)
    y = data["injury_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print("\nInjury Risk Model Report:")
    print(classification_report(y_test, preds))

    print("Injury Model ROC AUC:", roc_auc_score(y_test, probs))

    model.feature_columns = features
    return model