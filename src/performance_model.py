from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score


def train_model(data, target_column):

    # --------------------------------------------
    # ONLY PRE-MATCH FEATURES (NO LEAKAGE)
    # --------------------------------------------

    features = [
        "rolling_avg_runs",
        "rolling_strike_rate",
        "rolling_30_count",
        "rolling_dismissal_rate",
        "match_load",
        "acute_load",
        "chronic_load",
        "acwr"
    ]

    # Keep only features that exist
    features = [f for f in features if f in data.columns]

    X = data[features].fillna(0)
    y = data[target_column]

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

    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    print("ROC AUC:", roc_auc_score(y_test, probs))

    # Store feature schema
    model.feature_columns = features

    return model