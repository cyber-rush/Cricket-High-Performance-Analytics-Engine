# ---------------------------------------------------
# DECISION SUPPORT ENGINE
# ---------------------------------------------------

def generate_player_recommendations(data, performance_model, injury_model):

    data = data.copy()

    # Use exact feature columns from trained models
    perf_features = performance_model.feature_columns
    injury_features = injury_model.feature_columns

    perf_probs = performance_model.predict_proba(
        data[perf_features].fillna(0)
    )[:, 1]

    injury_probs = injury_model.predict_proba(
        data[injury_features].fillna(0)
    )[:, 1]

    data["perf_prob_50+"] = perf_probs
    data["injury_probability"] = injury_probs

    recommendations = []

    for _, row in data.iterrows():

        if row["injury_probability"] > 0.6:
            decision = "🔴 High Injury Risk – Consider Rest"
        elif row["perf_prob_50+"] > 0.5 and row["injury_probability"] < 0.4:
            decision = "🟢 High Performance Potential – Play"
        else:
            decision = "🟡 Monitor Workload"

        recommendations.append(decision)

    data["recommendation"] = recommendations

    return data[[
        "striker",
        "perf_prob_50+",
        "injury_probability",
        "risk_zone",
        "recommendation"
    ]]