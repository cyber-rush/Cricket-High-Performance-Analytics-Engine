import pandas as pd

from feature_engineering import (
    add_risk_zone,
    create_match_level_dataset,
    add_rolling_features,
    add_workload_features,
    add_acwr_features,
    create_injury_label
)

from performance_model import train_model
from injury_model import train_injury_model
from decision_support import generate_player_recommendations


def load_deliveries(path):
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":

    # ---------------------------------------------------
    # LOAD DATA
    # ---------------------------------------------------

    deliveries = load_deliveries("data/raw/ipl_2025_deliveries.csv")

    threshold = 50  # Change anytime

    # ---------------------------------------------------
    # MATCH LEVEL DATASET
    # ---------------------------------------------------

    match_data, target_col = create_match_level_dataset(deliveries, threshold)

    # Rolling form features
    match_data = add_rolling_features(match_data)

    # ---------------------------------------------------
    # INJURY RISK MODULE
    # ---------------------------------------------------

    match_data = add_workload_features(match_data)
    match_data = add_acwr_features(match_data)
    match_data = create_injury_label(match_data)
    match_data = add_risk_zone(match_data)

    print("\nRisk Zone Distribution:")
    print(match_data["risk_zone"].value_counts())

    # ---------------------------------------------------
    # TRAIN MODELS
    # ---------------------------------------------------

    print(f"\nTraining Performance Model for {threshold}+ runs prediction...")
    performance_model = train_model(match_data, target_col)

    print("\nTraining Injury Risk Model...")
    injury_model = train_injury_model(match_data)

    # ---------------------------------------------------
    # DECISION SUPPORT
    # ---------------------------------------------------

    print("\nGenerating Player Recommendations...\n")

    recommendations = generate_player_recommendations(
        match_data,
        performance_model,
        injury_model
    )

    print(recommendations.head(10))