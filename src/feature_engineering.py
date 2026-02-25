import pandas as pd


def batting_metrics(deliveries):

    legal_deliveries = deliveries[deliveries["wide"] == 0]

    batting = legal_deliveries.groupby("striker").agg(
        total_runs=("runs_of_bat", "sum"),
        balls_faced=("runs_of_bat", "count"),
        fours=("runs_of_bat", lambda x: (x == 4).sum()),
        sixes=("runs_of_bat", lambda x: (x == 6).sum()),
        dot_balls=("runs_of_bat", lambda x: (x == 0).sum())
    ).reset_index()

    batting["strike_rate"] = (batting["total_runs"] / batting["balls_faced"]) * 100
    batting["boundary_percent"] = ((batting["fours"] + batting["sixes"]) / batting["balls_faced"]) * 100
    batting["dot_ball_percent"] = (batting["dot_balls"] / batting["balls_faced"]) * 100

    #  Add minimum balls filter
    batting = batting[batting["balls_faced"] >= 30]

    return batting.sort_values(by="strike_rate", ascending=False)

def death_over_performance(deliveries):

    # Extract over number (integer part before dot)
    deliveries["over_number"] = deliveries["over"].astype(str).str.split(".").str[0].astype(int)

    # Filter death overs
    death = deliveries[(deliveries["over_number"] >= 16) & (deliveries["wide"] == 0)]

    death_stats = death.groupby("striker").agg(
        death_runs=("runs_of_bat", "sum"),
        death_balls=("runs_of_bat", "count")
    ).reset_index()

    death_stats["death_strike_rate"] = (death_stats["death_runs"] / death_stats["death_balls"]) * 100

     # minimum 20 balls in death overs
    death_stats = death_stats[death_stats["death_balls"] >= 20]

    return death_stats.sort_values(by="death_strike_rate", ascending=False)

def bowling_metrics(deliveries):

    legal = deliveries[deliveries["wide"] == 0]

    bowling = legal.groupby("bowler").agg(
        total_runs_conceded=("runs_of_bat", "sum"),
        balls_bowled=("runs_of_bat", "count"),
        wickets=("wicket_type", lambda x: x.notna().sum())
    ).reset_index()

    bowling["overs_bowled"] = bowling["balls_bowled"] / 6
    bowling["economy"] = bowling["total_runs_conceded"] / bowling["overs_bowled"]
    bowling["strike_rate"] = bowling["balls_bowled"] / bowling["wickets"]

    # Minimum 10 overs filter
    bowling = bowling[bowling["overs_bowled"] >= 10]

    return bowling.sort_values(by="economy")

def player_performance_index(batting_df):

    df = batting_df.copy()

    # Normalize metrics (Min-Max Scaling)
    for col in ["strike_rate", "boundary_percent", "dot_ball_percent", "total_runs"]:
        df[col + "_norm"] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

    df["performance_index"] = (
        0.4 * df["strike_rate_norm"]
        + 0.3 * df["boundary_percent_norm"]
        - 0.2 * df["dot_ball_percent_norm"]
        + 0.1 * df["total_runs_norm"]
    )

    return df.sort_values(by="performance_index", ascending=False)


# Prediction

def create_match_level_dataset(deliveries, threshold=30):

    legal = deliveries[deliveries["wide"] == 0]

    match_data = legal.groupby(
        ["match_id", "striker", "bowling_team", "venue"]
    ).agg(
        runs=("runs_of_bat", "sum"),
        balls=("runs_of_bat", "count")
    ).reset_index()

    #  Encode categorical features
    match_data = pd.get_dummies(match_data, columns=["bowling_team", "venue"], drop_first=True)

    match_data["strike_rate"] = (match_data["runs"] / match_data["balls"]) * 100

    # Dynamic target
    target_column = f"scored_{threshold}_plus"
    match_data[target_column] = (match_data["runs"] >= threshold).astype(int)

    return match_data, target_column


def add_rolling_features(match_data):

    # Sort properly
    match_data = match_data.sort_values(by=["striker", "match_id"]).copy()

    #  Rolling average runs (last 3 matches, excluding current)
    match_data["rolling_avg_runs"] = (
        match_data.groupby("striker")["runs"]
        .rolling(3, min_periods=1)
        .mean()
        .shift(1)
        .reset_index(level=0, drop=True)
    )

    #  Rolling strike rate
    match_data["rolling_strike_rate"] = (
        match_data.groupby("striker")["strike_rate"]
        .rolling(3, min_periods=1)
        .mean()
        .shift(1)
        .reset_index(level=0, drop=True)
    )

    #  Rolling 30+ consistency
    match_data["rolling_30_count"] = (
        match_data.groupby("striker")["runs"]
        .rolling(3, min_periods=1)
        .apply(lambda x: (x >= 30).sum())
        .shift(1)
        .reset_index(level=0, drop=True)
    )

    #  Rolling dismissal indicator (if player got out)
    if "player_dismissed" in match_data.columns:
        match_data["was_out"] = match_data["runs"].apply(lambda x: 1 if x < 5 else 0)

        match_data["rolling_dismissal_rate"] = (
            match_data.groupby("striker")["was_out"]
            .rolling(3, min_periods=1)
            .mean()
            .shift(1)
            .reset_index(level=0, drop=True)
        )
    else:
        match_data["rolling_dismissal_rate"] = 0

    # Clean NaNs properly
    match_data.fillna(0, inplace=True)

    return match_data


def add_workload_features(match_data):

    df = match_data.copy()

    #  Match load (proxy)
    df["match_load"] = (
        df["balls"] * 0.5 +
        df["rolling_strike_rate"] * 0.02
    )

    return df


# ---------------------------------------------------
# ACWR CALCULATION
# ---------------------------------------------------

def add_acwr_features(match_data):

    df = match_data.sort_values(by=["striker", "match_id"]).copy()

    # Acute load (last 2 matches)
    df["acute_load"] = (
        df.groupby("striker")["match_load"]
        .rolling(2, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Chronic load (last 5 matches)
    df["chronic_load"] = (
        df.groupby("striker")["match_load"]
        .rolling(5, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # ACWR ratio
    df["acwr"] = df["acute_load"] / (df["chronic_load"] + 1e-6)

    return df

# ---------------------------------------------------
# REALISTIC INJURY RISK LABEL (PROBABILISTIC)
# ---------------------------------------------------

import numpy as np

def create_injury_label(match_data):

    df = match_data.copy()

    # Injury probability increases with ACWR spike
    injury_probability = (
        0.1 +
        0.4 * (df["acwr"] > 1.3).astype(int) +
        0.3 * (df["rolling_dismissal_rate"] > 0.5).astype(int)
    )

    injury_probability = np.clip(injury_probability, 0, 0.9)

    df["injury_risk"] = np.random.binomial(1, injury_probability)

    return df

# ---------------------------------------------------
# RISK ZONE CLASSIFICATION (FIXED VERSION)
# ---------------------------------------------------

import numpy as np

def add_risk_zone(match_data):

    df = match_data.copy()

    conditions = [
        df["acwr"] < 0.8,
        df["acwr"].between(0.8, 1.3),
        df["acwr"] > 1.3
    ]

    labels = ["Underload", "Safe Zone", "High Risk"]

    df["risk_zone"] = np.select(
        conditions,
        labels,
        default="Safe Zone"   # IMPORTANT FIX
    )

    return df