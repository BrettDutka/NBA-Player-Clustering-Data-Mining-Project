import pandas as pd
from sklearn.preprocessing import StandardScaler

files = [
    "data/2020-2021.csv",
    "data/2021-2022.csv",
    "data/2022-2023.csv",
    "data/2023-2024.csv",
    "data/2024-2025.csv"
]

# Store each season dataframe here before combining
dfs = []

# Load each csv file and tag rows with season
for file in files:
    df = pd.read_csv(file)
    # Use filename as season label
    season = file.split("/")[-1].replace(".csv", "")
    df["Season"] = season

    if "Tm" in df.columns:
        df = df.rename(columns={"Tm": "Team"})
    dfs.append(df)

# Combine all seasons into one dataframe
nba = pd.concat(dfs, ignore_index=True)

# Preserve Team/Pos per player season
team_pos = (
    nba.sort_values("Season")
    .groupby(["Player", "Season"])[["Team", "Pos"]]
    .last()
    .reset_index()
)

# Aggregate numeric stats
nba_numeric = nba.groupby(["Player", "Season"], as_index=False).mean(numeric_only=True)

# Merge back Team/Pos
nba = nba_numeric.merge(team_pos, on=["Player", "Season"], how="left")

# use the most recent positions
latest_pos = (
    nba.sort_values("Season")
    .groupby("Player")[["Team", "Pos"]]
    .last()
    .reset_index()
)

# Filter out players with tiny sample sizes
nba = nba[(nba["MP"] >= 500) & (nba["G"] >= 20)]

# Replace missing values with 0
nba = nba.fillna(0)

# Define stat columns to aggregate
reference_cols = [
    "G", "GS", "MP", "FG", "FGA", "FG%", "3P", "3PA", "3P%",
    "2P", "2PA", "2P%", "eFG%", "FT", "FTA", "FT%",
    "ORB", "DRB", "TRB", "AST", "STL", "BLK", "TOV", "PF", "PTS"
]

# Only keep stat columns that actually exist in the data
reference_cols = [col for col in reference_cols if col in nba.columns]

"""
Aggregate each player across all seasons
Average their stats into one representative row
This makes sure every player has equal weight in clustering
regardless of how many seasons they played
"""
player_avg = nba.groupby("Player")[reference_cols].mean().reset_index()

player_avg = player_avg.merge(latest_pos, on="Player", how="left")


# Create cleaned reference dataset
# One row per player with career averages
reference_cols = ["Player", "Team", "Pos"] + reference_cols
reference_cols = [col for col in reference_cols if col in player_avg.columns]
reference_df = player_avg[reference_cols].copy()

# Save readable cleaned dataset
reference_df.to_csv("data/nba_cleaned_reference.csv", index=False)

"""
Save label file separately
This allows us to match players back to clusters
No Season column since we've aggregated across seasons
"""
label_cols = [col for col in ["Player", "Team", "Pos"] if col in reference_df.columns]
label_df = reference_df[label_cols].copy()
label_df.to_csv("data/nba_player_labels.csv", index=False)



# Create clustering dataset
df = reference_df.copy()

# Prevent divide by zero
df["MP"] = df["MP"].replace(0, 1)
df["FGA"] = df["FGA"].replace(0, 1)
df["TOV"] = df["TOV"].replace(0, 1)

# Rate stats removing bias from volume
df["PTS_per_min"] = df["PTS"] / df["MP"]
df["AST_per_min"] = df["AST"] / df["MP"]
df["TRB_per_min"] = df["TRB"] / df["MP"]
df["STL_per_min"] = df["STL"] / df["MP"]
df["BLK_per_min"] = df["BLK"] / df["MP"]
df["TOV_per_min"] = df["TOV"] / df["MP"]

# Playstyle features
df["USG_proxy"] = df["FGA"] / df["MP"]
df["3P_rate"] = df["3PA"] / df["FGA"].replace(0, 1)
df["AST_TOV_ratio"] = df["AST"] / df["TOV"].replace(0, 1)
df["FT_rate"] = df["FTA"] / df["FGA"].replace(0, 1)

# Final feature set
feature_cols = [
    "PTS_per_min",
    "AST_per_min",
    "TRB_per_min",
    "STL_per_min",
    "BLK_per_min",
    "TOV_per_min",
    "USG_proxy",
    "3P_rate",
    "AST_TOV_ratio",
    "FT_rate",
    "FG%",
    "eFG%",
    "FT%"
]

feature_cols = [col for col in feature_cols if col in df.columns]
numeric_df = df[feature_cols].copy()

"""
Standardize features using z-score normalization
Prevents large scale stats from dominating K-Means
"""
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_df)

cluster_ready_df = pd.DataFrame(
    scaled_data,
    columns=numeric_df.columns
)

# Save final model ready dataset
cluster_ready_df.to_csv("data/nba_cluster_ready.csv", index=False)

print(f"[INFO] {len(reference_df)} unique players after aggregation")
print(f"[INFO] Stat columns used: {list(numeric_df.columns)}")
print("Done. Files created successfully.")