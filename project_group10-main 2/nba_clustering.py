"""
NBA Player Clustering Analysis
CSCI-B365 Course Project

Group Members:
Brett Dutka
Yisakor Melke
Nathan Fikes

Usage: python nba_clustering.py

Expects these files in the data/ folder that are producded by clean_data.py:

    data/nba_cluster_ready.csv  - scaled numeric features (model input)

    data/nba_player_labels.csv - Player, Team, Pos, Season metadata 

    data/nba_cleaned_reference.csv - full readable stats (for display)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os

# Config
# a fixed random state for reproducibility
RANDOM_STATE = 42

"""
    We ended up using a fixed k of 3 for the final model.
    This is because we found that when looking at the clusters,
    a cluster using k = 3 had the most balanced distribution of players.
"""
K_CLUSTERS = 3
N_CLUSTERS_RANGE = range(2, 11)
SAMPLE_PCTS = [0.10, 0.25, 0.50, 0.75, 1.0]

# Directory paths
DATA_DIR = "data"
OUTPUT_DIR = "outputs"

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Predefined colors for clusters
CLUSTER_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf"
]

# Optional human-readable labels for clusters
CLUSTER_LABELS = {}

# Step 1: Load the cleaned data (Natan Fikes)
def load_cleaned_data():
    # Build file paths
    cluster_path = os.path.join(DATA_DIR, "nba_cluster_ready.csv")
    labels_path = os.path.join(DATA_DIR, "nba_player_labels.csv")
    reference_path = os.path.join(DATA_DIR, "nba_cleaned_reference.csv")

    # Validate all required files exist
    for p in [cluster_path, labels_path, reference_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing file: '{p}'\n"
                "Run clean_data.py first to generate the data files."
            )

    # Load datasets
    cluster_df = pd.read_csv(cluster_path)
    labels_df = pd.read_csv(labels_path)
    reference_df = pd.read_csv(reference_path)

    # Ensure alignment between feature and label data
    assert len(cluster_df) == len(labels_df), (
        "Row count mismatch between nba_cluster_ready.csv and nba_player_labels.csv. "
        "Re-run clean_data.py to make sure they are aligned."
    )

    # dxtract feature matrix
    X = cluster_df.values

    # log dataset info
    print(f"[INFO] Loaded {X.shape[0]} players x {X.shape[1]} features (already scaled)")
    print(f"[INFO] Feature columns: {list(cluster_df.columns)}")

    return X, labels_df, reference_df, cluster_df.columns.tolist()

# Step 3: Train final model (Nathan Fikes)
def train_kmeans(X, k):
    # Train final KMeans model
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, max_iter=500, random_state=RANDOM_STATE)
    km.fit(X)

    # Log training results
    print(f"\n[INFO] K-means trained --> K={k}  SSE={km.inertia_:.1f}  Iterations={km.n_iter_}")
    return km

# Run elbow and silhouette analysis (Yisakor Melke)
def run_elbow_silhouette(X, k_range):
    sse_scores = []
    sil_scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        sse_scores.append(km.inertia_)
        sil_scores.append(silhouette_score(X, labels))
    best_k = list(k_range)[int(np.argmax(sil_scores))]
    return {
        "k": list(k_range),
        "sse": sse_scores,
        "silhouette": sil_scores,
        "best_k": best_k,
    }


def sample_row_indices(n_all, fraction, rng):
    if fraction >= 1.0 - 1e-9:
        return np.arange(n_all, dtype=int)
    n = max(2, int(round(fraction * n_all)))
    return rng.choice(n_all, size=min(n, n_all), replace=False)

def plot_elbow_silhouette(scores, out_path=None):
    best_k = scores["best_k"]
    k_vals = np.array(scores["k"])
    sse_vals = np.array(scores["sse"])
    if len(k_vals) >= 3:
        # Elbow proxy: largest positive discrete second derivative of SSE.
        curvature = sse_vals[:-2] - 2 * sse_vals[1:-1] + sse_vals[2:]
        elbow_k = int(k_vals[1:-1][np.argmax(curvature)])
    else:
        elbow_k = int(best_k)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("K Selection - Elbow & Silhouette", fontsize=13, fontweight="bold")
    best_label = f"Selected k (silhouette) = {best_k}"
    elbow_label = f"Elbow k = {elbow_k}"
    axes[0].plot(scores["k"], scores["sse"], marker="o", color="#1f77b4", linewidth=2)
    axes[0].axvline(best_k, color="gray", linestyle="--", label=best_label)
    axes[0].axvline(elbow_k, color="red", linestyle="--", label=elbow_label)
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("SSE (inertia)")
    axes[0].set_title("Elbow method")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(scores["k"], scores["silhouette"], marker="s", color="#ff7f0e", linewidth=2)
    axes[1].axvline(best_k, color="gray", linestyle="--", label=best_label)
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].set_title("Silhouette analysis")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    path = out_path or os.path.join(OUTPUT_DIR, "elbow_silhouette.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_silhouette_vs_sample_size(results):
    labels = [f"{int(round(r['pct'] * 100))}%" for r in results]
    x = np.arange(len(labels))
    y = [r["silhouette"] for r in results]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, marker="o", color="#1f77b4", linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Sample size (% of data)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Silhouette vs Sample Size", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "subsample_silhouette.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved {path}")

# Step 4: Evaluate (Yisakor Melke)
def evaluate_clusters(X, cluster_labels, labels_df, feature_cols):
    print(f"\n[EVAL] Number of clusters: {len(np.unique(cluster_labels))}")

    # Build dataframe for analysis
    stats_df = pd.DataFrame(X, columns=feature_cols)
    stats_df["Cluster"] = cluster_labels
    stats_df["Player"] = labels_df["Player"].values

    # Include position if available
    if "Pos" in labels_df.columns:
        stats_df["Pos"] = labels_df["Pos"].values

    # Compute centroids
    cluster_centroids = stats_df.groupby("Cluster")[feature_cols].mean()

    # Compute cluster sizes
    cluster_sizes = pd.Series(cluster_labels).value_counts().sort_index()

    print("\n[EVAL] Cluster sizes:")
    for c, n in cluster_sizes.items():
        label = CLUSTER_LABELS.get(c, f"Cluster {c}")
        print(f"  {label}: {n} players")

    return {
        "centroids": cluster_centroids,
        "sizes": cluster_sizes,
        "full_df": stats_df
    }

# Step 5: Visualizations (Brett Dutka)
def plot_pca_clusters(X, cluster_labels, labels_df):
    # Reduce dimensions using PCA
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    var = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(10, 7))

    # Plot each cluster
    for c in np.unique(cluster_labels):
        mask = cluster_labels == c
        label = CLUSTER_LABELS.get(c, f"Cluster {c}")
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=CLUSTER_COLORS[c],
            label=label,
            alpha=0.65, s=35, edgecolors="white", linewidths=0.3
        )

    # Axis labels and title
    ax.set_xlabel(f"PC 1 ({var[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC 2 ({var[1]*100:.1f}% variance)")
    ax.set_title("NBA Player Clusters - PCA Projection", fontsize=13, fontweight="bold")
    ax.legend(loc="best", framealpha=0.8, fontsize=9)
    ax.grid(True, alpha=0.2)

    # Save figure
    path = f"{OUTPUT_DIR}/pca_clusters.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved {path}")


def plot_pca_subsample(X, cluster_labels, pct):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    var = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(10, 7))
    for c in np.unique(cluster_labels):
        mask = cluster_labels == c
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
            label=CLUSTER_LABELS.get(c, f"Cluster {c}"),
            alpha=0.65,
            s=30,
            edgecolors="white",
            linewidths=0.3,
        )
    pct_label = int(round(pct * 100))
    ax.set_xlabel(f"PC 1 ({var[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC 2 ({var[1]*100:.1f}% variance)")
    ax.set_title(f"PCA Clusters ({pct_label}% sample)", fontsize=13, fontweight="bold")
    ax.legend(loc="best", framealpha=0.8, fontsize=9)
    ax.grid(True, alpha=0.2)
    path = os.path.join(OUTPUT_DIR, f"pca_subsample_{pct_label}pct.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved {path}")


def run_subsample_study(X):
    rng = np.random.default_rng(RANDOM_STATE)
    n_all = X.shape[0]
    results = []
    for pct in SAMPLE_PCTS:
        idx = sample_row_indices(n_all, pct, rng)
        Xs = X[idx]
        km = KMeans(
            n_clusters=K_CLUSTERS,
            init="k-means++",
            n_init=20,
            max_iter=500,
            random_state=RANDOM_STATE,
        )
        labels = km.fit_predict(Xs)
        sil = silhouette_score(Xs, labels)
        results.append({"pct": pct, "n": len(Xs), "k": K_CLUSTERS, "silhouette": sil})
        plot_pca_subsample(Xs, labels, pct)

    pd.DataFrame(results).to_csv(os.path.join(OUTPUT_DIR, "subsample_study.csv"), index=False)
    plot_silhouette_vs_sample_size(results)

def plot_cluster_heatmap(centroids):
    # select and sort features by variance
    top_features = centroids.columns
    subset = centroids[top_features]
    subset = subset[subset.std().sort_values(ascending=False).index]

    # get row labels
    row_labels = [CLUSTER_LABELS.get(i, f"Cluster {i}") for i in subset.index]

    fig, ax = plt.subplots(figsize=(12, 4))

    # plot heatmap
    sns.heatmap(
        subset, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
        linewidths=0.5, ax=ax, yticklabels=row_labels,
        cbar_kws={"label": "Z-score"}
    )

    ax.set_title("Cluster Centroids - Key Features (Z-scores)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Statistical Category")
    ax.set_ylabel("Cluster")
    plt.tight_layout()

    # save figure
    path = f"{OUTPUT_DIR}/cluster_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved {path}")

def plot_cluster_sizes(sizes):
    # Create bar chart of cluster sizes
    fig, ax = plt.subplots(figsize=(9, 4))

    bar_labels = [CLUSTER_LABELS.get(i, f"Cluster {i}") for i in sizes.index]

    bars = ax.bar(
        bar_labels, sizes.values,
        color=[CLUSTER_COLORS[i] for i in sizes.index],
        edgecolor="white", linewidth=0.7
    )

    # Add bars with counts
    for bar, val in zip(bars, sizes.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5, str(val),
            ha="center", va="bottom", fontsize=10
        )

    ax.set_ylabel("Number of Players")
    ax.set_title("Players per Cluster", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    # save the figure cluster_sizes.png
    path = f"{OUTPUT_DIR}/cluster_sizes.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[VIZ] Saved {path}")

# Step 6: Interpret and Save (Yisakor Melke)
def interpret_and_save(eval_results, labels_df, reference_df, cluster_labels):
    # copy labels and append cluster info
    output_df = labels_df.copy()
    output_df["Cluster"] = cluster_labels
    output_df["ClusterLabel"] = [CLUSTER_LABELS.get(c, f"Cluster {c}") for c in cluster_labels]

    # select key stats if available
    key_stats = [col for col in ["PTS", "TRB", "AST", "STL", "BLK", "3P", "MP", "FG%", "eFG%"]
                if col in reference_df.columns]

    # merge reference stats
    merge_keys = ["Player", "Season"] if "Season" in labels_df.columns else ["Player"]
    merged = output_df.merge(reference_df[merge_keys + key_stats], on=merge_keys, how="left")

    # ensure stats exist after merge
    key_stats = [col for col in key_stats if col in merged.columns]

    print("\n" + "=" * 65)
    print("CLUSTER INTERPRETATION")
    print("=" * 65)

    # Print interpretation per cluster
    for c in sorted(merged["Cluster"].unique()):
        subset = merged[merged["Cluster"] == c]
        if subset.empty:
            continue

        label = CLUSTER_LABELS.get(c, f"Cluster {c}")
        print(f"\n [{label}]  (n={len(subset)})")

        print("  Stat Averages:")
        for stat in key_stats:
            if stat in subset.columns:
                avg = subset[stat].mean()
                print(f"    {stat:<8} {avg:.2f}")

        # show top players by minutes
        if "MP" in subset.columns:
            top5 = subset.groupby("Player")["MP"].mean().sort_values(ascending=False).head(5)
            print("  Most Active Players (by MP):")
            for player, mp in top5.items():
                print(f"    {player:<25} {mp:.1f} MPG")

        # show position distribution
        if "Pos" in subset.columns:
            print(f"  Position breakdown: {subset['Pos'].value_counts().to_dict()}")

    print("\n" + "=" * 65)

    # Save results to a csv file player_clusters.csv
    out_path = f"{OUTPUT_DIR}/player_clusters.csv"
    merged.to_csv(out_path, index=False)
    print(f"\n[INFO] Cluster assignments saved to '{out_path}'")

    return merged

def main():
    # entry point of pipeline
    print("\n" + "=" * 65)
    print("   NBA PLAYER CLUSTERING - CSCI-B365 COURSE PROJECT")
    print("=" * 65 + "\n")

    # Load data
    X, labels_df, reference_df, feature_cols = load_cleaned_data()

    elbow_sil = run_elbow_silhouette(X, N_CLUSTERS_RANGE)
    plot_elbow_silhouette(elbow_sil)
    
    print(f"\n[STEP] Training K-means with k = {K_CLUSTERS} ...")
    km = train_kmeans(X, K_CLUSTERS)
    cluster_labels = km.labels_

    # Evaluate clusters
    print("\n[STEP] Evaluating clusters ...")
    eval_results = evaluate_clusters(X, cluster_labels, labels_df, feature_cols)

    # Generate visualizations
    print("\n[STEP] Generating Visualizations ...")
    plot_pca_clusters(X, cluster_labels, labels_df)
    plot_cluster_heatmap(eval_results["centroids"])
    plot_cluster_sizes(eval_results["sizes"])

    # Interpret and save results
    interpret_and_save(eval_results, labels_df, reference_df, cluster_labels)
    run_subsample_study(X)

    # Final log
    print(f"\n[INFO] All outputs saved to '{OUTPUT_DIR}/'")
    print("[DONE] Pipeline complete.\n")

if __name__ == "__main__":
    main()