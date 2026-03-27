import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from settings import DATA_DIR, NEWS_JSON, N_CLUSTERS_RANGE, OUTPUT_DIR


def load_news_texts() -> tuple:
    # Load scraped articles, return (titles, texts)
    path = os.path.join(DATA_DIR, NEWS_JSON)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    titles = [a["title"] for a in data]
    texts = [a["title"] + " " + a.get("text", "") for a in data]
    return titles, texts


def find_optimal_k(tfidf_matrix, k_range, out_dir: str) -> int:
    # Silhouette score + elbow method to find optimal number of clusters
    silhouette_scores = []
    print("\nSilhouette Score Analysis:")
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(tfidf_matrix)
        score = silhouette_score(tfidf_matrix, labels)
        silhouette_scores.append(score)
        print(f"  k={k}: silhouette={score:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(list(k_range), silhouette_scores, "o-", color="blue")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score vs Number of Clusters")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "silhouette_scores.png"), dpi=150)
    plt.close()
    print("[OK] Silhouette scores plot saved")

    optimal_k = list(k_range)[np.argmax(silhouette_scores)]
    print(f"Optimal k by silhouette: {optimal_k}")

    # Elbow method
    inertias = []
    elbow_range = range(1, max(k_range) + 1)
    print("\nElbow Method Analysis:")
    for k in elbow_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(tfidf_matrix)
        inertias.append(km.inertia_)
        print(f"  k={k}: inertia={km.inertia_:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(list(elbow_range), inertias, "o-", color="green")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method for Optimal k")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "elbow_plot.png"), dpi=150)
    plt.close()
    print("[OK] Elbow plot saved")

    return optimal_k


def visualize_clusters(tfidf_matrix, labels, n_clusters, out_dir: str) -> None:
    # PCA 2D projection colored by cluster
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(tfidf_matrix.toarray())

    colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))

    plt.figure(figsize=(12, 8))
    for i in range(n_clusters):
        mask = labels == i
        plt.scatter(
            reduced[mask, 0], reduced[mask, 1],
            s=50, color=colors[i], label=f"Cluster {i}", alpha=0.7
        )
    plt.legend()
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title(f"K-Means Clustering (k={n_clusters}) — PCA Projection")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "kmeans_clusters_pca.png"), dpi=150)
    plt.close()
    print("[OK] Cluster PCA plot saved")


def top_terms_per_cluster(vectorizer, kmeans, n_terms: int = 10) -> dict:
    # Extract top terms per cluster from K-Means centroids
    feature_names = vectorizer.get_feature_names_out()
    result = {}
    for i, center in enumerate(kmeans.cluster_centers_):
        top_idx = center.argsort()[::-1][:n_terms]
        terms = [feature_names[j] for j in top_idx]
        result[i] = terms
        print(f"  Cluster {i}: {', '.join(terms)}")
    return result


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data
    titles, texts = load_news_texts()
    print(f"[INFO] Loaded {len(texts)} articles for clustering")

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f"[INFO] TF-IDF matrix shape: {tfidf_matrix.shape}")

    # Find optimal k
    optimal_k = find_optimal_k(tfidf_matrix, N_CLUSTERS_RANGE, OUTPUT_DIR)

    # Final K-Means
    print(f"\nRunning K-Means with k={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, n_init=10, max_iter=500, random_state=42)
    kmeans.fit(tfidf_matrix)
    labels = kmeans.labels_

    # Top terms per cluster
    print("\nTop terms per cluster:")
    top_terms_per_cluster(vectorizer, kmeans)

    # Visualization
    visualize_clusters(tfidf_matrix, labels, optimal_k, OUTPUT_DIR)

    # Save results
    results = pd.DataFrame({"title": titles, "cluster": labels})
    csv_path = os.path.join(OUTPUT_DIR, "clustering_results.csv")
    results.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[OK] Clustering results saved to {csv_path}")

    # Print cluster distribution
    print("\nCluster distribution:")
    for c in range(optimal_k):
        count = (labels == c).sum()
        print(f"  Cluster {c}: {count} articles")


if __name__ == "__main__":
    main()
