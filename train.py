import os
import pickle
import numpy as np

# Paths
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_NAMES = [
    "visits_per_month",
    "avg_spend",
    "categories_visited",
    "discount_use_pct",
    "repeat_visit_rate"
]

def generate_synthetic(n=500, seed=42):
    np.random.seed(seed)
    visits = np.random.poisson(8, n) + 1
    avg_spend = np.random.normal(50, 15, n)
    categories = np.random.randint(1, 10, n)
    discount_use = np.clip(np.random.beta(2, 5, n) * 100, 0, 100)
    repeat_rate = np.clip(np.random.beta(3, 2, n), 0, 1)

    high_spender_mask = avg_spend > 70
    visits[high_spender_mask] = np.maximum(1, visits[high_spender_mask] - np.random.randint(1, 4, high_spender_mask.sum()))
    discount_use[high_spender_mask] *= 0.4
    repeat_rate[high_spender_mask] = np.clip(repeat_rate[high_spender_mask] + 0.2, 0, 1)

    data = np.vstack([
        visits,
        np.clip(avg_spend, 5, None),
        categories,
        discount_use,
        repeat_rate
    ]).T  # shape (n, 5)
    return data

def standardize(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    std[std == 0] = 1.0
    Xs = (X - mean) / std
    return Xs, mean, std

def compute_pca(Xs, variance_threshold=0.9):
    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    eigenvalues = (S ** 2) / (Xs.shape[0] - 1)
    explained = eigenvalues / eigenvalues.sum()
    cum = np.cumsum(explained)
    k = np.searchsorted(cum, variance_threshold) + 1
    components = Vt[:k]
    return components, explained[:k]

def project(Xs, components):
    return Xs @ components.T

def kmeans(X, k=4, iterations=50):
    n, d = X.shape
    rng = np.random.default_rng(42)
    centers = X[rng.choice(n, k, replace=False)]
    for _ in range(iterations):
        dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else centers[i] for i in range(k)])
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return centers, labels

def main():
    X = generate_synthetic()
    Xs, mean, std = standardize(X)
    components, explained = compute_pca(Xs, variance_threshold=0.9)
    X_pca = project(Xs, components)
    centers, labels = kmeans(X_pca, k=4)

    meta = {
        "mean": mean,
        "std": std,
        "components": components,  # principal axes
        "kmeans_centers": centers
    }
    with open(os.path.join(MODEL_DIR, "pipeline.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print("Training complete.")
    print("PCA components retained:", components.shape[0])
    print("Explained variance (selected):", explained)
    print("KMeans centers (in PCA space):\n", centers)

if __name__ == "__main__":
    main()
