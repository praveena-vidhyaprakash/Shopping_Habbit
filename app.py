import os
import pickle
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
PIPELINE_PATH = os.path.join(MODEL_DIR, "pipeline.pkl")

# Load pipeline
with open(PIPELINE_PATH, "rb") as f:
    meta = pickle.load(f)
mean = meta["mean"]
std = meta["std"]
components = meta["components"]
kmeans_centers = meta["kmeans_centers"]

PERSONA_LABELS = {
    0: "Bargain Browser",
    1: "Loyal High-Spender",
    2: "Frequent Low-Spender",
    3: "Discount Seeker"
}

app = Flask(__name__, static_folder=".")

def standardize_input(x):
    return (x - mean) / std

def project(x_std):
    return x_std @ components.T

def assign_cluster(pca_vec):
    dists = np.linalg.norm(pca_vec - kmeans_centers, axis=1)
    return int(np.argmin(dists))

@app.route("/recommend", methods=["POST"])
def recommend_route():
    data = request.json
    try:
        user_vec = np.array([
            float(data["visits_per_month"]),
            float(data["avg_spend"]),
            float(data["categories_visited"]),
            float(data["discount_use_pct"]),
            float(data["repeat_visit_rate"])
        ])
    except Exception:
        return jsonify({"error": "Expected numeric fields: visits_per_month, avg_spend, categories_visited, discount_use_pct, repeat_visit_rate"}), 400

    x_std = standardize_input(user_vec)
    pca_vec = project(x_std.reshape(1, -1))[0]
    cluster = assign_cluster(pca_vec)
    persona = PERSONA_LABELS.get(cluster, f"Segment {cluster}")

    return jsonify({
        "persona": persona,
        "cluster": cluster,
        "pca_coordinates": pca_vec.tolist()
    })

@app.route("/")
def index():
    return send_from_directory('.', 'index.html')

if __name__ == "__main__":
    app.run(debug=True)
