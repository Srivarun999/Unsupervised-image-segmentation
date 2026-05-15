# Unsupervised Image Segmentation — Streamlit App

**IARE CSE (Data Science) 2025 — Dasoju Shashank, Singari Sri Varun, Kunchala Teja**

A web-based unsupervised image segmentation tool with cluster tendency evaluation,
supporting K-Means, DBSCAN, and Gaussian Mixture Models (GMM).

---

## Features

- **Cluster Tendency Evaluation** — Hopkins Statistic computed before segmentation
- **Three Algorithms** — K-Means, DBSCAN, GMM with full parameter control
- **Real-Time Visualization** — Side-by-side original vs segmented output
- **Quality Metrics** — Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score
- **Elbow Curve / k-Distance Graph** — Automated parameter guidance
- **Cluster Breakdown** — Per-cluster pixel count, RGB mean, and isolated view
- **PCA Feature Space** — 2D projection of pixel clusters
- **Color Histogram Comparison** — Original vs segmented distributions
- **Boundary Overlay** — Optional cluster edge visualization
- **Download** — Export segmented image as PNG

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

---

## Usage

1. Upload any JPG / PNG / BMP image from the sidebar
2. Check the Hopkins Statistic to assess clusterability
3. Select an algorithm (K-Means / DBSCAN / GMM)
4. Adjust parameters with sliders
5. Click **▶ Run Segmentation**
6. Explore results across the four tabs: Comparison, Metrics, Cluster Analysis, Feature Space

---

## Algorithms

| Algorithm | Best For | Key Parameters |
|-----------|----------|---------------|
| K-Means | Distinct color zones | k (clusters), init, max_iter |
| DBSCAN | Noisy / irregular images | ε (epsilon), min_samples |
| GMM | Overlapping regions | n_components, covariance type |

---

## Project Structure

```
image_segmentation_app/
├── app.py            # Main Streamlit application
├── requirements.txt  # Python dependencies
└── README.md         # This file
```
