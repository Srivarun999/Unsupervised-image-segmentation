import streamlit as st
import cv2
import numpy as np
import io
from PIL import Image
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Unsupervised Image Segmentation",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0d1117; }
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

    .title-banner {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 100%);
        border: 1px solid #1f6feb;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .title-banner h1 {
        color: #58a6ff;
        font-size: 2rem;
        margin: 0;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .title-banner p {
        color: #8b949e;
        margin: 0.4rem 0 0 0;
        font-size: 0.95rem;
    }

    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card .label { color: #8b949e; font-size: 0.8rem; margin-bottom: 0.3rem; }
    .metric-card .value { color: #58a6ff; font-size: 1.6rem; font-weight: 700; }
    .metric-card .hint  { color: #3fb950; font-size: 0.75rem; margin-top: 0.2rem; }

    .hopkins-card {
        border-radius: 10px;
        padding: 1rem 1.4rem;
        margin: 0.8rem 0;
        border: 1px solid;
    }
    .hopkins-good  { background: #0d2137; border-color: #3fb950; }
    .hopkins-warn  { background: #2d2100; border-color: #d29922; }
    .hopkins-bad   { background: #2d0f0f; border-color: #f85149; }

    .section-header {
        color: #c9d1d9;
        font-size: 1rem;
        font-weight: 600;
        border-bottom: 1px solid #21262d;
        padding-bottom: 0.4rem;
        margin: 1rem 0 0.8rem 0;
    }

    .cluster-chip {
        display: inline-block;
        background: #21262d;
        border: 1px solid #30363d;
        border-radius: 20px;
        padding: 0.2rem 0.8rem;
        font-size: 0.8rem;
        color: #c9d1d9;
        margin: 2px;
    }

    [data-testid="stSidebar"] {
        background-color: #0d1117 !important;
        border-right: 1px solid #21262d;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stFileUploader label { color: #c9d1d9 !important; }

    .stButton > button {
        background: linear-gradient(135deg, #1f6feb, #388bfd);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.55rem 1.5rem;
        font-weight: 600;
        width: 100%;
        font-size: 0.95rem;
    }
    .stButton > button:hover { background: linear-gradient(135deg, #388bfd, #58a6ff); }

    .stDownloadButton > button {
        background: #21262d;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 8px;
        width: 100%;
    }

    .img-box {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 0.8rem;
        text-align: center;
    }
    .img-box p { color: #8b949e; font-size: 0.85rem; margin: 0.4rem 0 0 0; }

    .info-box {
        background: #0d2137;
        border: 1px solid #1f6feb;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        color: #8b949e;
        font-size: 0.85rem;
        margin: 0.5rem 0;
    }

    .stTabs [data-baseweb="tab-list"] { background: #161b22; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #8b949e; }
    .stTabs [aria-selected="true"] { color: #58a6ff !important; }

    .element-container iframe { border-radius: 8px; }

    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ────────────────────────────────────────────────────────────

def load_image(uploaded_file):
    """Load and preprocess uploaded image."""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (256, 256))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


def flatten_image(img_rgb):
    """Flatten image to 2D array of pixels."""
    return img_rgb.reshape((-1, 3)).astype(np.float32)


def preprocess_for_clustering(flat_img, method='minmax'):
    """
    Preprocess pixel data for clustering.
    
    Args:
        flat_img: Flattened image array (N, 3)
        method: 'minmax', 'standard', or 'normalize'
    
    Returns:
        Preprocessed array
    """
    if method == 'minmax':
        scaler = MinMaxScaler()
        return scaler.fit_transform(flat_img)
    elif method == 'standard':
        scaler = StandardScaler()
        return scaler.fit_transform(flat_img)
    elif method == 'normalize':
        return flat_img / 255.0
    else:
        return flat_img


def compute_hopkins_statistic(data, sample_size=None, n_iterations=10):
    """
    Compute Hopkins statistic with improved accuracy.
    
    The Hopkins statistic tests the spatial randomness of data.
    H ≈ 0.5 indicates uniform random distribution (no clusters)
    H > 0.75 indicates significant clustering tendency
    H < 0.25 indicates regularly spaced data
    
    Args:
        data: Input data array (N, D)
        sample_size: Number of samples (default: min(100, N/10))
        n_iterations: Number of iterations for averaging
    
    Returns:
        Hopkins statistic value between 0 and 1
    """
    n, d = data.shape
    
    # Determine sample size
    if sample_size is None:
        sample_size = min(100, max(10, n // 10))
    sample_size = min(sample_size, n // 2)
    
    if sample_size < 5:
        return 0.5  # Not enough data
    
    # Normalize data for consistent distance calculations
    scaler = MinMaxScaler()
    data_normalized = scaler.fit_transform(data)
    
    hopkins_values = []
    
    for iteration in range(n_iterations):
        rng = np.random.default_rng(42 + iteration)
        
        # Randomly sample points from dataset
        sample_indices = rng.choice(n, size=sample_size, replace=False)
        sample_points = data_normalized[sample_indices]
        
        # Generate uniform random points within data bounds
        mins = data_normalized.min(axis=0)
        maxs = data_normalized.max(axis=0)
        
        # Add small buffer to avoid edge effects
        buffer = (maxs - mins) * 0.01
        uniform_points = rng.uniform(
            mins - buffer, 
            maxs + buffer, 
            size=(sample_size, d)
        )
        
        # Build k-NN model on original data (excluding sampled points for accuracy)
        remaining_mask = np.ones(n, dtype=bool)
        remaining_mask[sample_indices] = False
        remaining_data = data_normalized[remaining_mask]
        
        if len(remaining_data) < 2:
            remaining_data = data_normalized
        
        nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(remaining_data)
        
        # Compute nearest neighbor distances for sampled data points
        dist_data, _ = nbrs.kneighbors(sample_points)
        w = dist_data.flatten()
        
        # Compute nearest neighbor distances for uniform random points
        dist_uniform, _ = nbrs.kneighbors(uniform_points)
        u = dist_uniform.flatten()
        
        # Use sum of distances raised to power d for better accuracy
        # This accounts for the dimensionality of the data
        w_sum = np.sum(w ** d)
        u_sum = np.sum(u ** d)
        
        # Compute Hopkins statistic
        if w_sum + u_sum > 0:
            H = u_sum / (u_sum + w_sum)
            hopkins_values.append(H)
    
    if not hopkins_values:
        return 0.5
    
    # Return median for robustness
    return float(np.median(hopkins_values))


def compute_hopkins_with_confidence(data, sample_size=None, n_iterations=30):
    """
    Compute Hopkins statistic with confidence interval.
    
    Returns:
        tuple: (mean_hopkins, std_hopkins, confidence_interval)
    """
    n, d = data.shape
    
    if sample_size is None:
        sample_size = min(100, max(10, n // 10))
    sample_size = min(sample_size, n // 2)
    
    if sample_size < 5:
        return 0.5, 0.0, (0.5, 0.5)
    
    scaler = MinMaxScaler()
    data_normalized = scaler.fit_transform(data)
    
    hopkins_values = []
    
    for iteration in range(n_iterations):
        rng = np.random.default_rng(iteration * 7 + 13)
        
        sample_indices = rng.choice(n, size=sample_size, replace=False)
        sample_points = data_normalized[sample_indices]
        
        mins = data_normalized.min(axis=0)
        maxs = data_normalized.max(axis=0)
        uniform_points = rng.uniform(mins, maxs, size=(sample_size, d))
        
        remaining_mask = np.ones(n, dtype=bool)
        remaining_mask[sample_indices] = False
        remaining_data = data_normalized[remaining_mask]
        
        if len(remaining_data) < 2:
            remaining_data = data_normalized
        
        nbrs = NearestNeighbors(n_neighbors=1, algorithm='ball_tree').fit(remaining_data)
        
        dist_data, _ = nbrs.kneighbors(sample_points)
        dist_uniform, _ = nbrs.kneighbors(uniform_points)
        
        w = np.sum(dist_data ** d)
        u = np.sum(dist_uniform ** d)
        
        if w + u > 0:
            hopkins_values.append(u / (u + w))
    
    if not hopkins_values:
        return 0.5, 0.0, (0.5, 0.5)
    
    mean_h = np.mean(hopkins_values)
    std_h = np.std(hopkins_values)
    ci_low = np.percentile(hopkins_values, 2.5)
    ci_high = np.percentile(hopkins_values, 97.5)
    
    return float(mean_h), float(std_h), (float(ci_low), float(ci_high))


def get_hopkins_label(H, std=None):
    """Get Hopkins interpretation with optional confidence info."""
    if H >= 0.75:
        status = "good"
        title = "🟢 Highly Clusterable"
        msg = f"Hopkins = {H:.3f}"
        if std:
            msg += f" (±{std:.3f})"
        msg += " — Data shows strong cluster structure. Segmentation will yield meaningful results."
    elif H >= 0.5:
        status = "warn"
        title = "🟡 Moderately Clusterable"
        msg = f"Hopkins = {H:.3f}"
        if std:
            msg += f" (±{std:.3f})"
        msg += " — Moderate clustering tendency. Results may vary; try adjusting parameters."
    else:
        status = "bad"
        title = "🔴 Low Clusterability"
        msg = f"Hopkins = {H:.3f}"
        if std:
            msg += f" (±{std:.3f})"
        msg += " — Data may not cluster well. Consider a different image or algorithm."
    
    return status, title, msg


def elbow_curve(flat_img, max_k=10):
    """Compute WCSS for elbow method."""
    wcss = []
    ks = range(2, max_k + 1)
    
    # Normalize and subsample for speed
    sample = preprocess_for_clustering(flat_img[::4], 'minmax')
    
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42, max_iter=300)
        km.fit(sample)
        wcss.append(km.inertia_)
    
    return list(ks), wcss


def compute_gap_statistic(data, max_k=10, n_references=5):
    """
    Compute Gap statistic for optimal cluster number determination.
    
    Returns:
        tuple: (gap_values, optimal_k)
    """
    sample = data[::4]  # Subsample
    sample_normalized = preprocess_for_clustering(sample, 'minmax')
    
    gaps = []
    s_values = []
    
    for k in range(1, max_k + 1):
        # Fit KMeans on actual data
        km = KMeans(n_clusters=k, n_init=5, random_state=42, max_iter=100)
        km.fit(sample_normalized)
        log_wk = np.log(km.inertia_ + 1e-10)
        
        # Generate reference datasets and compute their inertias
        ref_inertias = []
        mins = sample_normalized.min(axis=0)
        maxs = sample_normalized.max(axis=0)
        
        for _ in range(n_references):
            ref_data = np.random.uniform(mins, maxs, sample_normalized.shape)
            km_ref = KMeans(n_clusters=k, n_init=3, random_state=42, max_iter=50)
            km_ref.fit(ref_data)
            ref_inertias.append(np.log(km_ref.inertia_ + 1e-10))
        
        log_wk_ref = np.mean(ref_inertias)
        sdk = np.std(ref_inertias) * np.sqrt(1 + 1/n_references)
        
        gap = log_wk_ref - log_wk
        gaps.append(gap)
        s_values.append(sdk)
    
    # Find optimal k using gap criterion
    optimal_k = 1
    for i in range(len(gaps) - 1):
        if gaps[i] >= gaps[i + 1] - s_values[i + 1]:
            optimal_k = i + 1
            break
    else:
        optimal_k = np.argmax(gaps) + 1
    
    return gaps, optimal_k


def kdistance_plot(flat_img, k=4):
    """Compute k-distance for DBSCAN epsilon estimation."""
    sample = preprocess_for_clustering(flat_img[::8], 'minmax')
    nbrs = NearestNeighbors(n_neighbors=k).fit(sample)
    distances, _ = nbrs.kneighbors(sample)
    kd = np.sort(distances[:, -1])[::-1]
    return kd


def estimate_dbscan_eps(flat_img, k=4):
    """
    Estimate optimal epsilon for DBSCAN using knee detection.
    
    Returns:
        tuple: (estimated_eps, k_distances)
    """
    sample = preprocess_for_clustering(flat_img[::8], 'minmax')
    nbrs = NearestNeighbors(n_neighbors=k).fit(sample)
    distances, _ = nbrs.kneighbors(sample)
    kd = np.sort(distances[:, -1])
    
    # Find knee using second derivative
    if len(kd) > 10:
        # Smooth the curve
        window = min(50, len(kd) // 10)
        kd_smooth = np.convolve(kd, np.ones(window)/window, mode='valid')
        
        # Compute second derivative
        d2 = np.diff(np.diff(kd_smooth))
        
        # Find point of maximum curvature
        knee_idx = np.argmax(d2) + window // 2
        eps_estimate = kd[min(knee_idx, len(kd) - 1)]
    else:
        eps_estimate = np.median(kd)
    
    return float(eps_estimate), kd[::-1]


def segment_kmeans(flat_img, n_clusters, init, max_iter):
    """Perform K-Means segmentation."""
    # Normalize for better clustering
    normalized = preprocess_for_clustering(flat_img, 'minmax')
    
    model = KMeans(
        n_clusters=n_clusters, 
        init=init, 
        max_iter=max_iter, 
        n_init=10, 
        random_state=42,
        tol=1e-4
    )
    labels = model.fit_predict(normalized)
    return labels, model


def segment_dbscan(flat_img, eps, min_samples):
    """Perform DBSCAN segmentation with improved accuracy."""
    # Normalize data
    normalized = preprocess_for_clustering(flat_img, 'minmax')
    
    # Scale epsilon to normalized space
    eps_scaled = eps / 255.0
    
    # Subsample for initial clustering
    sample_step = 4
    sample_idx = np.arange(0, len(normalized), sample_step)
    sample = normalized[sample_idx]
    
    model = DBSCAN(eps=eps_scaled, min_samples=min_samples, n_jobs=-1, metric='euclidean')
    sample_labels = model.fit_predict(sample)
    
    # Propagate labels to all pixels using nearest neighbors
    # Only use core samples for propagation to reduce noise
    core_mask = np.zeros(len(sample), dtype=bool)
    if hasattr(model, 'core_sample_indices_') and model.core_sample_indices_ is not None:
        core_mask[model.core_sample_indices_] = True
    
    if core_mask.sum() > 0:
        core_samples = sample[core_mask]
        core_labels = sample_labels[core_mask]
        
        nbrs = NearestNeighbors(n_neighbors=1).fit(core_samples)
        distances, indices = nbrs.kneighbors(normalized)
        
        labels = core_labels[indices.flatten()]
        
        # Mark distant points as noise
        threshold = eps_scaled * 2
        labels[distances.flatten() > threshold] = -1
    else:
        # Fallback: use all samples
        nbrs = NearestNeighbors(n_neighbors=1).fit(sample)
        _, indices = nbrs.kneighbors(normalized)
        labels = sample_labels[indices.flatten()]
    
    return labels, model


def segment_gmm(flat_img, n_components, covariance_type, max_iter):
    """Perform GMM segmentation."""
    normalized = preprocess_for_clustering(flat_img, 'minmax')
    
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        max_iter=max_iter,
        random_state=42,
        n_init=5,
        init_params='k-means++',
        tol=1e-4
    )
    model.fit(normalized)
    labels = model.predict(normalized)
    
    return labels, model


def colorize_labels(labels, img_shape):
    """Create colored segmentation visualization."""
    unique = np.unique(labels)
    
    # Use a perceptually distinct color palette
    rng = np.random.default_rng(7)
    
    # Generate colors with good separation
    n_colors = len(unique)
    if n_colors <= 10:
        # Use tab10 colormap for up to 10 colors
        cmap = plt.cm.tab10
        palette = (np.array([cmap(i)[:3] for i in range(n_colors)]) * 255).astype(np.uint8)
    else:
        # Generate random but distinct colors
        palette = rng.integers(40, 220, size=(n_colors, 3), dtype=np.uint8)
    
    color_map = {lbl: palette[i] for i, lbl in enumerate(unique)}
    color_map[-1] = np.array([20, 20, 20], dtype=np.uint8)  # Noise = dark
    
    colored = np.array([color_map[l] for l in labels], dtype=np.uint8)
    return colored.reshape(img_shape)


def compute_metrics(flat_img, labels):
    """
    Compute clustering quality metrics with improved accuracy.
    
    Returns:
        dict with silhouette, davies_bouldin, calinski_harabasz scores
    """
    unique = np.unique(labels[labels != -1])
    
    if len(unique) < 2:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    
    # Normalize data for consistent metrics
    normalized = preprocess_for_clustering(flat_img, 'minmax')
    
    # Filter out noise
    mask = labels != -1
    data_filtered = normalized[mask]
    labels_filtered = labels[mask]
    
    # Subsample for speed while maintaining accuracy
    n_samples = len(data_filtered)
    max_samples = 10000
    
    if n_samples > max_samples:
        # Stratified sampling to maintain cluster proportions
        indices = []
        for lbl in unique:
            lbl_indices = np.where(labels_filtered == lbl)[0]
            n_take = max(10, int(len(lbl_indices) * max_samples / n_samples))
            if len(lbl_indices) > n_take:
                chosen = np.random.choice(lbl_indices, n_take, replace=False)
            else:
                chosen = lbl_indices
            indices.extend(chosen)
        
        indices = np.array(indices)
        data_sub = data_filtered[indices]
        labels_sub = labels_filtered[indices]
    else:
        data_sub = data_filtered
        labels_sub = labels_filtered
    
    if len(np.unique(labels_sub)) < 2 or len(data_sub) < 10:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    
    try:
        sil = silhouette_score(data_sub, labels_sub)
        db = davies_bouldin_score(data_sub, labels_sub)
        ch = calinski_harabasz_score(data_sub, labels_sub)
        
        return {
            "silhouette": round(float(sil), 4),
            "davies_bouldin": round(float(db), 4),
            "calinski_harabasz": round(float(ch), 2)
        }
    except Exception:
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}


def compute_all_metrics(flat_img, labels):
    """
    Compute comprehensive clustering metrics.
    
    Returns:
        dict with all metrics
    """
    basic_metrics = compute_metrics(flat_img, labels)
    
    # Add cluster statistics
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels[unique_labels != -1])
    n_noise = np.sum(labels == -1)
    noise_pct = round(100 * n_noise / len(labels), 2)
    
    # Compute cluster sizes
    cluster_sizes = {}
    for lbl in unique_labels:
        if lbl != -1:
            cluster_sizes[int(lbl)] = int(np.sum(labels == lbl))
    
    # Compute cluster compactness (average within-cluster variance)
    normalized = preprocess_for_clustering(flat_img, 'minmax')
    compactness = []
    for lbl in unique_labels:
        if lbl != -1:
            cluster_data = normalized[labels == lbl]
            if len(cluster_data) > 1:
                variance = np.var(cluster_data, axis=0).mean()
                compactness.append(variance)
    
    avg_compactness = np.mean(compactness) if compactness else None
    
    return {
        **basic_metrics,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_pct": noise_pct,
        "cluster_sizes": cluster_sizes,
        "avg_compactness": round(float(avg_compactness), 4) if avg_compactness else None
    }


def img_to_bytes(img_array):
    """Convert image array to bytes for download."""
    pil_img = Image.fromarray(img_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def plot_elbow(ks, wcss, optimal_k=None):
    """Plot elbow curve with optional optimal k marker."""
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")
    
    ax.plot(ks, wcss, marker='o', color='#58a6ff', linewidth=2, markersize=6)
    
    if optimal_k and optimal_k in ks:
        idx = ks.index(optimal_k)
        ax.axvline(x=optimal_k, color='#3fb950', linestyle='--', linewidth=1.5, label=f'Suggested k={optimal_k}')
        ax.scatter([optimal_k], [wcss[idx]], color='#3fb950', s=100, zorder=5, marker='*')
        ax.legend(facecolor="#21262d", labelcolor="#c9d1d9", fontsize=8)
    
    ax.set_xlabel("Number of Clusters (k)", color="#8b949e", fontsize=9)
    ax.set_ylabel("WCSS", color="#8b949e", fontsize=9)
    ax.set_title("Elbow Curve", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig


def plot_gap_statistic(gaps, optimal_k):
    """Plot Gap statistic."""
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")
    
    ks = range(1, len(gaps) + 1)
    ax.plot(ks, gaps, marker='o', color='#a371f7', linewidth=2, markersize=6)
    ax.axvline(x=optimal_k, color='#3fb950', linestyle='--', linewidth=1.5, label=f'Optimal k={optimal_k}')
    
    ax.set_xlabel("Number of Clusters (k)", color="#8b949e", fontsize=9)
    ax.set_ylabel("Gap Statistic", color="#8b949e", fontsize=9)
    ax.set_title("Gap Statistic", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    ax.legend(facecolor="#21262d", labelcolor="#c9d1d9", fontsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig


def plot_kdistance(kd, eps_estimate=None):
    """Plot k-distance graph with epsilon suggestion."""
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")
    
    ax.plot(kd[:500], color='#f78166', linewidth=1.5)
    
    if eps_estimate:
        ax.axhline(y=eps_estimate/255.0, color='#3fb950', linestyle='--', 
                   linewidth=1.5, label=f'Suggested ε≈{eps_estimate:.1f}')
        ax.legend(facecolor="#21262d", labelcolor="#c9d1d9", fontsize=8)
    
    ax.set_xlabel("Points (sorted)", color="#8b949e", fontsize=9)
    ax.set_ylabel("k-distance", color="#8b949e", fontsize=9)
    ax.set_title("k-Distance Graph (ε guidance)", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig


def plot_cluster_distribution(labels):
    """Plot cluster size distribution."""
    unique, counts = np.unique(labels, return_counts=True)
    labels_str = ["Noise" if l == -1 else f"C{l}" for l in unique]
    colors = ["#f85149" if l == -1 else plt.cm.tab10(i % 10) for i, l in enumerate(unique)]
    
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")
    
    bars = ax.bar(labels_str, counts, color=colors, edgecolor="#30363d", linewidth=0.5)
    
    # Add percentage labels on bars
    total = counts.sum()
    for bar, count in zip(bars, counts):
        pct = 100 * count / total
        if pct > 5:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + total*0.01,
                   f'{pct:.1f}%', ha='center', va='bottom', color='#8b949e', fontsize=7)
    
    ax.set_xlabel("Cluster", color="#8b949e", fontsize=9)
    ax.set_ylabel("Pixel Count", color="#8b949e", fontsize=9)
    ax.set_title("Cluster Size Distribution", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig


def plot_pca_scatter(flat_img, labels):
    """Plot PCA projection of clusters."""
    mask = labels != -1
    sub = flat_img[mask][::20]
    sub_labels = labels[mask][::20]
    
    if len(sub) < 10:
        return None
    
    # Normalize before PCA
    sub_normalized = preprocess_for_clustering(sub, 'standard')
    
    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(sub_normalized)
    
    fig, ax = plt.subplots(figsize=(5, 3.5))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")
    
    unique_labels = np.unique(sub_labels)
    cmap = plt.cm.tab10
    
    for i, lbl in enumerate(unique_labels):
        m = sub_labels == lbl
        ax.scatter(proj[m, 0], proj[m, 1], s=4, alpha=0.5,
                  color=cmap(i % 10), label=f"C{lbl}")
    
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", color="#8b949e", fontsize=9)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", color="#8b949e", fontsize=9)
    ax.set_title("PCA Feature Space", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9",
             markerscale=3, loc="upper right")
    plt.tight_layout()
    return fig


def plot_color_histogram(img_rgb, segmented_rgb):
    """Plot color histogram comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    fig.patch.set_facecolor("#161b22")
    ch_colors = ['#f85149', '#3fb950', '#58a6ff']
    ch_names = ['Red', 'Green', 'Blue']
    
    for ax, data, title in zip(axes, [img_rgb, segmented_rgb], ["Original", "Segmented"]):
        ax.set_facecolor("#0d1117")
        for ch, col, name in zip(range(3), ch_colors, ch_names):
            hist = cv2.calcHist([data], [ch], None, [64], [0, 256])
            ax.plot(hist, color=col, linewidth=1.2, label=name)
        ax.set_title(title, color="#c9d1d9", fontsize=9)
        ax.tick_params(colors="#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9")
    
    plt.tight_layout()
    return fig


def draw_boundaries(img_rgb, labels):
    """Draw cluster boundaries on image."""
    label_img = labels.reshape(256, 256).astype(np.int32)
    overlay = img_rgb.copy()
    
    for i in range(1, 255):
        for j in range(1, 255):
            center = label_img[i, j]
            if (center != label_img[i+1, j] or 
                center != label_img[i, j+1] or
                center != label_img[i-1, j] or 
                center != label_img[i, j-1]):
                overlay[i, j] = [255, 255, 0]
    
    return overlay


# ─── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<p style="color:#58a6ff;font-size:1.1rem;font-weight:700;">⚙️ Configuration</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Image upload
    st.markdown('<p class="section-header">📁 Upload Image</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Supported: JPG, PNG, BMP",
        type=["jpg", "jpeg", "png", "bmp"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown('<p class="section-header">🧠 Segmentation Algorithm</p>', unsafe_allow_html=True)
    algorithm = st.selectbox(
        "Algorithm",
        ["K-Means", "DBSCAN", "Gaussian Mixture Model (GMM)"],
        label_visibility="collapsed"
    )
    
    st.markdown('<p class="section-header">🎛️ Algorithm Parameters</p>', unsafe_allow_html=True)
    
    if algorithm == "K-Means":
        n_clusters = st.slider("Number of Clusters (k)", 2, 15, 5)
        init_method = st.selectbox("Initialization", ["k-means++", "random"])
        max_iter = st.slider("Max Iterations", 50, 500, 200)
        show_elbow = st.checkbox("Show Elbow Curve", value=True)
        show_gap = st.checkbox("Show Gap Statistic", value=False)
    
    elif algorithm == "DBSCAN":
        eps = st.slider("Epsilon (ε)", 1.0, 100.0, 15.0, step=0.5)
        min_samples = st.slider("Min Samples", 2, 50, 10)
        show_kdist = st.checkbox("Show k-Distance Graph", value=True)
        auto_eps = st.checkbox("Auto-estimate ε", value=False)
    
    else:  # GMM
        n_components = st.slider("Number of Components", 2, 15, 5)
        cov_type = st.selectbox("Covariance Type", ["full", "tied", "diag", "spherical"])
        gmm_max_iter = st.slider("Max Iterations", 50, 500, 200)
    
    st.markdown("---")
    show_boundary = st.checkbox("Show Cluster Boundaries", value=False)
    show_detailed_hopkins = st.checkbox("Detailed Hopkins Analysis", value=False)
    run_btn = st.button("▶ Run Segmentation")
    
    st.markdown("---")
    st.markdown('<p style="color:#484f58;font-size:0.75rem;text-align:center;">Unsupervised Image Segmentation<br>Enhanced Metrics Version</p>', unsafe_allow_html=True)


# ─── Main Layout ────────────────────────────────────────────────────────────────

st.markdown("""
<div class="title-banner">
    <h1>🔬 Unsupervised Image Segmentation</h1>
    <p>Cluster Tendency Evaluation &nbsp;|&nbsp; K-Means · DBSCAN · GMM &nbsp;|&nbsp; Real-Time Visualization</p>
</div>
""", unsafe_allow_html=True)

# State management
if "results" not in st.session_state:
    st.session_state.results = None

if uploaded_file is None:
    st.markdown("""
    <div class="info-box" style="text-align:center;padding:2rem;">
        <p style="font-size:2.5rem;margin:0;">📤</p>
        <p style="font-size:1rem;color:#58a6ff;margin:0.5rem 0 0.3rem 0;">Upload an image from the sidebar to begin</p>
        <p style="margin:0;">Supports JPG, PNG, BMP &nbsp;·&nbsp; All formats resized to 256×256 for processing</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Load image
img_rgb = load_image(uploaded_file)
flat_img = flatten_image(img_rgb)

# ─── Hopkins Statistic ──────────────────────────────────────────────────────────
with st.spinner("Computing cluster tendency..."):
    if show_detailed_hopkins:
        H_mean, H_std, (ci_low, ci_high) = compute_hopkins_with_confidence(flat_img)
        hop_class, hop_title, hop_msg = get_hopkins_label(H_mean, H_std)
        
        st.markdown(f"""
        <div class="hopkins-card hopkins-{hop_class}">
            <strong style="color:#c9d1d9;">{hop_title}</strong><br>
            <span style="font-size:0.85rem;">{hop_msg}</span><br>
            <span style="font-size:0.8rem;color:#8b949e;">95% CI: [{ci_low:.3f}, {ci_high:.3f}]</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        H = compute_hopkins_statistic(flat_img)
        hop_class, hop_title, hop_msg = get_hopkins_label(H)
        
        st.markdown(f"""
        <div class="hopkins-card hopkins-{hop_class}">
            <strong style="color:#c9d1d9;">{hop_title}</strong><br>
            <span style="font-size:0.85rem;">{hop_msg}</span>
        </div>
        """, unsafe_allow_html=True)

# ─── Auto-estimate DBSCAN epsilon ───────────────────────────────────────────────
if algorithm == "DBSCAN" and auto_eps:
    with st.spinner("Estimating optimal ε..."):
        eps_estimate, _ = estimate_dbscan_eps(flat_img)
        st.info(f"📊 Auto-estimated ε ≈ {eps_estimate:.1f} (based on k-distance knee detection)")
        eps = eps_estimate

# ─── Run Segmentation ───────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("Segmenting image..."):
        try:
            if algorithm == "K-Means":
                labels, model = segment_kmeans(flat_img, n_clusters, init_method, max_iter)
            elif algorithm == "DBSCAN":
                labels, model = segment_dbscan(flat_img, eps, min_samples)
            else:
                labels, model = segment_gmm(flat_img, n_components, cov_type, gmm_max_iter)
            
            segmented_rgb = colorize_labels(labels, img_rgb.shape)
            metrics = compute_all_metrics(flat_img, labels)
            
            if show_boundary:
                display_seg = draw_boundaries(segmented_rgb, labels)
            else:
                display_seg = segmented_rgb
            
            st.session_state.results = {
                "labels": labels,
                "segmented_rgb": segmented_rgb,
                "display_seg": display_seg,
                "img_rgb": img_rgb,
                "flat_img": flat_img,
                "metrics": metrics,
                "algorithm": algorithm,
            }
        except Exception as e:
            st.error(f"Segmentation failed: {e}")
            st.stop()

# ─── Results Display ────────────────────────────────────────────────────────────
if st.session_state.results:
    R = st.session_state.results
    M = R["metrics"]
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🖼️ Comparison", "📊 Metrics & Charts", "🔵 Cluster Analysis", "🔬 Feature Space"])
    
    # ── Tab 1: Comparison ────────────────────────────────────────────────────────
    with tab1:
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            st.markdown('<div class="img-box">', unsafe_allow_html=True)
            st.image(R["img_rgb"], caption="Original Image", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="img-box">', unsafe_allow_html=True)
            st.image(R["display_seg"], caption=f"Segmented — {R['algorithm']}", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Download
        st.markdown("&nbsp;")
        col_dl1, col_dl2, col_dl3 = st.columns([1, 1, 1])
        with col_dl2:
            img_bytes = img_to_bytes(R["display_seg"])
            st.download_button(
                "⬇️ Download Segmented Image",
                data=img_bytes,
                file_name="segmented_output.png",
                mime="image/png"
            )
        
        # Color histogram
        st.markdown('<p class="section-header">📈 Color Histogram Comparison</p>', unsafe_allow_html=True)
        hist_fig = plot_color_histogram(R["img_rgb"], R["segmented_rgb"])
        st.pyplot(hist_fig, use_container_width=True)
        plt.close(hist_fig)
    
    # ── Tab 2: Metrics & Charts ─────────────────────────────────────────────────
    with tab2:
        st.markdown('<p class="section-header">📐 Clustering Quality Metrics</p>', unsafe_allow_html=True)
        
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            sil_val = f"{M['silhouette']:.3f}" if M['silhouette'] is not None else "N/A"
            sil_hint = "Range: [-1, 1]" if M['silhouette'] is not None else ""
            st.markdown(f'<div class="metric-card"><div class="label">Silhouette Score</div><div class="value">{sil_val}</div><div class="hint">Higher is better · {sil_hint}</div></div>', unsafe_allow_html=True)
        with m2:
            db_val = f"{M['davies_bouldin']:.3f}" if M['davies_bouldin'] is not None else "N/A"
            st.markdown(f'<div class="metric-card"><div class="label">Davies-Bouldin Index</div><div class="value">{db_val}</div><div class="hint">Lower is better · ≥0</div></div>', unsafe_allow_html=True)
        with m3:
            ch_val = f"{M['calinski_harabasz']:,.0f}" if M['calinski_harabasz'] is not None else "N/A"
            st.markdown(f'<div class="metric-card"><div class="label">Calinski-Harabasz</div><div class="value">{ch_val}</div><div class="hint">Higher is better</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="label">Clusters Found</div><div class="value">{M["n_clusters"]}</div><div class="hint">Noise: {M["noise_pct"]}%</div></div>', unsafe_allow_html=True)
        
        # Additional metrics row
        if M.get("avg_compactness") is not None:
            st.markdown("&nbsp;")
            m5, m6, m7, m8 = st.columns(4)
            with m5:
                st.markdown(f'<div class="metric-card"><div class="label">Avg Compactness</div><div class="value">{M["avg_compactness"]:.4f}</div><div class="hint">Lower = tighter clusters</div></div>', unsafe_allow_html=True)
        
        st.markdown("&nbsp;")
        ch1, ch2 = st.columns(2, gap="medium")
        
        with ch1:
            dist_fig = plot_cluster_distribution(R["labels"])
            st.pyplot(dist_fig, use_container_width=True)
            plt.close(dist_fig)
        
        with ch2:
            if R["algorithm"] == "K-Means":
                if show_elbow:
                    with st.spinner("Computing elbow curve..."):
                        ks, wcss = elbow_curve(R["flat_img"])
                        # Find elbow point using simple heuristic
                        if len(wcss) > 2:
                            diffs = np.diff(wcss)
                            elbow_k = ks[np.argmin(diffs) + 1] if len(diffs) > 0 else None
                        else:
                            elbow_k = None
                    elbow_fig = plot_elbow(ks, wcss, elbow_k)
                    st.pyplot(elbow_fig, use_container_width=True)
                    plt.close(elbow_fig)
                
                if show_gap:
                    with st.spinner("Computing gap statistic..."):
                        gaps, optimal_k = compute_gap_statistic(R["flat_img"])
                    gap_fig = plot_gap_statistic(gaps, optimal_k)
                    st.pyplot(gap_fig, use_container_width=True)
                    plt.close(gap_fig)
                    
            elif R["algorithm"] == "DBSCAN" and show_kdist:
                with st.spinner("Computing k-distance..."):
                    eps_est, kd = estimate_dbscan_eps(R["flat_img"])
                kd_fig = plot_kdistance(kd, eps_est)
                st.pyplot(kd_fig, use_container_width=True)
                plt.close(kd_fig)
            else:
                st.markdown("""
                <div class="info-box" style="margin-top:1rem;">
                    <strong style="color:#58a6ff;">GMM — Model Selection</strong><br>
                    GMM uses Expectation-Maximization. For optimal component count,
                    compare Calinski-Harabasz scores across different <em>n_components</em> values.
                    The highest score indicates the best fit.
                </div>
                """, unsafe_allow_html=True)
    
    # ── Tab 3: Cluster Analysis ──────────────────────────────────────────────────
    with tab3:
        labels = R["labels"]
        img_rgb = R["img_rgb"]
        unique_labels = np.unique(labels)
        
        st.markdown('<p class="section-header">🔵 Individual Cluster Breakdown</p>', unsafe_allow_html=True)
        
        valid_labels = [l for l in unique_labels if l != -1]
        n_cols = min(4, len(valid_labels))
        
        if n_cols > 0:
            rows = [valid_labels[i:i+n_cols] for i in range(0, len(valid_labels), n_cols)]
            
            for row_lbls in rows:
                cols = st.columns(n_cols, gap="small")
                for col, lbl in zip(cols, row_lbls):
                    mask = (labels == lbl).reshape(256, 256)
                    cluster_img = np.zeros_like(img_rgb)
                    cluster_img[mask] = img_rgb[mask]
                    
                    pixel_count = int(mask.sum())
                    pct = round(100 * pixel_count / (256 * 256), 1)
                    mean_color = img_rgb[mask].mean(axis=0).astype(int) if pixel_count > 0 else [0, 0, 0]
                    hex_color = "#{:02x}{:02x}{:02x}".format(*mean_color)
                    
                    with col:
                        st.image(cluster_img, use_container_width=True)
                        st.markdown(f"""
                        <div style="background:#161b22;border:1px solid #30363d;border-radius:8px;padding:0.5rem;text-align:center;margin-top:0.3rem;">
                            <span style="color:#58a6ff;font-weight:700;">Cluster {lbl}</span><br>
                            <span style="color:#8b949e;font-size:0.8rem;">{pixel_count:,} px ({pct}%)</span><br>
                            <span style="display:inline-block;width:14px;height:14px;background:{hex_color};border-radius:3px;vertical-align:middle;margin-right:4px;"></span>
                            <span style="color:#8b949e;font-size:0.78rem;">RGB ({mean_color[0]}, {mean_color[1]}, {mean_color[2]})</span>
                        </div>
                        """, unsafe_allow_html=True)
        
        if -1 in unique_labels:
            noise_count = int((labels == -1).sum())
            st.markdown(f"""
            <div class="info-box">
                ⚠️ <strong>DBSCAN Noise:</strong> {noise_count:,} pixels ({round(100*noise_count/len(labels),1)}%) classified as noise.
                Try reducing <em>min_samples</em> or increasing <em>ε</em> to absorb more points.
            </div>
            """, unsafe_allow_html=True)
    
    # ── Tab 4: Feature Space ─────────────────────────────────────────────────────
    with tab4:
        st.markdown('<p class="section-header">🔬 PCA 2D Feature Space Projection</p>', unsafe_allow_html=True)
        pca_fig = plot_pca_scatter(R["flat_img"], R["labels"])
        if pca_fig:
            st.pyplot(pca_fig, use_container_width=True)
            plt.close(pca_fig)
        else:
            st.warning("Not enough data points for PCA projection.")
        
        st.markdown("""
        <div class="info-box">
            <strong style="color:#58a6ff;">About this plot:</strong><br>
            PCA projects the 3D RGB pixel feature space into 2 principal components.
            Well-separated clusters in this view indicate strong clusterability.
            Overlapping blobs suggest the image may benefit from more clusters or a different algorithm.
        </div>
        """, unsafe_allow_html=True)

else:
    # Show image preview and instructions
    st.markdown("---")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.image(img_rgb, caption="Uploaded Image (256×256)", use_container_width=True)
    with c2:
        st.markdown("""
        <div class="info-box" style="margin-top:0.5rem;">
            <strong style="color:#58a6ff;">Quick Start Guide</strong><br><br>
            1. Your image has been loaded and cluster tendency evaluated above.<br><br>
            2. Select a segmentation algorithm from the sidebar:<br>
            &nbsp;&nbsp;• <strong>K-Means</strong> — fast, best for images with distinct color zones<br>
            &nbsp;&nbsp;• <strong>DBSCAN</strong> — noise-robust, handles irregular shapes<br>
            &nbsp;&nbsp;• <strong>GMM</strong> — probabilistic, best for overlapping regions<br><br>
            3. Tune the parameters using the sliders.<br><br>
            4. Click <strong>▶ Run Segmentation</strong> to process.
        </div>
        """, unsafe_allow_html=True)
