import streamlit as st
import cv2
import numpy as np
import base64
import io
from PIL import Image
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
    /* Main background */
    .stApp { background-color: #0d1117; }
    .main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

    /* Title banner */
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

    /* Metric cards */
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

    /* Hopkins card */
    .hopkins-card {
        border-radius: 10px;
        padding: 1rem 1.4rem;
        margin: 0.8rem 0;
        border: 1px solid;
    }
    .hopkins-good  { background: #0d2137; border-color: #3fb950; }
    .hopkins-warn  { background: #2d2100; border-color: #d29922; }
    .hopkins-bad   { background: #2d0f0f; border-color: #f85149; }

    /* Section headers */
    .section-header {
        color: #c9d1d9;
        font-size: 1rem;
        font-weight: 600;
        border-bottom: 1px solid #21262d;
        padding-bottom: 0.4rem;
        margin: 1rem 0 0.8rem 0;
    }

    /* Cluster chip */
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

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0d1117 !important;
        border-right: 1px solid #21262d;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stSlider label,
    [data-testid="stSidebar"] .stFileUploader label { color: #c9d1d9 !important; }

    /* Buttons */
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

    /* Download button */
    .stDownloadButton > button {
        background: #21262d;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 8px;
        width: 100%;
    }

    /* Image containers */
    .img-box {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 0.8rem;
        text-align: center;
    }
    .img-box p { color: #8b949e; font-size: 0.85rem; margin: 0.4rem 0 0 0; }

    /* Info box */
    .info-box {
        background: #0d2137;
        border: 1px solid #1f6feb;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        color: #8b949e;
        font-size: 0.85rem;
        margin: 0.5rem 0;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { background: #161b22; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #8b949e; }
    .stTabs [aria-selected="true"] { color: #58a6ff !important; }

    /* Plotly/matplotlib figure borders */
    .element-container iframe { border-radius: 8px; }

    /* Hide default streamlit elements */
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ────────────────────────────────────────────────────────────

def load_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (256, 256))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


def flatten_image(img_rgb):
    return img_rgb.reshape((-1, 3)).astype(np.float32)


def compute_hopkins_statistic(data, sample_size=100):
    """Compute Hopkins statistic to assess cluster tendency."""
    try:
        n = data.shape[0]
        sample_size = min(sample_size, n // 2)
        if sample_size < 10:
            return 0.5

        rng = np.random.default_rng(42)
        # Sample from data
        idx = rng.choice(n, size=sample_size, replace=False)
        sample = data[idx]

        # Generate uniform random points in bounding box
        mins = data.min(axis=0)
        maxs = data.max(axis=0)
        uniform = rng.uniform(mins, maxs, size=(sample_size, data.shape[1]))

        # Nearest neighbour distances
        nbrs = NearestNeighbors(n_neighbors=2).fit(data)

        d_data, _ = nbrs.kneighbors(sample)
        d_uniform, _ = nbrs.kneighbors(uniform)

        d_data_sum = d_data[:, 1].sum()
        d_uniform_sum = d_uniform[:, 1].sum()

        if d_data_sum + d_uniform_sum == 0:
            return 0.5

        H = d_uniform_sum / (d_uniform_sum + d_data_sum)
        return float(np.clip(H, 0, 1))
    except Exception:
        return 0.5


def get_hopkins_label(H):
    if H >= 0.75:
        return "good", "🟢 Highly Clusterable", f"Hopkins = {H:.3f} — Data shows strong cluster structure. Segmentation will yield meaningful results."
    elif H >= 0.5:
        return "warn", "🟡 Moderately Clusterable", f"Hopkins = {H:.3f} — Moderate clustering tendency. Results may vary; try adjusting parameters."
    else:
        return "bad", "🔴 Low Clusterability", f"Hopkins = {H:.3f} — Data may not cluster well. Consider a different image or algorithm."


def elbow_curve(flat_img, max_k=10):
    wcss = []
    ks = range(2, max_k + 1)
    sample = flat_img[::4]  # subsample for speed
    for k in ks:
        km = KMeans(n_clusters=k, n_init=5, random_state=42, max_iter=100)
        km.fit(sample)
        wcss.append(km.inertia_)
    return list(ks), wcss


def kdistance_plot(flat_img, k=4):
    sample = flat_img[::8]
    nbrs = NearestNeighbors(n_neighbors=k).fit(sample)
    distances, _ = nbrs.kneighbors(sample)
    kd = np.sort(distances[:, -1])[::-1]
    return kd


def segment_kmeans(flat_img, n_clusters, init, max_iter):
    model = KMeans(n_clusters=n_clusters, init=init, max_iter=max_iter, n_init=10, random_state=42)
    labels = model.fit_predict(flat_img)
    return labels, model


def segment_dbscan(flat_img, eps, min_samples):
    # Subsample for speed then propagate labels via nearest neighbours
    sample_idx = np.arange(0, len(flat_img), 4)
    sample = flat_img[sample_idx]
    model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    sample_labels = model.fit_predict(sample)

    # Propagate to all pixels
    nbrs = NearestNeighbors(n_neighbors=1).fit(sample)
    _, indices = nbrs.kneighbors(flat_img)
    labels = sample_labels[indices.flatten()]
    return labels, model


def segment_gmm(flat_img, n_components, covariance_type, max_iter):
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        max_iter=max_iter,
        random_state=42,
        n_init=3
    )
    model.fit(flat_img)
    labels = model.predict(flat_img)
    return labels, model


def colorize_labels(labels, img_shape):
    unique = np.unique(labels)
    rng = np.random.default_rng(7)
    palette = rng.integers(30, 230, size=(len(unique), 3), dtype=np.uint8)
    color_map = {lbl: palette[i] for i, lbl in enumerate(unique)}
    color_map[-1] = np.array([20, 20, 20], dtype=np.uint8)  # noise = dark

    colored = np.array([color_map[l] for l in labels], dtype=np.uint8)
    return colored.reshape(img_shape)


def compute_metrics(flat_img, labels):
    unique = np.unique(labels[labels != -1])
    if len(unique) < 2:
        return None, None, None

    # Subsample for speed
    mask = labels != -1
    sub = flat_img[mask][::8]
    sub_labels = labels[mask][::8]

    if len(np.unique(sub_labels)) < 2 or len(sub) < 10:
        return None, None, None

    try:
        sil = silhouette_score(sub, sub_labels)
        db = davies_bouldin_score(sub, sub_labels)
        ch = calinski_harabasz_score(sub, sub_labels)
        return round(sil, 4), round(db, 4), round(ch, 2)
    except Exception:
        return None, None, None


def img_to_bytes(img_array):
    pil_img = Image.fromarray(img_array.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def plot_elbow(ks, wcss):
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")
    ax.plot(ks, wcss, marker='o', color='#58a6ff', linewidth=2, markersize=6)
    ax.set_xlabel("Number of Clusters (k)", color="#8b949e", fontsize=9)
    ax.set_ylabel("WCSS", color="#8b949e", fontsize=9)
    ax.set_title("Elbow Curve", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig


def plot_kdistance(kd):
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")
    ax.plot(kd[:500], color='#f78166', linewidth=1.5)
    ax.set_xlabel("Points (sorted)", color="#8b949e", fontsize=9)
    ax.set_ylabel("k-distance", color="#8b949e", fontsize=9)
    ax.set_title("k-Distance Graph (ε guidance)", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig


def plot_cluster_distribution(labels):
    unique, counts = np.unique(labels, return_counts=True)
    labels_str = [f"Noise" if l == -1 else f"C{l}" for l in unique]
    colors = ["#f85149" if l == -1 else plt.cm.tab10(i / max(len(unique), 1)) for i, l in enumerate(unique)]

    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")
    bars = ax.bar(labels_str, counts, color=colors, edgecolor="#30363d", linewidth=0.5)
    ax.set_xlabel("Cluster", color="#8b949e", fontsize=9)
    ax.set_ylabel("Pixel Count", color="#8b949e", fontsize=9)
    ax.set_title("Cluster Size Distribution", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig


def plot_pca_scatter(flat_img, labels):
    mask = labels != -1
    sub = flat_img[mask][::20]
    sub_labels = labels[mask][::20]
    if len(sub) < 10:
        return None

    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(sub)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#0d1117")

    unique_labels = np.unique(sub_labels)
    cmap = plt.cm.tab10
    for i, lbl in enumerate(unique_labels):
        m = sub_labels == lbl
        ax.scatter(proj[m, 0], proj[m, 1], s=4, alpha=0.5,
                   color=cmap(i / max(len(unique_labels), 1)),
                   label=f"C{lbl}")

    ax.set_xlabel("PC1", color="#8b949e", fontsize=9)
    ax.set_ylabel("PC2", color="#8b949e", fontsize=9)
    ax.set_title("PCA Feature Space", color="#c9d1d9", fontsize=10)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.legend(fontsize=7, facecolor="#21262d", labelcolor="#c9d1d9",
              markerscale=3, loc="upper right")
    plt.tight_layout()
    return fig


def plot_color_histogram(img_rgb, segmented_rgb):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    fig.patch.set_facecolor("#161b22")
    ch_colors = ['#f85149', '#3fb950', '#58a6ff']
    ch_names  = ['Red', 'Green', 'Blue']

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
    label_img = labels.reshape(256, 256).astype(np.int32)
    overlay = img_rgb.copy()
    for i in range(1, 255):
        for j in range(1, 255):
            if label_img[i, j] != label_img[i+1, j] or label_img[i, j] != label_img[i, j+1]:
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

    elif algorithm == "DBSCAN":
        eps = st.slider("Epsilon (ε)", 1.0, 50.0, 15.0, step=0.5)
        min_samples = st.slider("Min Samples", 2, 50, 10)
        show_kdist = st.checkbox("Show k-Distance Graph", value=True)

    else:  # GMM
        n_components = st.slider("Number of Components", 2, 15, 5)
        cov_type = st.selectbox("Covariance Type", ["full", "tied", "diag", "spherical"])
        gmm_max_iter = st.slider("Max Iterations", 50, 500, 200)

    st.markdown("---")
    show_boundary = st.checkbox("Show Cluster Boundaries", value=False)
    run_btn = st.button("▶ Run Segmentation")

    st.markdown("---")
    st.markdown('<p style="color:#484f58;font-size:0.75rem;text-align:center;">Unsupervised Image Segmentation<br>IARE — CSE (Data Science) 2025</p>', unsafe_allow_html=True)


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

# ─── Hopkins Statistic (always shown) ───────────────────────────────────────────
with st.spinner("Computing cluster tendency..."):
    H = compute_hopkins_statistic(flat_img / 255.0)

hop_class, hop_title, hop_msg = get_hopkins_label(H)
st.markdown(f"""
<div class="hopkins-card hopkins-{hop_class}">
    <strong style="color:#c9d1d9;">{hop_title}</strong><br>
    <span style="font-size:0.85rem;">{hop_msg}</span>
</div>
""", unsafe_allow_html=True)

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
            sil, db, ch = compute_metrics(flat_img, labels)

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
                "sil": sil, "db": db, "ch": ch,
                "algorithm": algorithm,
                "n_unique": len(np.unique(labels[labels != -1])),
                "noise_pct": round(100 * (labels == -1).sum() / len(labels), 1),
            }
        except Exception as e:
            st.error(f"Segmentation failed: {e}")
            st.stop()

# ─── Results Display ────────────────────────────────────────────────────────────
if st.session_state.results:
    R = st.session_state.results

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
            sil_val = f"{R['sil']:.3f}" if R['sil'] is not None else "N/A"
            st.markdown(f'<div class="metric-card"><div class="label">Silhouette Score</div><div class="value">{sil_val}</div><div class="hint">Higher is better</div></div>', unsafe_allow_html=True)
        with m2:
            db_val = f"{R['db']:.3f}" if R['db'] is not None else "N/A"
            st.markdown(f'<div class="metric-card"><div class="label">Davies-Bouldin Index</div><div class="value">{db_val}</div><div class="hint">Lower is better</div></div>', unsafe_allow_html=True)
        with m3:
            ch_val = f"{R['ch']:,.0f}" if R['ch'] is not None else "N/A"
            st.markdown(f'<div class="metric-card"><div class="label">Calinski-Harabasz</div><div class="value">{ch_val}</div><div class="hint">Higher is better</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="label">Clusters Found</div><div class="value">{R["n_unique"]}</div><div class="hint">Noise: {R["noise_pct"]}%</div></div>', unsafe_allow_html=True)

        st.markdown("&nbsp;")
        ch1, ch2 = st.columns(2, gap="medium")
        with ch1:
            dist_fig = plot_cluster_distribution(R["labels"])
            st.pyplot(dist_fig, use_container_width=True)
            plt.close(dist_fig)

        with ch2:
            if R["algorithm"] == "K-Means" and show_elbow:
                with st.spinner("Computing elbow curve..."):
                    ks, wcss = elbow_curve(R["flat_img"])
                elbow_fig = plot_elbow(ks, wcss)
                st.pyplot(elbow_fig, use_container_width=True)
                plt.close(elbow_fig)
            elif R["algorithm"] == "DBSCAN" and show_kdist:
                with st.spinner("Computing k-distance..."):
                    kd = kdistance_plot(R["flat_img"])
                kd_fig = plot_kdistance(kd)
                st.pyplot(kd_fig, use_container_width=True)
                plt.close(kd_fig)
            else:
                st.markdown("""
                <div class="info-box" style="margin-top:1rem;">
                    <strong style="color:#58a6ff;">GMM — BIC Guidance</strong><br>
                    GMM uses the Expectation-Maximization algorithm. For optimal component count,
                    run with different <em>n_components</em> values and compare Calinski-Harabasz scores.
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
