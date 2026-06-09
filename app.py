import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as ob
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import os

# Import modular backend files
from src.data_loader import get_mall_customers_dataset, get_iris_dataset, get_wine_dataset
from src.preprocessing import check_missing_values, preprocess_features
from src.clustering_utils import (
    compute_linkage_matrix,
    calculate_cophenetic_correlation,
    create_dendrogram_fig,
    fit_hierarchical_clustering,
    run_pca_projection,
    save_clustering_model
)

# Page Configuration
st.set_page_config(
    page_title="Hierarchical Clustering Studio",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling (compatible with both dark and light modes)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    .app-title {
        background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 50%, #6366f1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem !important;
        margin-bottom: 5px;
    }
    
    .app-subtitle {
        color: #64748b;
        font-size: 1.15rem;
        margin-top: 0px;
        margin-bottom: 25px;
        font-weight: 400;
    }
    
    .dashboard-card {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(100, 116, 139, 0.15);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 15px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .dashboard-card:hover {
        border-color: rgba(6, 182, 212, 0.4);
        box-shadow: 0 10px 15px -3px rgba(6, 182, 212, 0.05);
        transform: translateY(-2px);
    }
    
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .status-ready {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .status-warning {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'raw_data' not in st.session_state:
    st.session_state['raw_data'] = None
if 'df_preprocessed' not in st.session_state:
    st.session_state['df_preprocessed'] = None
if 'selected_features' not in st.session_state:
    st.session_state['selected_features'] = []
if 'linkage_matrix' not in st.session_state:
    st.session_state['linkage_matrix'] = None
if 'cluster_labels' not in st.session_state:
    st.session_state['cluster_labels'] = None
if 'cluster_names' not in st.session_state:
    st.session_state['cluster_names'] = {}
if 'fitted_k' not in st.session_state:
    st.session_state['fitted_k'] = 3
if 'fitted_h' not in st.session_state:
    st.session_state['fitted_h'] = None
if 'model_params' not in st.session_state:
    st.session_state['model_params'] = {}

# Sidebar Configuration
with st.sidebar:
    if os.path.exists("kmeans_header.png"):
        # We use the same beautiful abstract logo as header
        st.image("kmeans_header.png", use_container_width=True)
        
    st.markdown("### 🛠️ Workspace Directories")
    st.info("💡 **Active Project Folder:** `C:\\Users\\charm\\.gemini\\antigravity\\scratch\\hierarchical-clustering-dashboard`\n- Helpers in `src/` \n- Datasets in `data/` \n- Models in `models/` ")
    
    st.markdown("---")
    st.markdown("### 🔌 Data Source")
    data_option = st.selectbox(
        "Choose Data Input Method:",
        ["Select Standard Dataset", "Upload Custom CSV/Excel"]
    )
    
    if data_option == "Select Standard Dataset":
        dataset_name = st.selectbox(
            "Select Dataset:",
            ["Mall Customers (Segmentation)", "Iris Flower Dataset", "Wine Chemical Profiles"]
        )
        if dataset_name == "Mall Customers (Segmentation)":
            st.session_state['raw_data'] = get_mall_customers_dataset()
        elif dataset_name == "Iris Flower Dataset":
            st.session_state['raw_data'] = get_iris_dataset()
        elif dataset_name == "Wine Chemical Profiles":
            st.session_state['raw_data'] = get_wine_dataset()
    else:
        uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    st.session_state['raw_data'] = pd.read_csv(uploaded_file)
                else:
                    st.session_state['raw_data'] = pd.read_excel(uploaded_file)
                st.success("File uploaded successfully!")
            except Exception as e:
                st.error(f"Error parsing file: {e}")

    st.markdown("---")
    st.markdown("### 📊 Pipeline Status")
    if st.session_state['raw_data'] is not None:
        st.markdown('Data Status: <span class="status-badge status-ready">Loaded</span>', unsafe_allow_html=True)
        if len(st.session_state['selected_features']) > 0:
            st.markdown('Features: <span class="status-badge status-ready">Selected</span>', unsafe_allow_html=True)
        else:
            st.markdown('Features: <span class="status-badge status-warning">Not Selected</span>', unsafe_allow_html=True)
            
        if st.session_state['cluster_labels'] is not None:
            st.markdown('Model: <span class="status-badge status-ready">Clustered</span>', unsafe_allow_html=True)
        else:
            st.markdown('Model: <span class="status-badge status-warning">Not Fit</span>', unsafe_allow_html=True)
    else:
        st.markdown('Data Status: <span class="status-badge status-warning">Missing Data</span>', unsafe_allow_html=True)

# Title Header
st.markdown('<div class="app-title">Hierarchical Clustering Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">A modular interactive workbench for Agglomerative Hierarchical Clustering, dendrogram validation, and visual cluster analysis</div>', unsafe_allow_html=True)

if st.session_state['raw_data'] is None:
    st.warning("⚠️ Please select a dataset or upload a file in the sidebar to begin.")
else:
    df = st.session_state['raw_data'].copy()
    
    # Setup Tabs
    tab_data, tab_eda, tab_preprocess, tab_clustering, tab_profiling = st.tabs([
        "📁 Data Loader & Inspection",
        "📊 Exploratory Data Analysis",
        "⚙️ Preprocessing & Dendrogram",
        "🎯 Cluster Fitting & Projections",
        "📈 Profile & Model Export"
    ])
    
    # -------------------------------------------------------------------------
    # TAB 1: DATA LOADER & INSPECTION
    # -------------------------------------------------------------------------
    with tab_data:
        st.markdown("### 📁 Data Summary")
        
        # Display KPI cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="dashboard-card">
                <p style="margin:0; font-size:0.9rem; color:#64748b;">SAMPLES (ROWS)</p>
                <h2 style="margin:0; font-size:2rem; font-weight:700; color:#06b6d4;">{df.shape[0]}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="dashboard-card">
                <p style="margin:0; font-size:0.9rem; color:#64748b;">VARIABLES (COLUMNS)</p>
                <h2 style="margin:0; font-size:2rem; font-weight:700; color:#3b82f6;">{df.shape[1]}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            num_cols = df.select_dtypes(include=[np.number]).shape[1]
            st.markdown(f"""
            <div class="dashboard-card">
                <p style="margin:0; font-size:0.9rem; color:#64748b;">NUMERICAL COLUMNS</p>
                <h2 style="margin:0; font-size:2rem; font-weight:700; color:#6366f1;">{num_cols}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            missing_val = check_missing_values(df)
            status_color = "#10b981" if missing_val == 0 else "#ef4444"
            st.markdown(f"""
            <div class="dashboard-card">
                <p style="margin:0; font-size:0.9rem; color:#64748b;">MISSING ENTRIES</p>
                <h2 style="margin:0; font-size:2rem; font-weight:700; color:{status_color};">{missing_val}</h2>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("#### Raw Data Preview")
        st.dataframe(df, use_container_width=True)
        
        st.markdown("#### Feature Explanatory Table")
        feature_info = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            missing = df[col].isnull().sum()
            unique = df[col].nunique()
            sample_val = str(df[col].dropna().iloc[0]) if len(df[col].dropna()) > 0 else "N/A"
            feature_info.append({
                "Feature": col,
                "Type": dtype,
                "Missing": missing,
                "Unique Values": unique,
                "Sample Entry": sample_val
            })
        st.table(pd.DataFrame(feature_info))

    # -------------------------------------------------------------------------
    # TAB 2: EXPLORATORY DATA ANALYSIS
    # -------------------------------------------------------------------------
    with tab_eda:
        st.markdown("### 📊 Descriptive Exploratory Analysis")
        st.dataframe(df.describe().T, use_container_width=True)
        
        col_eda_1, col_eda_2 = st.columns([1, 1])
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cleaned_num_cols = [c for c in numerical_cols if 'id' not in c.lower()]
        
        with col_eda_1:
            st.markdown("#### 📈 Numerical Distributions")
            if cleaned_num_cols:
                dist_col = st.selectbox("Choose feature to view distribution:", cleaned_num_cols, key="dist_sel")
                fig_hist = px.histogram(
                    df, x=dist_col, marginal="box", 
                    color_discrete_sequence=['#06b6d4'],
                    title=f"Distribution of {dist_col}",
                    template="plotly_dark"
                )
                fig_hist.update_layout(
                    font_family="Outfit",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            else:
                st.info("No numerical features available.")
                
        with col_eda_2:
            st.markdown("#### 🔗 Variable Correlation Matrix")
            if len(cleaned_num_cols) > 1:
                corr_matrix = df[cleaned_num_cols].corr()
                fig_corr = px.imshow(
                    corr_matrix, 
                    labels=dict(color="Correlation"),
                    x=cleaned_num_cols,
                    y=cleaned_num_cols,
                    color_continuous_scale="Mrybm",
                    title="Pearson Correlation Heatmap",
                    template="plotly_dark",
                    aspect="auto"
                )
                fig_corr.update_layout(
                    font_family="Outfit",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_corr, use_container_width=True)
            else:
                st.info("At least 2 numerical features are required for a correlation heatmap.")
                
        st.markdown("#### 🔀 Pairwise Interactive Scatter Plot")
        if len(cleaned_num_cols) >= 2:
            col_sc1, col_sc2, col_sc3 = st.columns(3)
            with col_sc1:
                sc_x = st.selectbox("X-Axis Field:", cleaned_num_cols, index=0)
            with col_sc2:
                idx_y = 1 if len(cleaned_num_cols) > 1 else 0
                sc_y = st.selectbox("Y-Axis Field:", cleaned_num_cols, index=idx_y)
            with col_sc3:
                categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
                sc_color = st.selectbox("Color mapping variable (Optional):", ["None"] + categorical_cols)
                
            fig_scatter = px.scatter(
                df, x=sc_x, y=sc_y, 
                color=None if sc_color == "None" else sc_color,
                color_discrete_sequence=px.colors.qualitative.Plotly,
                title=f"{sc_x} vs {sc_y}",
                template="plotly_dark"
            )
            fig_scatter.update_layout(
                font_family="Outfit",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 3: PREPROCESSING & DENDROGRAM
    # -------------------------------------------------------------------------
    with tab_preprocess:
        st.markdown("### ⚙️ Preprocessing & Hierarchical Linkage Structure")
        
        col_p1, col_p2 = st.columns([1, 1])
        with col_p1:
            st.markdown("#### Preprocessing Settings")
            all_cols = df.columns.tolist()
            default_selected = [c for c in cleaned_num_cols if 'id' not in c.lower()]
            
            selected_features = st.multiselect(
                "Select features to include in clustering:",
                all_cols,
                default=default_selected,
                key="feats_multiselect"
            )
            st.session_state['selected_features'] = selected_features
            
            scaling_method = st.radio(
                "Select feature scaling method:",
                ["StandardScaler (Mean=0, Std=1)", "MinMaxScaler (Range 0 to 1)", "No Scaling"],
                key="scaling_radio"
            )
            
        with col_p2:
            st.markdown("#### Linkage Matrix Settings")
            linkage_method = st.selectbox(
                "Linkage Algorithm:",
                ["ward", "complete", "average", "single"],
                help="Ward minimizes variance, Complete limits max distance, Average averages distance, Single finds minimum link."
            )
            
            # Constraint: Ward only works with Euclidean distance
            if linkage_method == "ward":
                metric_options = ["euclidean"]
                st.info("💡 Ward linkage automatically uses **euclidean** distance metrics.")
            else:
                metric_options = ["euclidean", "cityblock", "cosine", "chebyshev"]
                
            metric_method = st.selectbox(
                "Distance Metric:",
                metric_options,
                help="Mathematical distance formula between points in n-dimensional space."
            )
            
        st.markdown("---")
        st.markdown("#### 🧬 Hierarchical Linkage Optimization & Dendrogram Validation")
        
        if len(selected_features) > 0:
            # Run Preprocessing
            df_scaled, cat_encoded = preprocess_features(df, selected_features, scaling_method)
            st.session_state['df_preprocessed'] = df_scaled
            
            if df_scaled is not None and df_scaled.shape[0] > 5:
                # Compute linkage
                with st.spinner("Computing linkage matrix..."):
                    try:
                        Z = compute_linkage_matrix(df_scaled, method=linkage_method, metric=metric_method)
                        st.session_state['linkage_matrix'] = Z
                        
                        # Calculate Cophenetic Correlation
                        coph_coef = calculate_cophenetic_correlation(Z, df_scaled)
                        
                        # Display cophenetic correlation score
                        col_c1, col_c2 = st.columns([1, 2])
                        with col_c1:
                            st.markdown(f"""
                            <div class="dashboard-card" style="margin-top:15px;">
                                <p style="margin:0; font-size:0.85rem; color:#64748b;">COPHENETIC CORRELATION</p>
                                <h2 style="margin:0; font-size:2rem; font-weight:700; color:#06b6d4;">{coph_coef:.4f}</h2>
                                <p style="margin:5px 0 0 0; font-size:0.75rem; color:#64748b;">A value close to 1 indicates the dendrogram preserves pairwise distances beautifully.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        with col_c2:
                            st.write("")
                            st.write("")
                            st.markdown("##### Linkage Matrix Parameters")
                            st.write(f"- Selected features size: `{df_scaled.shape[1]}` columns (after processing)")
                            st.write(f"- Dataset size: `{df_scaled.shape[0]}` samples")
                            
                    except Exception as e:
                        st.error(f"Error computing linkage matrix: {e}")
                        Z = None
                
                if st.session_state['linkage_matrix'] is not None:
                    # Dendrogram control parameters
                    st.markdown("##### Plotting Dendrogram Tree")
                    col_d1, col_d2, col_d3 = st.columns(3)
                    with col_d1:
                        trunc_option = st.selectbox("Truncation Mode:", ["None", "lastp (Combine Leaves)"])
                        trunc_mode = "lastp" if "lastp" in trunc_option else None
                    with col_d2:
                        p_val = st.slider("Truncation Limit (p):", min_value=5, max_value=100, value=30, disabled=(trunc_mode is None))
                    with col_d3:
                        # Add a visual cutoff line
                        max_dist = float(Z[:, 2].max())
                        h_threshold = st.number_input("Draw Cutoff Height (Threshold Line):", min_value=0.0, max_value=max_dist*1.1, value=max_dist*0.6, step=0.1)
                        st.session_state['fitted_h'] = h_threshold
                        
                    # Plot the figure
                    fig_dendro = create_dendrogram_fig(
                        Z, 
                        labels=None, 
                        truncate_mode=trunc_mode, 
                        p=p_val, 
                        threshold=h_threshold
                    )
                    st.pyplot(fig_dendro)
            else:
                st.warning("Insufficient samples or features. Add features to enable calculations.")
        else:
            st.error("Please select features from the selection box above.")

    # -------------------------------------------------------------------------
    # TAB 4: CLUSTER FITTING & PROJECTIONS
    # -------------------------------------------------------------------------
    with tab_clustering:
        st.markdown("### 🎯 Hierarchical Cluster Partitioning")
        
        df_scaled = st.session_state['df_preprocessed']
        Z = st.session_state['linkage_matrix']
        
        if df_scaled is None or Z is None:
            st.error("Please compute the Linkage Matrix and select features on the Preprocessing tab.")
        else:
            col_m1, col_m2 = st.columns([1, 3])
            
            with col_m1:
                st.markdown("#### Partition Criteria")
                partition_by = st.radio(
                    "Define Cluster Threshold By:",
                    ["Number of Clusters (k)", "Distance Cutoff Height (h)"]
                )
                
                if partition_by.startswith("Number"):
                    k_clusters = st.slider("Target Number of Clusters (k):", min_value=2, max_value=min(12, df_scaled.shape[0]-1), value=st.session_state['fitted_k'])
                    dist_threshold = None
                    st.session_state['fitted_k'] = k_clusters
                else:
                    max_height = float(Z[:, 2].max())
                    default_h = st.session_state['fitted_h'] if st.session_state['fitted_h'] is not None else max_height*0.5
                    h_val = st.slider("Cutoff Height Distance (h):", min_value=0.01, max_value=max_height*1.1, value=float(default_h), step=0.05)
                    k_clusters = None
                    dist_threshold = h_val
                    st.session_state['fitted_h'] = h_val
                    
                fit_clustering = st.button("🚀 Partition Data", type="primary", use_container_width=True)
                
                # Auto-run partition
                run_fitting = fit_clustering or 'cluster_labels' not in st.session_state or st.session_state.get('last_partition_by') != partition_by
                if run_fitting:
                    st.session_state['last_partition_by'] = partition_by
                    try:
                        with st.spinner("Fitting Agglomerative Clustering..."):
                            model, labels = fit_hierarchical_clustering(
                                df_scaled,
                                n_clusters=k_clusters,
                                distance_threshold=dist_threshold,
                                linkage_type=linkage_method,
                                metric_type=metric_method
                            )
                            st.session_state['cluster_labels'] = labels
                            st.session_state['kmeans_model'] = model  # Store fitted model
                            
                            unique_labels = len(np.unique(labels))
                            st.session_state['fitted_k'] = unique_labels
                            st.session_state['cluster_names'] = {i: f"Cluster {i}" for i in range(unique_labels)}
                            st.session_state['model_params'] = {
                                'linkage': linkage_method,
                                'metric': metric_method,
                                'partition_mode': partition_by,
                                'k': unique_labels,
                                'h': dist_threshold
                            }
                    except Exception as e:
                        st.error(f"Error during fitting: {e}")
                        
            with col_m2:
                if st.session_state['cluster_labels'] is not None:
                    labels = st.session_state['cluster_labels']
                    num_clusters = len(np.unique(labels))
                    
                    # Calculate Validation Scores
                    if num_clusters > 1:
                        sil = silhouette_score(df_scaled, labels)
                        ch = calinski_harabasz_score(df_scaled, labels)
                        db = davies_bouldin_score(df_scaled, labels)
                    else:
                        sil, ch, db = 0, 0, 0
                        
                    st.markdown("#### Performance Metrics")
                    cm1, cm2, cm3, cm4 = st.columns(4)
                    with cm1:
                        st.markdown(f"""
                        <div class="dashboard-card">
                            <p style="margin:0; font-size:0.85rem; color:#64748b;">PARTITIONED CLUSTERS</p>
                            <h2 style="margin:0; font-size:1.8rem; font-weight:700; color:#06b6d4;">{num_clusters}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    with cm2:
                        st.markdown(f"""
                        <div class="dashboard-card">
                            <p style="margin:0; font-size:0.85rem; color:#64748b;">SILHOUETTE SCORE</p>
                            <h2 style="margin:0; font-size:1.8rem; font-weight:700; color:#10b981;">{sil:.4f}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    with cm3:
                        st.markdown(f"""
                        <div class="dashboard-card">
                            <p style="margin:0; font-size:0.85rem; color:#64748b;">CALINSKI-HARABASZ INDEX</p>
                            <h2 style="margin:0; font-size:1.8rem; font-weight:700; color:#3b82f6;">{ch:.2f}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    with cm4:
                        st.markdown(f"""
                        <div class="dashboard-card">
                            <p style="margin:0; font-size:0.85rem; color:#64748b;">DAVIES-BOULDIN INDEX</p>
                            <h2 style="margin:0; font-size:1.8rem; font-weight:700; color:#6366f1;">{db:.4f}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    # PCA Projections
                    st.markdown("#### 🌌 Dimensionality Projections (PCA)")
                    num_features = df_scaled.shape[1]
                    
                    if num_features >= 2:
                        pca_res, variance_ratio = run_pca_projection(df_scaled, n_components=3)
                        
                        df_viz = df.copy()
                        df_viz['ClusterID'] = [f"Cluster {l}" for l in labels]
                        df_viz['ClusterLabel'] = labels
                        
                        df_viz['PCA1'] = pca_res[:, 0]
                        df_viz['PCA2'] = pca_res[:, 1]
                        if pca_res.shape[1] == 3:
                            df_viz['PCA3'] = pca_res[:, 2]
                            
                        viz_tab2d, viz_tab3d = st.tabs(["2D PCA Projection", "3D PCA Projection"])
                        
                        with viz_tab2d:
                            if num_features == 2:
                                x_col, y_col = df_scaled.columns[0], df_scaled.columns[1]
                                fig_2d = px.scatter(
                                    df_viz, x=x_col, y=y_col,
                                    color='ClusterID',
                                    hover_data=df_viz.columns.tolist(),
                                    title=f"2D Representation: {x_col} vs {y_col}",
                                    template="plotly_dark",
                                    color_discrete_sequence=px.colors.qualitative.Prism
                                )
                            else:
                                fig_2d = px.scatter(
                                    df_viz, x='PCA1', y='PCA2',
                                    color='ClusterID',
                                    hover_data=df_viz.columns.tolist(),
                                    title=f"PCA 2D Cluster Space (Explained Variance: {variance_ratio[0]*100:.1f}% + {variance_ratio[1]*100:.1f}%)",
                                    template="plotly_dark",
                                    color_discrete_sequence=px.colors.qualitative.Prism
                                )
                            fig_2d.update_layout(
                                font_family="Outfit",
                                plot_bgcolor='rgba(0,0,0,0)',
                                paper_bgcolor='rgba(0,0,0,0)'
                            )
                            st.plotly_chart(fig_2d, use_container_width=True)
                            
                        with viz_tab3d:
                            if pca_res.shape[1] == 3:
                                fig_3d = px.scatter_3d(
                                    df_viz, x='PCA1', y='PCA2', z='PCA3',
                                    color='ClusterID',
                                    hover_data=df_viz.columns.tolist(),
                                    title=f"PCA 3D Space (Explained Variance: {variance_ratio[0]*100:.1f}% + {variance_ratio[1]*100:.1f}% + {variance_ratio[2]*100:.1f}%)",
                                    template="plotly_dark",
                                    color_discrete_sequence=px.colors.qualitative.Prism,
                                    height=600
                                )
                                fig_3d.update_layout(
                                    font_family="Outfit",
                                    paper_bgcolor='rgba(0,0,0,0)'
                                )
                                st.plotly_chart(fig_3d, use_container_width=True)
                            else:
                                st.info("Requires at least 3 features in scaled space to construct a 3D PCA plot.")
                    else:
                        st.info("Dimensionality projections require at least 2 select features.")

    # -------------------------------------------------------------------------
    # TAB 5: PROFILE & MODEL EXPORT
    # -------------------------------------------------------------------------
    with tab_profiling:
        st.markdown("### 📈 Cluster Interpretation & Serialization")
        
        if st.session_state['cluster_labels'] is None:
            st.error("Please run and fit your model on the Fitting tab first.")
        else:
            labels = st.session_state['cluster_labels']
            k_num = st.session_state['fitted_k']
            Z = st.session_state['linkage_matrix']
            
            df_profile = df.copy()
            df_profile['ClusterID'] = labels
            
            st.markdown("#### 🏷️ Name and Define Your Clusters")
            st.write("Inspect feature profiles below and add business-oriented names to describe each partition:")
            
            # Interactive text inputs to rename clusters
            col_names = st.columns(min(5, k_num))
            for i in range(k_num):
                col_idx = i % 5
                with col_names[col_idx]:
                    current_name = st.session_state['cluster_names'].get(i, f"Cluster {i}")
                    new_name = st.text_input(f"Name for Cluster {i}:", value=current_name, key=f"rename_{i}")
                    st.session_state['cluster_names'][i] = new_name
            
            # Map names
            df_profile['ClusterName'] = df_profile['ClusterID'].map(st.session_state['cluster_names'])
            
            st.markdown("---")
            col_prof_1, col_prof_2 = st.columns([1, 1])
            
            with col_prof_1:
                st.markdown("#### 📊 Cluster Ratios")
                sizes_df = df_profile['ClusterName'].value_counts().reset_index()
                sizes_df.columns = ['Cluster Name', 'Records']
                
                fig_pie = px.pie(
                    sizes_df, values='Records', names='Cluster Name',
                    title="Cluster Size Ratios",
                    color_discrete_sequence=px.colors.qualitative.Pastel,
                    hole=0.4,
                    template="plotly_dark"
                )
                fig_pie.update_layout(
                    font_family="Outfit",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_pie, use_container_width=True)
                
            with col_prof_2:
                st.markdown("#### 🔬 Segment Center Averages")
                numeric_cols_profile = df_profile.select_dtypes(include=[np.number]).columns.tolist()
                numeric_cols_profile = [c for c in numeric_cols_profile if 'id' not in c.lower() and c != 'ClusterID']
                
                cluster_averages = df_profile.groupby('ClusterName')[numeric_cols_profile].mean().reset_index()
                st.dataframe(cluster_averages, use_container_width=True)
                
            st.markdown("#### 🌡️ Normalized Trait Matrix")
            from sklearn.preprocessing import MinMaxScaler
            scaler_norm = MinMaxScaler()
            
            # Row normalized heatmap
            if len(numeric_cols_profile) > 0:
                scaled_avg = scaler_norm.fit_transform(cluster_averages[numeric_cols_profile])
                df_scaled_avg = pd.DataFrame(scaled_avg, columns=numeric_cols_profile, index=cluster_averages['ClusterName'])
                
                fig_heatmap = px.imshow(
                    df_scaled_avg,
                    labels=dict(color="Density Range"),
                    x=numeric_cols_profile,
                    y=cluster_averages['ClusterName'].tolist(),
                    color_continuous_scale="Viridis",
                    title="Relative Feature Densities per Cluster (Normalized for Comparison)",
                    template="plotly_dark",
                    aspect="auto"
                )
                fig_heatmap.update_layout(
                    font_family="Outfit",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_heatmap, use_container_width=True)
                
            st.markdown("---")
            st.markdown("#### 💾 Export Data & Trained Model State")
            st.dataframe(df_profile.head(10), use_container_width=True)
            
            col_exp_1, col_exp_2 = st.columns(2)
            
            with col_exp_1:
                st.markdown("##### 1. Export Clustered Dataset")
                csv_data = df_profile.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Clustered Data as CSV",
                    data=csv_data,
                    file_name="hierarchical_clustered_data.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True
                )
                
            with col_exp_2:
                st.markdown("##### 2. Export Model Binary")
                # Prepare pickle binary
                model_obj = st.session_state.get('kmeans_model')
                if model_obj is not None:
                    # Save to models/ directory
                    filename = "hierarchical_model.pkl"
                    features_list = st.session_state['selected_features']
                    scale_opt = scaling_method
                    names_dict = st.session_state['cluster_names']
                    
                    try:
                        filepath = save_clustering_model(model_obj, Z, features_list, scale_opt, names_dict, filename)
                        
                        # Read binary for download button
                        with open(filepath, 'rb') as f:
                            model_bytes = f.read()
                            
                        st.download_button(
                            label="📥 Save and Download Model Binary (.pkl)",
                            data=model_bytes,
                            file_name=filename,
                            mime="application/octet-stream",
                            type="secondary",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Error compiling model pickle: {e}")
                else:
                    st.info("No model object found to serialize.")
