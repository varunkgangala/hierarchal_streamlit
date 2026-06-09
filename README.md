# Hierarchical Clustering Studio 🧬

A modular, professional-grade Streamlit application implementing a complete end-to-end **Agglomerative Hierarchical Clustering** data science workflow.

## Project Structure

This project maintains a clean, production-ready directory structure separating concerns between raw data, serialized models, backend utility functions, and the frontend user interface:

```
hierarchical-clustering-dashboard/
├── data/                       # Contains cached dataset CSV files
│   ├── mall_customers.csv
│   ├── iris.csv
│   └── wine.csv
├── models/                     # Contains serialized trained model binaries (.pkl)
│   └── hierarchical_model.pkl
├── src/                        # Core algorithmic and processing scripts
│   ├── __init__.py             # Src package initializer
│   ├── data_loader.py          # Data ingestion and synthetic dataset generation
│   ├── preprocessing.py        # Feature cleaning, encoding, and scaling
│   └── clustering_utils.py     # Linkage, cophenetic statistics, and dendrogram plotting
├── app.py                      # Streamlit dashboard frontend user interface
├── README.md                   # Documentation and run instructions
└── requirements.txt            # Package dependencies
```

---

## Technical Features

1. **📁 Data Ingestion & Overview**:
   - Upload custom `.csv` or `.xlsx`/`.xls` files or load built-in datasets.
   - Built-in datasets: Mall Customers, Iris Flowers, and Wine Chemical Profiles.
   - Summarizes features, data types, missing records, and unique entries automatically.

2. **📊 Exploratory Data Analysis (EDA)**:
   - Descriptive statistical summaries.
   - Multi-axis scatter plots with optional categorical color-encoding.
   - Interactive Plotly distribution histograms and Pearson correlation heatmaps.

3. **⚙️ Preprocessing & Dendrogram Tree**:
   - Subselect target columns and apply normalizers (`StandardScaler` or `MinMaxScaler`).
   - One-hot encode categorical features.
   - Compute linkages (`ward`, `complete`, `average`, `single`) with metrics (`euclidean`, `cityblock`, `cosine`, `chebyshev`).
   - Computes **Cophenetic Correlation Coefficient** to check dendrogram consistency.
   - Displays a custom Matplotlib Dendrogram with truncation tools and a red cutoff line representing the height cut threshold ($h$).

4. **🎯 Model Fitting & Projections**:
   - Partition cluster membership by a **Fixed Cluster Count ($k$)** or **Height Cutoff Threshold ($h$)**.
   - Performance evaluation metrics: Silhouette Coefficient, Calinski-Harabasz Index, and Davies-Bouldin Index.
   - Project high-dimensional feature spaces onto interactive 2D and 3D PCA scatter plots.

5. **📈 Profile & Model Export**:
   - Map business-oriented names to numeric clusters dynamically.
   - View segment sizes, averages, and a row-normalized relative feature trait density heatmap.
   - Export results: Download augmented dataset CSV files and download the serialized trained model binary (`.pkl`).

---

## Getting Started

### 1. Position Workspace

Ensure you position your current working directory to the project root:
```powershell
cd "C:\Users\charm\.gemini\antigravity\scratch\hierarchical-clustering-dashboard"
```

### 2. Install Packages

Run `pip` to install dependencies listed in `requirements.txt`:
```powershell
pip install -r requirements.txt
```

### 3. Launch App

Execute the Streamlit server locally:
```powershell
streamlit run app.py
```

The application will run on a local port and open a web browser pointing to `http://localhost:8501`.
