# Insight360 – Universal Customer Analytics & Retention Intelligence Platform

**Live Public Demo:** `[Deploy & paste your live Streamlit Cloud / Render URL here](https://insight360-analytics.streamlit.app)`

Insight360 is a production-ready, domain-adaptive SaaS analytics and machine learning web application built with Python and Streamlit. Upload **any** structured CSV or Excel (`.xls`, `.xlsx`) dataset—or explore 4 built-in domain datasets in one click—to automatically profile schema quality, generate interactive dashboards, perform Automated EDA, train imbalance-aware churn prediction models, score individual customer risk, and export executive PDF & Excel reports.

---

## Key Features

- **Recruiter-Friendly Public Demo Hub**: One-click *Launch Live Demo* across 4 business domains (*Telco/SaaS Customer Churn*, *Global Retail Sales*, *HR Employee Attrition*, *Omnichannel Marketing*), sample CSV downloads, live KPI/chart preview, and clear upload instructions.
- **Universal Dataset Ingestion & Quality Audit**: Drag-and-drop CSV (auto encoding/delimiter detection) and multi-sheet `.xls`/`.xlsx` files up to `50 MB` (configurable via `MAX_UPLOAD_MB`). Automatically classifies column roles (`id`, `date`, `numerical`, `categorical`, `boolean`, `text`), detects missing values, duplicates, IQR outliers, potential target variables, and data leakage columns.
- **Adaptive Universal Dashboard**: Dynamically builds domain-appropriate KPI cards, time-series trends, category comparisons, donut distributions, histograms, scatter plots, correlation heatmaps, and an interactive Custom Chart Builder.
- **Automated EDA**: Summary statistics, univariate/bivariate Plotly explorers, Pearson/Spearman correlation matrices, and Seaborn/Matplotlib statistical density grids.
- **Customer Retention & Configurable Segmentation**: Retention/churn KPIs, conditional Customer Lifetime Value (CLV) computed only when sufficient revenue + tenure/churn inputs exist, and configurable segmentation (*Loyal*, *High-Value*, *At-Risk*, *New*, *Lost*).
- **Imbalance-Aware Churn ML Pipeline**: Trains and compares **Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosting** with stratified splitting, imputation, encoding, scaling, class-imbalance weighting, Stratified K-Fold CV, ROC-AUC curves, confusion matrices, feature importances, and automatic ID/leakage exclusion. Never forces churn prediction onto unrelated datasets.
- **Individual Churn Risk Scoring**: Searchable, filterable customer risk table (*Low*, *Medium*, *High Risk*) with configurable probability thresholds, key risk drivers, and suggested retention actions.
- **Grounded AI Data Assistant & Executive Exports**: Deterministic natural-language Q&A backed strictly by actual dataset calculations, plus one-click exports for Cleaned/Filtered CSV, Risk Report CSV, multi-sheet `.xlsx`, styled `.pdf`, interactive `.html` charts, and `.joblib` ML pipelines.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Web Frontend & Server** | Streamlit (`>=1.50.0`), Custom SaaS CSS |
| **Data Processing** | Pandas, NumPy, OpenPyXL, xlrd |
| **Visualization** | Plotly, Seaborn, Matplotlib |
| **Machine Learning** | Scikit-learn, Joblib |
| **Reporting & Export** | fpdf2 (PDF), OpenPyXL (Excel), Interactive Plotly HTML |

---

## Application Screenshots

> *Add screenshots after your first deployment in `assets/screenshots/` and link them below:*
- **Welcome & Live Demo Hub**: `![Welcome Hub](assets/screenshots/welcome_demo.png)`
- **Universal Overview Dashboard**: `![Overview Dashboard](assets/screenshots/overview_dashboard.png)`
- **Churn Prediction & Risk Scoring**: `![Churn Prediction](assets/screenshots/churn_prediction.png)`

---

## Project Structure

```text
Insight360/
├── app.py                     # Main Streamlit application & 9-page SaaS navigation
├── requirements.txt           # Production Python dependencies
├── render.yaml                # Render Blueprint (build, start, health check, env vars)
├── Dockerfile                 # Portable container definition
├── .env.example               # Documented non-secret environment variables
├── .gitignore                 # Excludes secrets, caches, runtime .joblib & uploads
├── .streamlit/
│   └── config.toml            # Production Streamlit server, CORS/XSRF, upload & theme config
├── index.html                 # Netlify static SPA entry point (zero-build client-side app)
├── netlify.toml               # Netlify publish & security header configuration
├── web/
│   ├── app.js                 # Browser SPA controller (9 pages, filters, upload, UI)
│   ├── dataEngine.js          # CSV/Excel parser, auto-detection, cleaning & filters
│   ├── mlEngine.js            # In-browser ML (Logistic Regression, DT, RF, GB, CV, ROC)
│   ├── analyticsEngine.js     # Dynamic KPIs, Plotly charts, EDA, retention & AI assistant
│   ├── exportEngine.js        # CSV, multi-sheet Excel, PDF & HTML chart exports
│   └── styles.css             # Responsive navy/white/blue SaaS theme
├── modules/
│   ├── data_loader.py         # CSV/XLS/XLSX loader, upload validation, 4 domain samples
│   ├── data_detection.py      # Type inference, quality scoring, churn & leakage detection
│   ├── data_cleaning.py       # Column selection, renaming, cleaning, global filters
│   ├── dashboard.py           # Dynamic KPIs, auto-dashboard & custom chart builder
│   ├── eda.py                 # Summary stats, Plotly & Seaborn/Matplotlib EDA plots
│   ├── churn_model.py         # 4-model ML training, CV, evaluation & risk scoring
│   ├── retention.py           # Retention KPIs, conditional CLV & customer segmentation
│   ├── insights.py            # Data-backed insights engine & grounded AI assistant
│   └── reporting.py           # CSV, multi-sheet Excel, PDF & interactive HTML exports
├── assets/
│   └── style.css              # Navy/White/Blue responsive SaaS styling for Streamlit
├── sample_data/               # Pre-generated public sample CSVs (no private data)
└── models/                    # Directory for optional local model persistence
```

---

## Architecture & Hosting Selection

Insight360 ships with **two synchronized runtimes** in the same repository so you can deploy anywhere:

1. **Netlify (Zero-Build Browser SPA — `index.html` + `web/` + `netlify.toml`)**: Runs 100% client-side in JavaScript (PapaParse, SheetJS, Plotly.js, jsPDF, and custom in-browser ML models). Deploys directly on Netlify in seconds with zero build dependencies and complete data privacy.
2. **Streamlit Community Cloud / Render (`app.py` + `modules/` + `render.yaml`)**: Python server runtime using Scikit-learn, Pandas, Seaborn, and Streamlit WebSockets.

---

## Deployment Guide

### Option 1: Deploy to Netlify (Fastest Static / Client-Side Deploy)

1. Push the `Insight360` contents (or parent folder containing `netlify.toml`) to your GitHub repo (`surbhi-bit10/CCP` or similar).
2. In **Netlify → Site configuration → Build & deploy**:
   - **Build command**: *(leave blank)*
   - **Publish directory**: `.` *(if `index.html` is at repo root)* or `Insight360` *(if `Insight360/` is a subfolder — already preconfigured in root `netlify.toml`)*
3. Click **Trigger deploy → Deploy site**. Your site will go live immediately with no "Page not found" error.

### Option 2: Deploy to Streamlit Community Cloud

1. Push the `Insight360` folder contents to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** and select:
   - **Repository**: `<your-username>/Insight360`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. *(Optional)* In **Advanced settings → Secrets / Environment**, set:
   ```toml
   MAX_UPLOAD_MB = "50"
   INSIGHT360_PERSIST_MODELS = "false"
   INSIGHT360_DEFAULT_SAMPLE = "customer_churn"
   ```
5. Click **Deploy!** Your public HTTPS demo URL will be live in ~2 minutes.

### Option 2: Deploy to Render (`render.yaml`)

1. Push the repository to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com), click **New + → Blueprint** (or **Web Service**) and connect your GitHub repo.
3. If configuring manually as a **Web Service**:
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - **Health Check Path**: `/_stcore/health`
4. Configure Environment Variables:
   - `PYTHON_VERSION=3.12.8`
   - `MAX_UPLOAD_MB=50`
   - `INSIGHT360_PERSIST_MODELS=false`
   - `INSIGHT360_DEFAULT_SAMPLE=customer_churn`

---

## Local Development

```bash
git clone https://github.com/<your-username>/Insight360.git
cd Insight360
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Privacy & Security

- Uploaded datasets are processed **strictly in-memory within isolated user sessions** and are never persisted to GitHub or shared across public users (`INSIGHT360_PERSIST_MODELS=false` by default).
- File extensions (`.csv`, `.xls`, `.xlsx`) and maximum upload size (`MAX_UPLOAD_MB`, default `50 MB`) are validated before parsing.
- No hardcoded API keys, tokens, or credentials exist anywhere in the codebase.
