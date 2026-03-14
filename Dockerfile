# ─────────────────────────────────────────────────────────────────────────────
#  Dockerfile — Currency Forecast Streamlit App
#
#  Project structure expected:
#  CURRENCY-FORCAST/
#  ├── data/
#  │   └── Foreign_Exchange_Rates.xls
#  ├── models/
#  │   ├── AUSTRALIAN_DOLLAR_model.pkl
#  │   ├── BRAZILIAN_REAL_model.pkl
#  │   └── ... (all .pkl files)
#  ├── app.py
#  ├── requirements.txt
#  └── Dockerfile          ← this file
#
#  Build:  docker build -t currency-forcast .
#  Run:    docker run -p 8501:8501 currency-forcast
#  Open:   http://localhost:8501
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# ── System packages needed by some ML libraries ───────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── Set working directory inside the container ───────────────────────────────
WORKDIR /app

# ── Install Python dependencies first (cached layer) ─────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Copy your app code ────────────────────────────────────────────────────────
COPY app.py .

# ── Copy your data folder ────────────────────────────────────────────────────
COPY data/ ./data/

# ── Copy all trained models ───────────────────────────────────────────────────
COPY models/ ./models/

# ── DO NOT copy venv/ — Docker uses its own pip environment ──────────────────

# ── Expose Streamlit default port ─────────────────────────────────────────────
EXPOSE 8501

# ── Health check ──────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# ── Launch the app ────────────────────────────────────────────────────────────
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]