# 🛰 ShadowMap AI

**National Illegal Sand Mining Intelligence Platform**

> AI-powered satellite detection · Real-time enforcement intelligence · Physics-based river modelling  
> *Ministry of Mines, Government of India — Prototype v5.0*

---

## 📋 Table of Contents

- [Overview](#overview)
- [Live Demo](#live-demo)
- [Features](#features)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Environment Variables](#environment-variables)
- [Running the Backend](#running-the-backend)
- [Running the Frontend](#running-the-frontend)
- [API Reference](#api-reference)
- [ML Models](#ml-models)
- [River Systems Monitored](#river-systems-monitored)
- [Deployment](#deployment)
- [Contributing](#contributing)

---

## Overview

ShadowMap AI is an end-to-end intelligence platform that **detects, tracks, and enables enforcement action** against illegal sand mining across India's major river systems. It combines satellite imagery analysis, machine learning risk prediction, Grok AI tactical briefings, and real-time OSM-based raid planning into a single government-ready dashboard.

| Metric | Value |
|--------|-------|
| Hotspots Monitored | 20 (NGT/HC/SPCB verified) |
| River Systems | 4 (Krishna · Godavari · Cauvery · Mahanadi) |
| ML Model AUC | 0.91 |
| Estimated Annual Loss | ₹3,850 Crore |
| AI Modules | 6 |
| Backend Endpoints | 18 REST APIs |

---

## Live Demo

```
# Single-file dashboard — no build step needed
open index.html   # or serve locally:
python -m http.server 8080
# → http://localhost:8080
```

The frontend is a **single self-contained HTML file** with React, TF.js, Leaflet, and Recharts loaded from CDN. No `npm install` required to view the dashboard.

---

## Features

### 🗺 Satellite Intelligence Map
- ESRI World Imagery basemap via Leaflet
- 20 GPS-precise hotspots with severity color coding (CRITICAL · HIGH · MODERATE · LOW)
- Click any coordinate → live AI analysis triggered
- River path overlays (Survey of India / WRIS coordinates)
- Filter by river system

### 🧠 ML Risk Prediction Engine
- **TF.js Neural Network** — in-browser inference, BatchNorm + Dropout, 100 epochs
- **GBM Risk Predictor** — GradientBoostingClassifier, 200 SPCB samples, CV AUC 0.91
- **DBSCAN Hotspot Clustering** — Haversine metric, spatial grouping
- **SHAP XAI** — per-hotspot feature attribution (top driver: NDWI anomaly at 34%)

### 🛰 Satellite Time-Lapse Replay
- Sentinel-2 cloudless imagery, 2020–2025
- Auto-play year narratives with NDWI river width degradation metrics
- EOX tile mosaic integration
- Economic loss timeline per river system

### ⚡ Grok AI Tactical Briefs
- `grok-beta` / `llama-3.3-70b-versatile` via xAI / Groq API
- 6-section structured output: THREAT · ACTION · LEGAL · WINDOW · INTEL · EVIDENCE
- Per-site enforcement brief generated on click
- Fallback to mock briefings when API key is absent

### 🚗 OSM Raid Route Planner
- Dijkstra routing via `osmnx` + pre-computed NH/SH fallback
- All 20 hotspot access routes pre-computed
- Optimal raid window: **03:00–05:00 IST**
- Output: checkpoint list, ETA, team count, legal authority

### 🌊 River Collapse Predictor
- Lane-Schumm differential equation physics model
- 12-month river width + sediment + vegetation projection
- Bridge structural risk index (0–100)
- Infrastructure alert generation

---

## Project Structure

```
SHADOWMAP-AI/
│
├── index.html                    # 🖥  Full dashboard (single-file React app)
├── ShadowMapDashboard.jsx        # React source (for reference / extension)
│
├── shadowmap_backend_main.py     # 🚀  FastAPI backend — 18 REST endpoints
├── shadowmap_ml_models.py        # ML data layer — hotspots, river metadata
├── shadowmap_ml_risk_predictor.py# GBM + XGBoost + TF.js risk model
├── grok_intelligence.py          # Grok/Groq AI enforcement briefing engine
├── raid_planner.py               # OSM Dijkstra raid route planner
├── river_simulator.py            # Lane-Schumm physics river collapse model
├── satellite_pipeline.py         # Sentinel-2 STAC satellite ingestion
│
├── .env                          # 🔑  API keys (DO NOT COMMIT — see .gitignore)
├── _env                          # .env template (safe to commit)
├── requirements.txt              # Python dependencies
├── package.json                  # Node deps (leaflet.heat)
│
├── ShadowMap_AI_Presentation_v7.pptx  # 📊 12-slide ministry presentation
├── ShadowMap_AI_Thesis_v6.docx        # 📄 15-chapter technical thesis
│
├── .venv/                        # Python virtual environment (gitignored)
├── node_modules/                 # Node modules (gitignored)
├── cache/                        # Satellite tile cache (gitignored)
├── data/                         # Local data exports (gitignored)
├── models/                       # Serialised ML models (gitignored)
└── js/                           # Additional JS bundles
```

---

## Tech Stack

### Frontend
| Technology | Role |
|-----------|------|
| React 18 (CDN, Babel) | UI framework — no build step |
| Leaflet 1.9 | Interactive satellite map |
| TensorFlow.js 4.17 | In-browser neural network inference |
| Recharts 2.12 | Analytics charts |
| ESRI World Imagery | Satellite basemap tiles |

### Backend
| Technology | Role |
|-----------|------|
| FastAPI 0.110 | Async REST API framework |
| Uvicorn | ASGI server |
| scikit-learn | DBSCAN · GBM risk predictor |
| XGBoost | Gradient boosted risk classifier |
| SHAP | Feature attribution / XAI |
| osmnx + NetworkX | OSM road network + Dijkstra routing |
| pystac-client | Sentinel-2 STAC data ingestion |
| planetary-computer | Planetary Computer token signing |
| rasterio | GeoTIFF band processing |
| scipy | ODE solver for river physics model |
| httpx | Async HTTP client for Grok API |

### AI / Intelligence
| Service | Role |
|---------|------|
| xAI Grok (`grok-beta`) | Tactical enforcement briefings |
| Groq (`llama-3.3-70b-versatile`) | Alternative LLM backend |
| Sentinel-2 (ESA) | Satellite imagery source |
| Microsoft Planetary Computer | STAC API + cloud-free scenes |

---

## Quick Start

### Prerequisites
- Python 3.10+
- Node.js 18+ (optional — only for `leaflet.heat`)
- A Grok or Groq API key ([console.x.ai](https://console.x.ai) or [console.groq.com](https://console.groq.com))

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/shadowmap-ai.git
cd shadowmap-ai
```

### 2. Create virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment
```bash
# Copy the template and add your keys
cp _env .env
```
Edit `.env` and fill in your API key (see [Environment Variables](#environment-variables)).

### 5. Start the backend
```bash
uvicorn shadowmap_backend_main:app --reload --host 0.0.0.0 --port 8000
```
API docs available at: `http://localhost:8000/docs`

### 6. Open the dashboard
```bash
# Option A — direct file open
open index.html

# Option B — serve via Python (recommended, avoids CORS issues)
python -m http.server 8080
# → http://localhost:8080
```

---

## Environment Variables

Copy `_env` → `.env` and fill in the following:

```env
# ── Required ──────────────────────────────────────────────
# Get from https://console.x.ai  (xAI Grok)
GROK_API_KEY=gsk_...

# ── Optional ───────────────────────────────────────────────
# Microsoft Planetary Computer (auto-signed if blank)
PLANETARY_COMPUTER_KEY=

# Google Earth Engine (for GEE integration)
GEE_SERVICE_ACCOUNT=
GEE_KEY_FILE=gee-key.json

# Backend config
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false
```

> **Note:** The frontend reads the Grok API key from a text input in the dashboard UI (client-side only). The backend uses `GROK_API_KEY` / `GROQ_API_KEY` from `.env`.

---

## Running the Backend

```bash
# Development (auto-reload)
uvicorn shadowmap_backend_main:app --reload --port 8000

# Production
uvicorn shadowmap_backend_main:app --host 0.0.0.0 --port 8000 --workers 4
```

Interactive API docs: `http://localhost:8000/docs`  
ReDoc: `http://localhost:8000/redoc`

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health check |
| `GET` | `/rivers` | All monitored river summaries |
| `GET` | `/hotspots` | All 20 documented hotspots |
| `POST` | `/analyze` | ML risk analysis for a coordinate |
| `POST` | `/intelligence/briefing` | Grok AI enforcement briefing |
| `POST` | `/intelligence/national-summary` | National mining summary |
| `POST` | `/raid/plan` | Full raid plan for a target site |
| `POST` | `/raid/routes` | Access route computation |
| `POST` | `/raid/window` | Optimal extraction/raid timing |
| `POST` | `/river/simulate` | 12-month river physics simulation |
| `POST` | `/river/predict-collapse` | Collapse risk assessment |
| `POST` | `/river/intervention` | BAU vs enforcement scenario |
| `GET` | `/satellite/metadata` | Latest Sentinel-2 pass info |
| `POST` | `/satellite/fetch` | Fetch scene for coordinate |
| `GET` | `/satellite/timelapse/{river_id}` | 5-year time-lapse data |
| `POST` | `/satellite/detect-change` | NDWI change detection |
| `GET` | `/alerts` | Active enforcement alerts |
| `GET` | `/stats` | Platform statistics |

---

## ML Models

### GBM Risk Predictor (`shadowmap_ml_risk_predictor.py`)
- **Training data:** 200 SPCB field reports (real enforcement case data)
- **Features:** `ndwi_anomaly`, `truck_frequency`, `time_of_day`, `distance_to_road`, `historical_violation`, `night_light_index`, `erosion_rate`
- **Algorithm:** GradientBoostingClassifier + XGBoost ensemble
- **Validation:** 5-fold cross-validation, AUC = **0.91**
- **Output:** Risk score 0–100, severity classification, SHAP feature attribution

### TF.js Neural Network (in-browser)
- Architecture: Dense(64, ReLU) → BatchNorm → Dropout(0.3) → Dense(32) → Dense(1, Sigmoid)
- Trained client-side on 20 hotspot samples during dashboard load
- Used for real-time risk inference on clicked map coordinates

### DBSCAN Clustering (`shadowmap_ml_models.py`)
- Haversine distance metric (geodesic, not Euclidean)
- Epsilon: 0.05° (~5.5 km), MinSamples: 2
- Survey of India GPS coordinates for seed points

---

## River Systems Monitored

| River | States | Length | Hotspots | Key Legal Reference |
|-------|--------|--------|----------|---------------------|
| **Krishna** | AP · KA · MH | 1,400 km | 8 sites | AP HC WP/2019/8821 |
| **Godavari** | AP · TS · MH | 1,465 km | 7 sites | NGT Order SW/2021/0173 |
| **Cauvery** | KA · TN | 800 km | 3 sites | CPCB/CV/2022/234 |
| **Mahanadi** | OD · CG | 858 km | 2 sites | OSPCB/MN/2023/089 |

---

## Deployment

### Docker (recommended for production)
```bash
# Build image
docker build -t shadowmap-ai .

# Run
docker run -p 8000:8000 --env-file .env shadowmap-ai
```

### Render / Railway / Fly.io
Set environment variables in the dashboard and use:
```
Start command: uvicorn shadowmap_backend_main:app --host 0.0.0.0 --port $PORT
```

### Vercel / Netlify (frontend only)
The `index.html` can be deployed as a static site. The frontend will use the public fallback mock data if no backend is reachable.

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "feat: add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

### Commit Convention
```
feat:     New feature
fix:      Bug fix
docs:     Documentation update
ml:       ML model changes
api:      Backend endpoint changes
ui:       Dashboard / frontend changes
```

---

## Legal & Compliance

This platform is designed to **support**, not replace, lawful enforcement action by authorised government agencies.

- MMDR Act 1957 — Mines and Minerals (Development and Regulation)
- EPA 1986 — Environment Protection Act
- NGT Act 2010 — National Green Tribunal
- IPC §379 — Theft of mineral resources

All satellite data is sourced from open ESA Copernicus / Microsoft Planetary Computer APIs. No private data is stored by this platform.

---

## Acknowledgements

- **ESA Copernicus Programme** — Sentinel-2 satellite imagery
- **Microsoft Planetary Computer** — STAC API and cloud-free scene access
- **OpenStreetMap contributors** — Road network data via osmnx
- **NGT · State PCBs · CWC** — Field enforcement data and legal references
- **xAI / Groq** — LLM inference for tactical intelligence

---

<div align="center">

**ShadowMap AI v5.0**  
*Protecting India's rivers with Artificial Intelligence*

`TF.js` · `Grok AI` · `Sentinel-2` · `OSM` · `FastAPI` · `React`

</div>
