# 🔬 Shopper Affinity Discovery

> **Hybrid ML/LLM Behavioral Affinity Framework** for e-commerce customer segmentation, persona discovery, and merchandising intelligence.

Built with **scikit-learn** (K-Means + PCA) · **Google Gemini 2.0 Flash** (LLM) · **Flask** (API) · **Chart.js** (Visualization)

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    HYBRID ML/LLM PIPELINE                       │
│                                                                 │
│  ┌──────────┐   ┌──────────────┐   ┌───────────────┐          │
│  │  CSV      │──▶│  Feature     │──▶│  K-Means      │          │
│  │  Ingest   │   │  Engineering │   │  Clustering   │          │
│  │ (pandas)  │   │  (RFM + DSI) │   │ (scikit-learn)│          │
│  └──────────┘   └──────────────┘   └───────┬───────┘          │
│                                            │                   │
│                  ┌─────────────────────────┘                   │
│                  ▼                                              │
│  ┌──────────────────┐   ┌──────────────────────┐              │
│  │  PCA Reduction    │──▶│  Persona Assignment   │              │
│  │  (2 components)   │   │  (Rule-ML Hybrid)     │              │
│  └──────────────────┘   └──────────┬───────────┘              │
│                                    │                           │
│                  ┌─────────────────┘                           │
│                  ▼                                              │
│  ┌──────────────────────────────────────────────┐              │
│  │  LLM INTERPRETATION (Gemini 2.0 Flash)        │              │
│  │  • Executive Summary      • Anomaly Analysis  │              │
│  │  • Persona Insights       • Merch. Directives │              │
│  └──────────────────────────────────────────────┘              │
│                                                                 │
│  ┌──────────────────────────────────────────────┐              │
│  │  FLASK API SERVER                             │              │
│  │  GET /api/analysis  →  ML results (JSON)      │              │
│  │  GET /api/llm       →  LLM insights (JSON)    │              │
│  │  GET /api/health    →  Pipeline metadata       │              │
│  └──────────────────────────────────────────────┘              │
│                          │                                      │
│                          ▼                                      │
│  ┌──────────────────────────────────────────────┐              │
│  │  INTERACTIVE DASHBOARD (Chart.js + Vanilla JS)│              │
│  │  5 tabs: Overview · Personas · Affinity ·     │              │
│  │          Directives · ML Pipeline             │              │
│  └──────────────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🧮 Mathematical Framework

### 1. RFM Model (Recency · Frequency · Monetary)

Each customer is scored on three axes using **quantile-based quintile scoring** (1–5):

| Metric      | Source Column            | Derivation                                        |
|-------------|--------------------------|---------------------------------------------------|
| **Recency** | `Previous Purchases`     | `R = max(1, 51 - Previous Purchases)` (lower = more recent) |
| **Frequency** | `Frequency of Purchases` | Mapped to annual rate: Weekly→52, Monthly→12, Quarterly→4, etc. |
| **Monetary** | `Purchase Amount (USD)`  | Raw dollar value per transaction                  |

**RFM Total Score** = R_score + F_score + M_score (each 1–5, total range 3–15)

### 2. Loyalty Score (L)

$$L = \frac{\text{Frequency} \times \text{Monetary}}{\text{Recency}}$$

Higher L = more valuable customer. Combines purchase velocity, spend level, and engagement recency into a single scalar.

### 3. Discount Sensitivity Index (DSI)

$$DSI = \frac{(\text{Discount Applied} + \text{Promo Code Used})}{\text{Review Rating}} \times 100$$

Where Discount/Promo = 1 if Yes, 0 if No. Higher DSI = more deal-driven (lower satisfaction despite deal usage).

### 4. K-Means Clustering

- **Algorithm**: K-Means (scikit-learn, k=4, 10 initializations, 300 max iterations)
- **Features**: `[loyalty_score, monetary, freq_numeric, recency, DSI, age]`
- **Preprocessing**: StandardScaler normalization
- **Visualization**: PCA reduction to 2 components for scatter plot

---

## 🧑‍🤝‍🧑 Discovered Personas

K-Means clustering on 6 RFM+DSI features reveals **4 distinct behavioral archetypes**:

| Persona | Emoji | Behavioral Profile | Key Metric |
|---------|-------|-------------------|------------|
| **The Loyalist** | 👑 | High-frequency, high-loyalty. Values consistency over discounts. | Highest L score |
| **The Discount Sniper** | 🎯 | Deal-driven, promo-code hunters. Below-average basket size. | Highest DSI |
| **The Panic-Buyer** | 😰 | Infrequent but high-spend. Driven by urgency/gifting occasions. | Highest AOV |
| **The Casual Browser** | 🛋️ | Silent majority. Moderate everything. Highest conversion opportunity. | Largest segment |

Persona assignment uses a **Rule-ML Hybrid** approach: K-Means determines cluster membership, then clusters are mapped to persona archetypes based on centroid characteristics (loyalty, frequency, DSI rankings).

---

## 🔥 Key Analyses

### Category × Season Affinity Heatmap
Cross-tabulation of all 4 categories against 4 seasons, revealing purchase intensity patterns. Highlights the **Male → Blouse → Winter** anomaly.

### The Winter Blouse Anomaly 🔍
Counter-seasonal behavior: male shoppers purchasing blouses in winter. Interpreted as **gift-giving behavior** (holiday season), explaining:
- Lower-than-average satisfaction rating (size/style uncertainty)
- Mid-range gift price point spending
- High previous purchase counts (returning customers, not explorers)

### Merchandising Directives
3 data-driven actions derived from **Subscription Status × Frequency of Purchases**:
1. **Activate Dormant Subscribers** — reactivation via personalized email
2. **Upsell High-Frequency Buyers** — tiered loyalty rewards
3. **Convert Non-Sub Deal-Seekers** — "First Month Free" subscription offer

---

## 🤖 LLM Integration (Gemini 2.0 Flash)

The LLM layer generates **natural-language intelligence** grounded in ML results:

| Module | Input | Output |
|--------|-------|--------|
| **Executive Summary** | KPIs + Persona stats | 3–4 sentence C-suite briefing |
| **Persona Insights** | Cluster statistics | Psychographic reasoning + marketing tactic per persona |
| **Anomaly Interpretation** | Blouse/Winter data | Gift-giving hypothesis + merchandising action |
| **Merchandising Directives** | Subscriber data + personas | 3 actionable quarterly directives with ROI projections |

All LLM outputs are served via `/api/llm` and rendered as labeled "🤖 GEMINI AI" sections in the dashboard.

---

## 📁 Project Structure

```
GDGhack/
├── shopping_trends.csv      # Source dataset (3,900 records × 19 features)
├── analysis_engine.py       # ML pipeline: RFM, DSI, K-Means, PCA, persona assignment
├── llm_insights.py          # Gemini LLM integration: persona insights, anomaly, directives
├── server.py                # Flask API server (serves ML + LLM results)
├── index.html               # Dashboard HTML (5-tab layout)
├── styles.css               # Dark mode UI with neon blue/violet accents
├── dashboard.js             # Frontend engine (API-first, CSV fallback)
└── README.md                # This file
```

---

## 🚀 Setup & Run

### Prerequisites
- Python 3.10+
- Google Gemini API key

### Installation

```bash
pip install pandas scikit-learn flask flask-cors numpy google-generativeai
```

### Configure API Key

In `llm_insights.py`, line 17:
```python
GEMINI_API_KEY = "your-gemini-api-key-here"
```

### Start the Server

```bash
python -u server.py
```

The server will:
1. **Ingest** — Load `shopping_trends.csv` via pandas (~0.1s)
2. **Engineer Features** — Compute RFM scores, Loyalty (L), DSI (~0.3s)
3. **Cluster** — Run K-Means (k=4) + PCA reduction (~0.5s)
4. **Build Results** — Generate all chart data, heatmaps, persona stats (~0.5s)
5. **LLM Insights** — Call Gemini 4× for natural-language interpretations (~30-60s)
6. **Serve** — Flask starts on `http://localhost:5000`

### Access the Dashboard

| URL | Description |
|-----|-------------|
| `http://localhost:5000` | Interactive dashboard |
| `http://localhost:5000/api/health` | Pipeline metadata + status |
| `http://localhost:5000/api/analysis` | Full ML results (JSON) |
| `http://localhost:5000/api/llm` | LLM-generated insights (JSON) |

### Offline Mode (No Python)

Open `index.html` directly in a browser or via VS Code Live Server. The dashboard will automatically fall back to **client-side CSV processing** using PapaParse — all charts render, but without K-Means clustering or LLM insights.

---

## 🖥️ Dashboard Tabs

### 1. Overview
- KPI cards (Avg Purchase, Rating, Top Category, Top Season)
- Loyalty Score Distribution (bar chart)
- Discount Sensitivity by Segment (horizontal bar)
- Category Revenue Breakdown (doughnut)
- Purchase Frequency Distribution (bar)
- Customer Segment Cluster Map (scatter — Loyalty vs. Spend)

### 2. Personas
- 4 persona cards with stats (count, avg spend, loyalty, DSI, revenue share)
- 🤖 LLM behavioral insight chips (when Gemini connected)
- Persona Revenue Split (doughnut)
- Persona Avg Loyalty Score (horizontal bar)

### 3. Affinity Map
- Category × Season Heatmap (interactive HTML table)
- Winter Blouse Anomaly Spotlight with ML + LLM interpretation
- Cross-Category Purchase Frequency (Top 12 items, horizontal bar)
- Seasonal Spend Patterns (radar chart)

### 4. Directives
- 3 Merchandising Directive cards (ML-generated)
- 🤖 LLM Directive cards (Gemini-generated, when connected)
- Subscription × Frequency Revenue Matrix (stacked bar)
- Payment Method Preference by Frequency (stacked bar)

### 5. ML Pipeline
- Architecture diagram (5-step pipeline visualization)
- ML Model Metadata panel (algorithm, features, inertia, PCA variance)
- Cluster Centroids table (inverse-scaled feature values per persona)
- PCA Cluster Visualization (true ML coordinates scatter plot)

---

## 📊 Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| `Customer ID` | int | Unique identifier |
| `Age` | int | Customer age (18–70) |
| `Gender` | str | All "Male" in this dataset |
| `Item Purchased` | str | Product name (Blouse, Sweater, Jeans, etc.) |
| `Category` | str | Clothing, Footwear, Outerwear, Accessories |
| `Purchase Amount (USD)` | float | Transaction value ($20–$100) |
| `Location` | str | US state |
| `Size` | str | S, M, L, XL |
| `Color` | str | Product color |
| `Season` | str | Spring, Summer, Fall, Winter |
| `Review Rating` | float | 1.0–5.0 |
| `Subscription Status` | str | Yes/No |
| `Payment Method` | str | Credit Card, PayPal, etc. |
| `Shipping Type` | str | Express, Free Shipping, etc. |
| `Discount Applied` | str | Yes/No |
| `Promo Code Used` | str | Yes/No |
| `Previous Purchases` | int | Historical purchase count (1–50) |
| `Preferred Payment Method` | str | Venmo, Cash, Credit Card, etc. |
| `Frequency of Purchases` | str | Weekly, Bi-Weekly, Monthly, Quarterly, Annually |

**Records**: 3,900 | **Features**: 19

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| ML Engine | pandas, scikit-learn, numpy | RFM scoring, K-Means, PCA, StandardScaler |
| LLM | Google Gemini 2.0 Flash | Natural-language insight generation |
| API | Flask, Flask-CORS | REST endpoints for ML + LLM results |
| Frontend | HTML5, CSS3, Vanilla JS | Dashboard structure and logic |
| Charts | Chart.js 4.4.1 | Bar, doughnut, scatter, radar charts |
| CSV Parsing | PapaParse 5.4.1 | Client-side fallback data loading |
| Design | Custom CSS | Dark mode, glassmorphism, neon accents |

---

## 📝 License

Built for GDG Hackathon 2026. MIT License.
