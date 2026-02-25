"""
================================================
SHOPPER AFFINITY DISCOVERY — FLASK API SERVER
Hybrid ML/LLM Architecture
================================================
Endpoints:
  GET /               → Serves static frontend
  GET /api/health     → Health check + ML metadata
  GET /api/analysis   → Full ML analysis JSON
  GET /api/llm        → LLM-generated insights (Gemini)
================================================
"""

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from analysis_engine import ShopperAffinityEngine
from llm_insights import run_all_llm_insights
import time, traceback

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# -- Run ML pipeline on startup with demo dataset --
print("\n" + "=" * 56)
print("  SHOPPER AFFINITY DISCOVERY -- Hybrid ML/LLM Server")
print("=" * 56 + "\n")

start = time.time()
engine = ShopperAffinityEngine('shopping_trends.csv')
engine.ingest().engineer_features().cluster().build_results()
ml_elapsed = time.time() - start
print(f"\n[OK] ML pipeline completed in {ml_elapsed:.2f}s")

ANALYSIS_RESULTS = engine.results

# -- Run LLM pipeline on startup --
LLM_RESULTS = {}
try:
    llm_start = time.time()
    LLM_RESULTS = run_all_llm_insights(ANALYSIS_RESULTS)
    llm_elapsed = time.time() - llm_start
    print(f"[OK] LLM pipeline completed in {llm_elapsed:.2f}s\n")
except Exception as e:
    print(f"[!] LLM pipeline error (non-fatal): {e}")
    traceback.print_exc()
    print("[->] Dashboard will load with ML-only results\n")


@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('.', path)


@app.route('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'engine': 'ShopperAffinityEngine v1.0',
        'architecture': 'Hybrid ML/LLM',
        'ml_time': f'{ml_elapsed:.2f}s',
        'llm_available': bool(LLM_RESULTS),
        'pipeline': [
            'Data Ingestion (pandas)',
            'Feature Engineering (RFM + DSI)',
            'K-Means Clustering (scikit-learn)',
            'PCA Dimensionality Reduction',
            'Persona Assignment (Rule-ML Hybrid)',
            'LLM Interpretation (Gemini 2.0 Flash)',
            'Affinity Matrix Generation',
            'Merchandising Intelligence',
        ],
        'ml_metadata': ANALYSIS_RESULTS.get('ml_metadata', {}),
    })


@app.route('/api/analysis')
def analysis():
    return jsonify(ANALYSIS_RESULTS)


@app.route('/api/llm')
def llm():
    if LLM_RESULTS:
        return jsonify(LLM_RESULTS)
    return jsonify({'error': 'LLM insights not available'}), 503



if __name__ == '__main__':
    print("[->] Starting Hybrid ML/LLM server on http://localhost:5000")
    print("[->] Dashboard:     http://localhost:5000")
    print("[->] API Health:    http://localhost:5000/api/health")
    print("[->] ML Analysis:   http://localhost:5000/api/analysis")
    print("[->] LLM Insights:  http://localhost:5000/api/llm\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
