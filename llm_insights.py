"""
================================================
GEMINI LLM INSIGHTS MODULE
Generates natural-language intelligence from ML results
================================================
Uses Google Gemini API to produce:
  - Persona narratives grounded in cluster statistics
  - Anomaly interpretations (e.g., Male/Blouse/Winter)
  - Merchandising directives with ROI projections
  - Executive summary of the full analysis
================================================
"""

import google.generativeai as genai
import json, time

GEMINI_API_KEY = "AIzaSyCNerFnlGG4WMSequbXhbJF_W3yDzrVnEs"

genai.configure(api_key=GEMINI_API_KEY)


def _call_gemini(prompt: str, max_retries: int = 2) -> str:
    """Call Gemini API with retries."""
    model = genai.GenerativeModel("gemini-2.5-flash")
    for attempt in range(max_retries + 1):
        try:
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            if attempt < max_retries:
                time.sleep(2)
                continue
            print(f"[!] Gemini API error: {e}")
            return ""


def generate_persona_insights(personas: list, ml_metadata: dict) -> list:
    """Generate deep behavioral insights for each persona using Gemini."""
    prompt = f"""You are a Senior E-commerce Data Scientist. I ran a K-Means clustering algorithm
({ml_metadata.get('n_clusters', 4)} clusters, features: {ml_metadata.get('features_used', [])})
on a shopping behavior dataset. The Loyalty Score formula is: L = (Frequency × Monetary) / Recency.

Here are the 4 discovered customer personas with their statistics:

{json.dumps(personas, indent=2)}

For EACH persona, write a 2-3 sentence behavioral insight that explains:
1. WHY they behave this way (psychographic reasoning)
2. ONE specific marketing tactic to engage them

Return ONLY a JSON array of 4 objects, each with:
- "name": persona name
- "insight": the behavioral insight (2-3 sentences, concise)
- "tactic": one specific marketing tactic (1 sentence)

Return raw JSON only, no markdown fences."""

    raw = _call_gemini(prompt)
    try:
        # Strip markdown fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]
        return json.loads(cleaned)
    except (json.JSONDecodeError, Exception) as e:
        print(f"[!] Persona insight parsing failed: {e}")
        return []


def generate_anomaly_interpretation(anomaly_data: dict) -> str:
    """Generate a psychographic interpretation of the Male/Blouse/Winter anomaly."""
    prompt = f"""You are a Senior E-commerce Data Scientist analyzing a behavioral anomaly.

DATA: In a dataset of {anomaly_data['total']} shopping transactions (all Male customers),
{anomaly_data['count']} purchased Blouses in Winter.
- Average rating: {anomaly_data['avg_rating']}/5
- Average spend: ${anomaly_data['avg_spend']}
- Average age: {anomaly_data['avg_age']} years
- Average previous purchases: {anomaly_data['avg_prev_purchases']}

Write a concise analysis (4-5 bullet points) explaining:
1. The gift-giving hypothesis
2. Cross-gender purchasing patterns
3. Why the rating is lower than average
4. A specific merchandising action to capitalize on this trend

Return as a JSON object with a single key "bullets" containing an array of strings.
Return raw JSON only, no markdown fences."""

    raw = _call_gemini(prompt)
    try:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]
        return json.loads(cleaned)
    except (json.JSONDecodeError, Exception) as e:
        print(f"[!] Anomaly interpretation parsing failed: {e}")
        return {"bullets": []}


def generate_merchandising_directives(directives_data: dict, personas: list) -> list:
    """Generate 3 data-driven merchandising directives using Gemini."""
    persona_summary = json.dumps([{"name": p["name"], "count": p["count"], "avg_spend": p["avg_spend"], "avg_loyalty": p["avg_loyalty"]} for p in personas], indent=2)
    prompt = f"""You are a Senior Merchandising Strategist. Based on the following data from our
e-commerce behavioral analysis:

Subscriber Data:
{json.dumps(directives_data, indent=2)}

Customer Personas (summarized):
{persona_summary}

Generate exactly 3 specific, actionable merchandising directives that the marketing team
can implement THIS QUARTER. Each directive must be grounded in the Subscription Status
and Frequency of Purchases data.

Return a JSON array of 3 objects, each with:
- "title": directive name (5-7 words, action-oriented)
- "target": who this targets (e.g., "Subscription: Yes · Frequency: Annually")
- "action": the specific action (2-3 sentences, include expected % impact)
- "kpi": one measurable KPI to track success

Return raw JSON only, no markdown fences."""

    raw = _call_gemini(prompt)
    try:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]
        return json.loads(cleaned)
    except (json.JSONDecodeError, Exception) as e:
        print(f"[!] Directives parsing failed: {e}")
        return []


def generate_executive_summary(kpis: dict, personas: list, ml_metadata: dict) -> str:
    """Generate a 3-4 sentence executive summary of the full analysis."""
    segment_summary = json.dumps([{"name": p["name"], "count": p["count"], "revenue_share": p["revenue_share"]} for p in personas])
    prompt = f"""You are a VP of Analytics presenting to the C-suite. Summarize these findings in
exactly 3-4 sentences, professional tone:

KPIs: {json.dumps(kpis)}
Segments: {segment_summary}
ML Method: K-Means ({ml_metadata.get('n_clusters')} clusters), Loyalty = (F*M)/R

Focus on: biggest revenue opportunity, highest-risk segment, and one quick win.
Return raw text only, no JSON, no markdown."""

    return _call_gemini(prompt).strip()


def run_all_llm_insights(analysis_results: dict) -> dict:
    """Run the full LLM insight generation pipeline."""
    print("[->] Generating LLM insights via Gemini...")
    llm_results = {}

    # 1. Executive Summary
    print("  [1/4] Executive summary...")
    llm_results['executive_summary'] = generate_executive_summary(
        analysis_results['kpis'],
        analysis_results['personas'],
        analysis_results['ml_metadata']
    )

    # 2. Persona Insights
    print("  [2/4] Persona behavioral insights...")
    llm_results['persona_insights'] = generate_persona_insights(
        analysis_results['personas'],
        analysis_results['ml_metadata']
    )

    # 3. Anomaly Interpretation
    print("  [3/4] Anomaly interpretation...")
    llm_results['anomaly_interpretation'] = generate_anomaly_interpretation(
        analysis_results['anomaly_blouse_winter']
    )

    # 4. Merchandising Directives
    print("  [4/4] Merchandising directives...")
    llm_results['merchandising_directives'] = generate_merchandising_directives(
        analysis_results['directives_data'],
        analysis_results['personas']
    )

    print("[OK] LLM insight generation complete")
    return llm_results
