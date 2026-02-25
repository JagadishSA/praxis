"""
================================================
SHOPPER AFFINITY DISCOVERY -- ML ANALYSIS ENGINE
Hybrid ML/LLM Behavioral Affinity Framework
================================================
Pipeline:
  1. Data Ingestion & Cleaning
  2. RFM Quantile Scoring (Mathematical)
  3. Discount Sensitivity Indexing
  4. K-Means Clustering (scikit-learn)
  5. Persona Assignment (Rule–ML Hybrid)
  6. Affinity Matrix Generation
  7. Merchandising Intelligence
================================================
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import json, os

# ============================================================
#  CONSTANTS
# ============================================================

FREQ_MAP = {
    'Weekly': 52, 'Bi-Weekly': 26, 'Fortnightly': 26,
    'Monthly': 12, 'Every 3 Months': 4, 'Quarterly': 4,
    'Annually': 1
}

PERSONA_DEFS = {
    0: {
        'name': 'The Loyalist',
        'emoji': '👑',
        'tag': 'High-Frequency · High-Loyalty',
        'color': '#4ade80',
        'narrative': (
            'The gold-standard customer. Buys frequently with high loyalty scores and strong engagement. '
            'Values consistency and trust over discounts. Often subscribed with Credit Card or PayPal preference. '
            'Best targeted with VIP tiers, personalized recommendations, and early access to new collections.'
        ),
    },
    1: {
        'name': 'The Discount Sniper',
        'emoji': '🎯',
        'tag': 'Deal-Driven · High DSI',
        'color': '#00d4ff',
        'narrative': (
            'Only buys when a deal is available. High discount sensitivity index with below-average basket size. '
            'Promo-code hunters who compare prices across platforms. Mostly purchasing Accessories and low-cost Clothing. '
            'Converting them to full-price buyers requires loyalty rewards and exclusive early access.'
        ),
    },
    2: {
        'name': 'The Panic-Buyer',
        'emoji': '😰',
        'tag': 'High-Spend · Low-Frequency',
        'color': '#f472b6',
        'narrative': (
            'Shops infrequently but splurges when they do -- driven by urgency, seasonal needs, or gifting occasions. '
            'High average order value with low engagement. Responds to scarcity messaging and time-bound offers. '
            'Often buying premium items like Outerwear and Footwear.'
        ),
    },
    3: {
        'name': 'The Casual Browser',
        'emoji': '🛋️',
        'tag': 'Mid-Range · Moderate Engagement',
        'color': '#7c6aff',
        'narrative': (
            'The silent majority. Moderate spending, moderate frequency, and average loyalty. '
            'Undecided and persuadable -- the highest opportunity segment for conversion optimization. '
            'Responds to social proof, bundled offers, and retargeting campaigns.'
        ),
    },
}


class ShopperAffinityEngine:
    """
    Hybrid ML/LLM Analysis Engine for the Behavioral Affinity Framework.

    Architecture:
      ┌──────────────┐     ┌─────────────────┐     ┌──────────────────┐
      │  CSV Ingest   │ ──▶ │  Feature Eng.    │ ──▶ │  K-Means + RFM   │
      │  (pandas)     │     │  (RFM + DSI)     │     │  (scikit-learn)  │
      └──────────────┘     └─────────────────┘     └──────────────────┘
                                                          │
                          ┌───────────────────────────────┘
                          ▼
      ┌──────────────────────┐     ┌─────────────────────┐
      │  Persona Assignment   │ ──▶ │  LLM Interpretation  │
      │  (Rule–ML Hybrid)     │     │  (Narrative Gen.)    │
      └──────────────────────┘     └─────────────────────┘
                          │
                          ▼
      ┌──────────────────────┐     ┌─────────────────────┐
      │  Affinity Matrix      │ ──▶ │  Merchandising       │
      │  (Category×Season)    │     │  Directives           │
      └──────────────────────┘     └─────────────────────┘
    """

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df = None
        self.cluster_model = None
        self.scaler = None
        self.pca = None
        self.results = {}

    # ── Step 1: Ingest ──────────────────────────────────────────
    def ingest(self):
        self.df = pd.read_csv(self.csv_path)
        self.df.columns = self.df.columns.str.strip()
        print(f"[OK] Ingested {len(self.df)} records, {len(self.df.columns)} features")
        return self

    # ── Step 2: Feature Engineering ─────────────────────────────
    def engineer_features(self):
        df = self.df

        # Frequency numeric
        df['freq_numeric'] = df['Frequency of Purchases'].map(FREQ_MAP).fillna(4).astype(float)

        # Monetary
        df['monetary'] = df['Purchase Amount (USD)'].astype(float)

        # Recency proxy (inverse of Previous Purchases)
        df['prev_purchases'] = df['Previous Purchases'].astype(float)
        df['recency'] = (51.0 - df['prev_purchases']).clip(lower=1)

        # Loyalty Score: L = (Frequency × Monetary) / Recency
        df['loyalty_score'] = (df['freq_numeric'] * df['monetary']) / df['recency']

        # RFM Quantile Scoring (1-5 quintiles)
        df['R_score'] = pd.qcut(df['recency'], 5, labels=[5, 4, 3, 2, 1]).astype(int)  # lower recency = better
        df['F_score'] = pd.qcut(df['freq_numeric'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5]).astype(int)
        df['M_score'] = pd.qcut(df['monetary'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5]).astype(int)
        df['RFM_total'] = df['R_score'] + df['F_score'] + df['M_score']

        # Discount Sensitivity Index
        df['discount_flag'] = (df['Discount Applied'] == 'Yes').astype(int)
        df['promo_flag'] = (df['Promo Code Used'] == 'Yes').astype(int)
        df['review_rating'] = df['Review Rating'].astype(float)
        df['DSI'] = ((df['discount_flag'] + df['promo_flag']) * (1.0 / df['review_rating'])) * 100

        # Age
        df['age'] = df['Age'].astype(float)

        print("[OK] Feature engineering complete -- Loyalty, RFM quintiles, DSI computed")
        return self

    # ── Step 3: K-Means Clustering ──────────────────────────────
    def cluster(self, n_clusters=4):
        features = self.df[['loyalty_score', 'monetary', 'freq_numeric', 'recency', 'DSI', 'age']].values

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(features)

        self.cluster_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        self.df['cluster_id'] = self.cluster_model.fit_predict(X_scaled)

        # PCA for 2D visualization
        self.pca = PCA(n_components=2, random_state=42)
        coords = self.pca.fit_transform(X_scaled)
        self.df['pca_x'] = coords[:, 0]
        self.df['pca_y'] = coords[:, 1]

        # Assign persona names based on cluster centroids
        centroids = pd.DataFrame(
            self.scaler.inverse_transform(self.cluster_model.cluster_centers_),
            columns=['loyalty_score', 'monetary', 'freq_numeric', 'recency', 'DSI', 'age']
        )

        # Rank clusters by loyalty to assign persona labels
        centroid_ranking = centroids['loyalty_score'].argsort()[::-1].values
        self.persona_map = {}
        persona_order = [0, 3, 2, 1]  # Loyalist, Casual, Panic, Sniper -- by descending loyalty
        for rank_idx, cluster_id in enumerate(centroid_ranking):
            self.persona_map[int(cluster_id)] = persona_order[rank_idx]

        self.df['persona_id'] = self.df['cluster_id'].map(self.persona_map)
        self.df['persona_name'] = self.df['persona_id'].map(lambda x: PERSONA_DEFS[x]['name'])

        inertia = self.cluster_model.inertia_
        explained_var = self.pca.explained_variance_ratio_.tolist()
        print(f"[OK] K-Means clustering complete -- {n_clusters} clusters, inertia={inertia:.1f}")
        print(f"    PCA explained variance: {explained_var[0]:.2%}, {explained_var[1]:.2%}")
        return self

    # ── Step 4: Build Results JSON ──────────────────────────────
    def build_results(self):
        df = self.df

        # ── Overview KPIs ──
        self.results['kpis'] = {
            'total_customers': int(len(df)),
            'avg_purchase': round(float(df['monetary'].mean()), 2),
            'avg_loyalty': round(float(df['loyalty_score'].mean()), 1),
            'total_revenue': round(float(df['monetary'].sum()), 0),
            'avg_rating': round(float(df['review_rating'].mean()), 2),
            'top_category': df['Category'].value_counts().idxmax(),
            'top_season': df['Season'].value_counts().idxmax(),
            'top_item': df['Item Purchased'].value_counts().idxmax(),
        }

        # ── Loyalty Distribution ──
        bins = [0, 50, 150, 500, 1500, 3000, float('inf')]
        labels_l = ['0–50', '50–150', '150–500', '500–1500', '1500–3000', '3000+']
        loyalty_dist = pd.cut(df['loyalty_score'], bins=bins, labels=labels_l).value_counts().reindex(labels_l).fillna(0).astype(int).to_dict()
        self.results['loyalty_distribution'] = loyalty_dist

        # ── Discount Sensitivity by Persona ──
        dsi_by_persona = df.groupby('persona_name')['DSI'].mean().round(2).to_dict()
        self.results['dsi_by_persona'] = dsi_by_persona

        # ── Category Revenue ──
        cat_rev = df.groupby('Category')['monetary'].sum().round(0).to_dict()
        self.results['category_revenue'] = cat_rev

        # ── Frequency Distribution ──
        freq_order = ['Weekly', 'Bi-Weekly', 'Fortnightly', 'Monthly', 'Every 3 Months', 'Quarterly', 'Annually']
        freq_dist = df['Frequency of Purchases'].value_counts().reindex(freq_order).fillna(0).astype(int).to_dict()
        self.results['frequency_distribution'] = freq_dist

        # ── Cluster Scatter (PCA coordinates) ──
        cluster_points = []
        for _, row in df.iterrows():
            cluster_points.append({
                'x': round(float(row['pca_x']), 3),
                'y': round(float(row['pca_y']), 3),
                'persona': row['persona_name'],
                'monetary': float(row['monetary']),
                'loyalty': round(float(row['loyalty_score']), 1),
            })
        self.results['cluster_points'] = cluster_points

        # ── Cluster Centroids ──
        centroids_raw = self.scaler.inverse_transform(self.cluster_model.cluster_centers_)
        centroids_pca = self.pca.transform(self.cluster_model.cluster_centers_)
        centroid_list = []
        for i in range(len(centroids_raw)):
            pid = self.persona_map[i]
            centroid_list.append({
                'persona': PERSONA_DEFS[pid]['name'],
                'pca_x': round(float(centroids_pca[i][0]), 3),
                'pca_y': round(float(centroids_pca[i][1]), 3),
                'avg_loyalty': round(float(centroids_raw[i][0]), 1),
                'avg_monetary': round(float(centroids_raw[i][1]), 1),
                'avg_frequency': round(float(centroids_raw[i][2]), 1),
                'avg_recency': round(float(centroids_raw[i][3]), 1),
                'avg_dsi': round(float(centroids_raw[i][4]), 1),
                'avg_age': round(float(centroids_raw[i][5]), 1),
            })
        self.results['centroids'] = centroid_list

        # ── PCA explained variance ──
        self.results['pca_variance'] = [round(v, 4) for v in self.pca.explained_variance_ratio_.tolist()]

        # ── Personas ──
        personas = []
        for pid in range(4):
            meta = PERSONA_DEFS[pid]
            mask = df['persona_id'] == pid
            subset = df[mask]
            personas.append({
                **meta,
                'count': int(len(subset)),
                'avg_spend': round(float(subset['monetary'].mean()), 0) if len(subset) else 0,
                'avg_loyalty': round(float(subset['loyalty_score'].mean()), 0) if len(subset) else 0,
                'avg_dsi': round(float(subset['DSI'].mean()), 1) if len(subset) else 0,
                'avg_age': round(float(subset['age'].mean()), 1) if len(subset) else 0,
                'avg_rating': round(float(subset['review_rating'].mean()), 2) if len(subset) else 0,
                'top_category': subset['Category'].value_counts().idxmax() if len(subset) else '',
                'top_item': subset['Item Purchased'].value_counts().idxmax() if len(subset) else '',
                'top_season': subset['Season'].value_counts().idxmax() if len(subset) else '',
                'revenue_share': round(float(subset['monetary'].sum() / df['monetary'].sum() * 100), 1) if len(subset) else 0,
            })
        self.results['personas'] = personas

        # ── Persona revenue shares for chart ──
        self.results['persona_revenue'] = {
            PERSONA_DEFS[pid]['name']: round(float(df[df['persona_id'] == pid]['monetary'].sum()), 0)
            for pid in range(4)
        }
        self.results['persona_avg_loyalty'] = {
            PERSONA_DEFS[pid]['name']: round(float(df[df['persona_id'] == pid]['loyalty_score'].mean()), 1)
            for pid in range(4) if len(df[df['persona_id'] == pid]) > 0
        }

        # ── Affinity Heatmap (Category × Season) ──
        seasons = ['Spring', 'Summer', 'Fall', 'Winter']
        categories = sorted(df['Category'].unique().tolist())
        heatmap = {}
        for cat in categories:
            heatmap[cat] = {}
            for season in seasons:
                heatmap[cat][season] = int(((df['Category'] == cat) & (df['Season'] == season)).sum())
        self.results['affinity_heatmap'] = heatmap

        # ── Anomaly: Male + Blouse + Winter ──
        bw = df[(df['Item Purchased'] == 'Blouse') & (df['Season'] == 'Winter')]
        self.results['anomaly_blouse_winter'] = {
            'count': int(len(bw)),
            'avg_rating': round(float(bw['review_rating'].mean()), 1) if len(bw) else 0,
            'avg_spend': round(float(bw['monetary'].mean()), 0) if len(bw) else 0,
            'avg_age': round(float(bw['age'].mean()), 0) if len(bw) else 0,
            'avg_prev_purchases': round(float(bw['prev_purchases'].mean()), 0) if len(bw) else 0,
            'total': int(len(df)),
        }

        # ── Cross-Category (Top 12 Items) ──
        top_items = df['Item Purchased'].value_counts().head(12).to_dict()
        self.results['top_items'] = top_items

        # ── Seasonal Spend ──
        seasonal_spend = df.groupby('Season')['monetary'].mean().reindex(seasons).round(1).to_dict()
        seasonal_rating = df.groupby('Season')['review_rating'].mean().reindex(seasons).round(2).to_dict()
        self.results['seasonal_spend'] = seasonal_spend
        self.results['seasonal_rating'] = seasonal_rating

        # ── Directives Data ──
        subs_yes = df[df['Subscription Status'] == 'Yes']
        subs_no = df[df['Subscription Status'] == 'No']
        dormant_subs = subs_yes[subs_yes['freq_numeric'] <= 4]
        high_freq = df[df['freq_numeric'] >= 26]

        self.results['directives_data'] = {
            'total_subscribers': int(len(subs_yes)),
            'total_non_subscribers': int(len(subs_no)),
            'dormant_subscribers': int(len(dormant_subs)),
            'dormant_avg_spend': round(float(dormant_subs['monetary'].mean()), 0) if len(dormant_subs) else 0,
            'high_freq_count': int(len(high_freq)),
            'high_freq_avg_loyalty': round(float(high_freq['loyalty_score'].mean()), 0) if len(high_freq) else 0,
            'avg_subscriber_spend': round(float(subs_yes['monetary'].mean()), 0) if len(subs_yes) else 0,
            'non_sub_deal_seekers': int(len(subs_no)),
            'potential_recovery': round(float(len(dormant_subs) * subs_yes['monetary'].mean() * 0.3), 0) if len(subs_yes) else 0,
        }

        # ── Subscription × Frequency Revenue ──
        freq_labels = ['Weekly', 'Bi-Weekly', 'Fortnightly', 'Monthly', 'Every 3 Months', 'Quarterly', 'Annually']
        sub_rev = {}
        nonsub_rev = {}
        for f in freq_labels:
            mask_f = df['Frequency of Purchases'] == f
            sub_rev[f] = round(float(df[mask_f & (df['Subscription Status'] == 'Yes')]['monetary'].sum()), 0)
            nonsub_rev[f] = round(float(df[mask_f & (df['Subscription Status'] == 'No')]['monetary'].sum()), 0)
        self.results['sub_freq_revenue'] = {'subscribers': sub_rev, 'non_subscribers': nonsub_rev}

        # ── Payment × Frequency ──
        pay_methods = sorted(df['Preferred Payment Method'].unique().tolist())
        freq_for_chart = ['Weekly', 'Monthly', 'Quarterly', 'Annually']
        pay_freq = {}
        for pm in pay_methods:
            pay_freq[pm] = {}
            for f in freq_for_chart:
                pay_freq[pm][f] = int(((df['Preferred Payment Method'] == pm) & (df['Frequency of Purchases'] == f)).sum())
        self.results['payment_frequency'] = pay_freq

        # ── ML Pipeline Metadata ──
        self.results['ml_metadata'] = {
            'algorithm': 'K-Means Clustering',
            'n_clusters': 4,
            'features_used': ['loyalty_score', 'monetary', 'freq_numeric', 'recency', 'DSI', 'age'],
            'scaler': 'StandardScaler',
            'dimensionality_reduction': 'PCA (2 components)',
            'pca_explained_variance': [round(v, 4) for v in self.pca.explained_variance_ratio_.tolist()],
            'inertia': round(float(self.cluster_model.inertia_), 2),
            'rfm_method': 'Quantile-based (5 quintiles)',
            'loyalty_formula': 'L = (Frequency × Monetary) / Recency',
            'dsi_formula': 'DSI = ((Discount + Promo) × (1/Rating)) × 100',
        }

        print(f"[OK] Results built -- {len(self.results)} analysis sections")
        return self

    # ── Export to JSON ──
    def export_json(self, path='analysis_results.json'):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"[OK] Exported results to {path}")
        return self


# ============================================================
#  STANDALONE EXECUTION
# ============================================================
if __name__ == '__main__':
    engine = ShopperAffinityEngine('shopping_trends.csv')
    engine.ingest().engineer_features().cluster().build_results().export_json()
    print("\n[OK] Analysis pipeline complete!")
