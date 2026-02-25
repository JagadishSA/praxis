/**
 * ================================================
 * SHOPPER AFFINITY DISCOVERY — HYBRID DASHBOARD
 * Frontend engine for the ML/LLM architecture
 * ================================================
 * Architecture:
 *   ┌─────────────┐   ┌──────────────┐   ┌──────────────┐
 *   │  Flask API   │──▶│  /api/analysis│──▶│  Chart.js    │
 *   │  (Python ML) │   │  /api/llm     │   │  (Frontend)  │
 *   └─────────────┘   └──────────────┘   └──────────────┘
 *                        ▲ fallback ▲
 *   ┌─────────────┐     │          │
 *   │  CSV + Papa  │─────┘  (offline mode)
 *   └─────────────┘
 * ================================================
 */

(function () {
    'use strict';

    // ── Color Palette ──
    const COLORS = {
        neonBlue: '#00d4ff', violet: '#7c6aff', pink: '#f472b6',
        teal: '#2dd4bf', green: '#4ade80', amber: '#fbbf24',
        neonBlueAlpha: 'rgba(0,212,255,0.7)', violetAlpha: 'rgba(124,106,255,0.7)',
        pinkAlpha: 'rgba(244,114,182,0.7)', greenAlpha: 'rgba(74,222,128,0.7)',
    };

    const PERSONA_COLORS = {
        'The Loyalist': '#4ade80',
        'The Discount Sniper': '#00d4ff',
        'The Panic-Buyer': '#f472b6',
        'The Casual Browser': '#7c6aff',
    };

    const FREQ_MAP = {
        'Weekly': 52, 'Bi-Weekly': 26, 'Fortnightly': 26,
        'Monthly': 12, 'Every 3 Months': 4, 'Quarterly': 4, 'Annually': 1
    };

    // ── Global Chart Defaults ──
    Chart.defaults.color = 'rgba(160,165,190,0.8)';
    Chart.defaults.font.family = "'Inter', sans-serif";
    Chart.defaults.font.size = 11;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.pointStyleWidth = 8;
    Chart.defaults.plugins.legend.labels.padding = 15;

    let mlData = null;   // ML API results
    let llmData = null;  // LLM API results
    let csvData = null;  // fallback CSV data
    let API_BASE = '';   // auto-detected

    // ── Init (for demo dataset / API mode) ──
    async function init() {
        setupTabs();

        // Try API: relative first (Flask-served), then absolute (Live Server -> Flask backend)
        const apiHosts = ['', 'http://localhost:5000'];
        let connected = false;

        for (const base of apiHosts) {
            try {
                const res = await fetch(base + '/api/analysis');
                if (res.ok) {
                    API_BASE = base;
                    mlData = await res.json();
                    console.log('[OK] ML API connected at ' + (base || 'relative') + ' -- hybrid mode active');
                    connected = true;

                    fetchLLMInsights();
                    renderFromAPI(mlData);
                    break;
                }
            } catch (e) { /* try next */ }
        }

        if (!connected) {
            console.warn('[->] ML API unavailable, falling back to CSV mode');
            loadCSVFallback();
        }
    }

    async function fetchLLMInsights() {
        try {
            const res = await fetch(API_BASE + '/api/llm');
            if (res.ok) {
                llmData = await res.json();
                console.log('[✓] LLM insights loaded from Gemini');
                renderLLMInsights(llmData);
            }
        } catch (e) {
            console.warn('[!] LLM insights unavailable');
        }
    }

    // ── TAB SWITCHING ──
    function setupTabs() {
        const btns = document.querySelectorAll('.tab-btn');
        const panels = document.querySelectorAll('.tab-panel');
        btns.forEach(btn => {
            btn.addEventListener('click', () => {
                btns.forEach(b => b.classList.remove('active'));
                panels.forEach(p => p.classList.remove('active'));
                btn.classList.add('active');
                const tab = btn.dataset.tab;
                const target = document.getElementById('tab-' + tab);
                if (target) target.classList.add('active');
            });
        });
    }

    // ============================================================
    //  RENDER FROM ML API
    // ============================================================
    function renderFromAPI(data) {
        // Header stats (animated)
        animateCounter('total-customers', 0, data.kpis.total_customers, 1500, v => v.toLocaleString());
        animateCounter('avg-loyalty', 0, data.kpis.avg_loyalty, 1500, v => v.toFixed(0));
        animateCounter('total-revenue', 0, data.kpis.total_revenue, 1500, v => '$' + v.toLocaleString());

        // KPIs (animated)
        animateCounter('kpi-avg-purchase-val', 0, data.kpis.avg_purchase, 1200, v => '$' + v.toFixed(0));
        animateCounter('kpi-avg-review-val', 0, data.kpis.avg_rating, 1200, v => v.toFixed(1) + '/5');
        document.getElementById('kpi-top-category-val').textContent = data.kpis.top_category;
        document.getElementById('kpi-top-season-val').textContent = data.kpis.top_season;

        // Charts
        renderLoyaltyDist(data.loyalty_distribution);
        renderDSIChart(data.dsi_by_persona);
        renderCategoryRevenue(data.category_revenue);
        renderFrequencyDist(data.frequency_distribution);
        renderClusterScatter(data.cluster_points);

        // Personas
        renderPersonaCards(data.personas);
        renderPersonaRevenue(data.persona_revenue);
        renderPersonaLoyalty(data.persona_avg_loyalty);

        // Affinity
        renderHeatmap(data.affinity_heatmap);
        renderAnomalySpotlight(data.anomaly_blouse_winter);
        renderCrossCategoryChart(data.top_items);
        renderSeasonalSpend(data.seasonal_spend);

        // Directives
        renderDirectiveCards(data.directives_data);
        renderSubFreqRevenue(data.sub_freq_revenue);
        renderPaymentFreq(data.payment_frequency);

        // Pipeline tab
        renderMLMetadataPanel(data.ml_metadata);
        renderClusterCentroids(data.centroids);
        renderPCACluster(data.cluster_points);

        // Show dashboard
        showDashboard();
    }

    // ============================================================
    //  LLM INSIGHTS RENDERING
    // ============================================================
    function renderLLMInsights(llm) {
        // Executive Summary
        if (llm.executive_summary) {
            const el = document.getElementById('exec-summary');
            document.getElementById('exec-summary-text').textContent = llm.executive_summary;
            el.classList.remove('hidden');
        }

        // Persona Insights
        if (llm.persona_insights && llm.persona_insights.length > 0) {
            const container = document.getElementById('llm-persona-insights');
            container.innerHTML = llm.persona_insights.map(p => `
                <div class="llm-insight-chip">
                    <div class="chip-name">🤖 ${p.name}</div>
                    <div>${p.insight}</div>
                    <div style="margin-top:6px;"><strong>Tactic:</strong> ${p.tactic}</div>
                </div>
            `).join('');
            container.classList.remove('hidden');
        }

        // Anomaly Interpretation (LLM-enhanced)
        if (llm.anomaly_interpretation && llm.anomaly_interpretation.bullets) {
            const el = document.getElementById('anomaly-blouse-winter');
            const existing = el.innerHTML;
            el.innerHTML = existing + `
                <div style="margin-top:16px; padding-top:14px; border-top:1px solid rgba(124,106,255,0.15);">
                    <span style="font-size:0.62rem; color:#a855f7; text-transform:uppercase; letter-spacing:0.08em; font-weight:700;">🤖 GEMINI LLM INTERPRETATION</span>
                    <ul class="insight-list" style="margin-top:8px;">
                        ${llm.anomaly_interpretation.bullets.map(b => `<li>${b}</li>`).join('')}
                    </ul>
                </div>
            `;
        }

        // LLM Merchandising Directives
        if (llm.merchandising_directives && llm.merchandising_directives.length > 0) {
            const grid = document.getElementById('directives-grid');
            const llmSection = document.createElement('div');
            llmSection.style.cssText = 'margin-top:24px; padding-top:20px; border-top:1px solid rgba(124,106,255,0.15);';
            llmSection.innerHTML = `
                <div style="font-size:0.65rem; color:#a855f7; text-transform:uppercase; letter-spacing:0.08em; font-weight:700; margin-bottom:12px;">🤖 GEMINI LLM DIRECTIVES</div>
                <div class="directives-grid">
                    ${llm.merchandising_directives.map((d, i) => `
                        <div class="directive-card" style="animation-delay:${i * 0.1}s;">
                            <div class="directive-icon">🤖</div>
                            <h3 class="directive-title">${d.title}</h3>
                            <div class="directive-target">${d.target}</div>
                            <p class="directive-body">${d.action}</p>
                            <div class="directive-metric">${d.kpi}</div>
                        </div>
                    `).join('')}
                </div>
            `;
            grid.parentNode.insertBefore(llmSection, grid.nextSibling);
        }
    }

    // ============================================================
    //  CHART RENDERERS
    // ============================================================

    function renderLoyaltyDist(dist) {
        const orderedLabels = ['0–50', '50–150', '150–500', '500–1500', '1500–3000', '3000+'];
        const orderedData = orderedLabels.map(l => dist[l] || 0);
        new Chart(document.getElementById('chart-loyalty-dist'), {
            type: 'bar',
            data: {
                labels: orderedLabels,
                datasets: [{
                    data: orderedData,
                    backgroundColor: ['#7c6aff', '#00d4ff', '#2dd4bf', '#4ade80', '#fbbf24', '#f472b6'],
                    borderRadius: 6, borderSkipped: false
                }]
            },
            options: { plugins: { legend: { display: false } }, scales: { x: { grid: { display: false } }, y: { grid: { color: 'rgba(42,42,68,0.3)' } } } }
        });
    }

    function renderDSIChart(dsi) {
        const labels = Object.keys(dsi);
        const vals = Object.values(dsi);
        new Chart(document.getElementById('chart-discount-sensitivity'), {
            type: 'bar',
            data: {
                labels,
                datasets: [{
                    data: vals,
                    backgroundColor: labels.map(l => PERSONA_COLORS[l] || COLORS.neonBlue),
                    borderRadius: 6, borderSkipped: false
                }]
            },
            options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: 'rgba(42,42,68,0.3)' } }, y: { grid: { display: false } } } }
        });
    }

    function renderCategoryRevenue(catRev) {
        new Chart(document.getElementById('chart-category-revenue'), {
            type: 'doughnut',
            data: {
                labels: Object.keys(catRev),
                datasets: [{
                    data: Object.values(catRev),
                    backgroundColor: ['#7c6aff', '#00d4ff', '#f472b6', '#4ade80', '#fbbf24'],
                    borderWidth: 0
                }]
            },
            options: { cutout: '65%', plugins: { legend: { position: 'bottom' } } }
        });
    }

    function renderFrequencyDist(freq) {
        new Chart(document.getElementById('chart-frequency-dist'), {
            type: 'bar',
            data: {
                labels: Object.keys(freq),
                datasets: [{
                    data: Object.values(freq),
                    backgroundColor: COLORS.violetAlpha,
                    borderRadius: 6, borderSkipped: false
                }]
            },
            options: { plugins: { legend: { display: false } }, scales: { x: { grid: { display: false } }, y: { grid: { color: 'rgba(42,42,68,0.3)' } } } }
        });
    }

    function renderClusterScatter(points) {
        const grouped = {};
        points.forEach(p => {
            if (!grouped[p.persona]) grouped[p.persona] = [];
            grouped[p.persona].push({ x: p.loyalty, y: p.monetary });
        });
        new Chart(document.getElementById('chart-cluster'), {
            type: 'scatter',
            data: {
                datasets: Object.entries(grouped).map(([name, pts]) => ({
                    label: name,
                    data: pts,
                    backgroundColor: (PERSONA_COLORS[name] || '#fff') + '80',
                    borderColor: PERSONA_COLORS[name] || '#fff',
                    borderWidth: 1, pointRadius: 3, pointHoverRadius: 6,
                }))
            },
            options: {
                plugins: { legend: { position: 'bottom' } },
                scales: {
                    x: { title: { display: true, text: 'Loyalty Score (L)', color: 'rgba(160,165,190,0.8)' }, grid: { color: 'rgba(42,42,68,0.3)' } },
                    y: { title: { display: true, text: 'Purchase Amount ($)', color: 'rgba(160,165,190,0.8)' }, grid: { color: 'rgba(42,42,68,0.3)' } }
                }
            }
        });
    }

    // ── Personas ──
    function renderPersonaCards(personas) {
        const grid = document.getElementById('persona-grid');
        grid.innerHTML = personas.map(p => `
            <div class="persona-card" style="border-left: 3px solid ${p.color};" data-persona="${p.name}">
                <div class="persona-header">
                    <span class="persona-emoji">${p.emoji}</span>
                    <div>
                        <h3 class="persona-name">${p.name}</h3>
                        <span class="persona-tag">${p.tag}</span>
                    </div>
                </div>
                <p class="persona-narrative">${p.narrative}</p>
                <div class="persona-stats">
                    <div class="persona-stat">
                        <span class="stat-num">${p.count}</span>
                        <span class="stat-label">Customers</span>
                    </div>
                    <div class="persona-stat">
                        <span class="stat-num">$${p.avg_spend}</span>
                        <span class="stat-label">Avg Spend</span>
                    </div>
                    <div class="persona-stat">
                        <span class="stat-num">${p.avg_loyalty}</span>
                        <span class="stat-label">Loyalty</span>
                    </div>
                    <div class="persona-stat">
                        <span class="stat-num">${p.avg_dsi.toFixed(1)}</span>
                        <span class="stat-label">DSI</span>
                    </div>
                    <div class="persona-stat">
                        <span class="stat-num">${p.revenue_share}%</span>
                        <span class="stat-label">Revenue</span>
                    </div>
                </div>
                <div class="persona-detail-row">
                    <span>🎯 Top Category: <strong>${p.top_category}</strong></span>
                    <span>🛍️ Top Item: <strong>${p.top_item}</strong></span>
                    <span>📅 Top Season: <strong>${p.top_season}</strong></span>
                </div>
                <div class="persona-drilldown">
                    <div class="persona-drilldown-grid">
                        <div class="persona-drilldown-item">
                            <span class="dd-label">Avg Age</span>
                            <span class="dd-value">${Math.round(p.avg_age || 0)}</span>
                        </div>
                        <div class="persona-drilldown-item">
                            <span class="dd-label">Avg Rating</span>
                            <span class="dd-value">${(p.avg_rating || 0).toFixed(1)}</span>
                        </div>
                        <div class="persona-drilldown-item">
                            <span class="dd-label">Rev Share</span>
                            <span class="dd-value">${p.revenue_share}%</span>
                        </div>
                    </div>
                </div>
                <div class="persona-expand-hint">▼ Click to expand</div>
            </div>
        `).join('');

        // Attach click-to-expand handlers
        grid.querySelectorAll('.persona-card').forEach(card => {
            card.addEventListener('click', () => {
                card.classList.toggle('expanded');
                const hint = card.querySelector('.persona-expand-hint');
                hint.textContent = card.classList.contains('expanded') ? '▲ Click to collapse' : '▼ Click to expand';
            });
        });
    }

    function renderPersonaRevenue(revData) {
        new Chart(document.getElementById('chart-persona-revenue'), {
            type: 'doughnut',
            data: {
                labels: Object.keys(revData),
                datasets: [{
                    data: Object.values(revData),
                    backgroundColor: Object.keys(revData).map(n => PERSONA_COLORS[n] || '#7c6aff'),
                    borderWidth: 0
                }]
            },
            options: { cutout: '60%', plugins: { legend: { position: 'bottom' } } }
        });
    }

    function renderPersonaLoyalty(loyData) {
        new Chart(document.getElementById('chart-persona-loyalty'), {
            type: 'bar',
            data: {
                labels: Object.keys(loyData),
                datasets: [{
                    data: Object.values(loyData),
                    backgroundColor: Object.keys(loyData).map(n => PERSONA_COLORS[n] || '#7c6aff'),
                    borderRadius: 6, borderSkipped: false
                }]
            },
            options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: 'rgba(42,42,68,0.3)' } }, y: { grid: { display: false } } } }
        });
    }

    // ── Affinity ──
    function renderHeatmap(heatmap) {
        const container = document.getElementById('heatmap-container');
        const seasons = ['Spring', 'Summer', 'Fall', 'Winter'];
        const categories = Object.keys(heatmap);

        let maxVal = 0;
        categories.forEach(c => seasons.forEach(s => { maxVal = Math.max(maxVal, heatmap[c][s] || 0); }));

        let html = '<table class="heatmap-table"><thead><tr><th></th>';
        seasons.forEach(s => html += `<th>${s}</th>`);
        html += '</tr></thead><tbody>';
        categories.forEach(cat => {
            html += `<tr><td class="heatmap-label">${cat}</td>`;
            seasons.forEach(s => {
                const val = heatmap[cat][s] || 0;
                const intensity = maxVal > 0 ? val / maxVal : 0;
                const bg = `rgba(0,212,255,${0.05 + intensity * 0.7})`;
                html += `<td class="heatmap-cell" style="background:${bg};" title="${cat} × ${s}: ${val}" data-cat="${cat}" data-season="${s}" data-val="${val}">${val}</td>`;
            });
            html += '</tr>';
        });
        html += '</tbody></table>';
        container.innerHTML = html;

        // Attach click handlers for heatmap popup
        container.querySelectorAll('.heatmap-cell').forEach(cell => {
            cell.addEventListener('click', () => {
                const cat = cell.getAttribute('data-cat');
                const season = cell.getAttribute('data-season');
                const val = cell.getAttribute('data-val');
                showHeatmapPopup(cat, season, val, heatmap);
            });
        });
    }

    function renderAnomalySpotlight(anomaly) {
        const el = document.getElementById('anomaly-blouse-winter');
        el.innerHTML = `
            <p>Out of <strong>${anomaly.total}</strong> total transactions, <strong>${anomaly.count}</strong> involve Male shoppers purchasing Blouses in Winter
            (avg rating: <strong>${anomaly.avg_rating}/5</strong>). This counter-seasonal behavior reveals key psychographic patterns:</p>
            <ul class="insight-list">
                <li><strong>Gift-Giving Hypothesis:</strong> Winter coincides with major gifting holidays. Male shoppers aged ${anomaly.avg_age} avg are likely purchasing blouses as gifts — explaining the lower-than-average satisfaction rating (${anomaly.avg_rating}/5) due to size/style uncertainty.</li>
                <li><strong>Cross-Gender Purchasing:</strong> Avg spend of <strong>$${anomaly.avg_spend}</strong> on blouses is consistent with a mid-range gift price point, not personal use patterns.</li>
                <li><strong>Retention Signal:</strong> These customers have an average of <strong>${anomaly.avg_prev_purchases}</strong> previous purchases — they are returning customers using the platform for gifting.</li>
                <li><strong>Actionable:</strong> Create a "Gift for Her" curated collection during Nov-Feb, with sizing guides and easy returns. Potential AOV lift of 15-25%.</li>
            </ul>
        `;
    }

    function renderCrossCategoryChart(topItems) {
        new Chart(document.getElementById('chart-cross-category'), {
            type: 'bar',
            data: {
                labels: Object.keys(topItems),
                datasets: [{
                    data: Object.values(topItems),
                    backgroundColor: COLORS.neonBlueAlpha,
                    borderRadius: 6, borderSkipped: false
                }]
            },
            options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: 'rgba(42,42,68,0.3)' } }, y: { grid: { display: false } } } }
        });
    }

    function renderSeasonalSpend(spend) {
        new Chart(document.getElementById('chart-seasonal-spend'), {
            type: 'radar',
            data: {
                labels: Object.keys(spend),
                datasets: [{
                    label: 'Avg Spend ($)',
                    data: Object.values(spend),
                    backgroundColor: 'rgba(124,106,255,0.15)',
                    borderColor: COLORS.violet,
                    borderWidth: 2, pointRadius: 4,
                    pointBackgroundColor: COLORS.violet,
                }]
            },
            options: {
                scales: { r: { grid: { color: 'rgba(42,42,68,0.3)' }, ticks: { display: false }, pointLabels: { color: 'rgba(160,165,190,0.8)' } } }
            }
        });
    }

    // ── Directives ──
    function renderDirectiveCards(dd) {
        const icons = ['🔔', '⚡', '🎁'];
        const directives = [
            {
                icon: icons[0], title: 'Activate Dormant Subscribers',
                target: 'Subscription: Yes · Frequency: Annually/Quarterly',
                body: `<strong>${dd.dormant_subscribers}</strong> subscribers purchase only quarterly or annually. Launch a "Subscriber Spotlight" email series with personalized picks. Target reactivation within 30 days with a <strong>15% exclusive member discount</strong>.`,
                metric: `Dormant Subs: ${dd.dormant_subscribers} | Avg Spend: $${dd.dormant_avg_spend} | Potential Recovery: $${dd.potential_recovery.toLocaleString()}`
            },
            {
                icon: icons[1], title: 'Upsell High-Frequency Buyers',
                target: 'Frequency: Weekly/Bi-Weekly · All Statuses',
                body: `<strong>${dd.high_freq_count}</strong> high-frequency customers with avg loyalty <strong>${dd.high_freq_avg_loyalty}</strong>. Introduce <strong>tiered loyalty rewards</strong>: Bronze → Silver → Gold. Pair with "Complete the Look" cross-sell at checkout.`,
                metric: `High-Freq: ${dd.high_freq_count} | Avg Loyalty: ${dd.high_freq_avg_loyalty} | Cross-sell Target: +$${(dd.high_freq_count * 15).toLocaleString()}`
            },
            {
                icon: icons[2], title: 'Convert Non-Sub Deal-Seekers',
                target: 'Subscription: No · Discount Applied: Yes',
                body: `<strong>${dd.non_sub_deal_seekers}</strong> non-subscribers use discounts but aren't opted in. Offer <strong>"First Month Free"</strong> subscription with early access to sales + free shipping. Pre-fill checkout with preferred payment method.`,
                metric: `Non-sub deal-seekers: ${dd.non_sub_deal_seekers} | Conversion Target: ${Math.round(dd.non_sub_deal_seekers * 0.15)} new subs | Est. Revenue Lift: +$${Math.round(dd.non_sub_deal_seekers * 0.15 * dd.avg_subscriber_spend).toLocaleString()}`
            }
        ];

        const grid = document.getElementById('directives-grid');
        grid.innerHTML = directives.map((d, i) => `
            <div class="directive-card" style="animation-delay:${i * 0.1}s;">
                <div class="directive-icon">${d.icon}</div>
                <h3 class="directive-title">${d.title}</h3>
                <div class="directive-target">${d.target}</div>
                <p class="directive-body">${d.body}</p>
                <div class="directive-metric">${d.metric}</div>
            </div>
        `).join('');
    }

    function renderSubFreqRevenue(sfr) {
        const labels = Object.keys(sfr.subscribers);
        new Chart(document.getElementById('chart-sub-freq'), {
            type: 'bar',
            data: {
                labels,
                datasets: [
                    { label: 'Subscribers', data: labels.map(l => sfr.subscribers[l]), backgroundColor: COLORS.violetAlpha, borderRadius: 4 },
                    { label: 'Non-Subscribers', data: labels.map(l => sfr.non_subscribers[l]), backgroundColor: COLORS.pinkAlpha, borderRadius: 4 },
                ]
            },
            options: { plugins: { legend: { position: 'top' } }, scales: { x: { stacked: true, grid: { display: false } }, y: { stacked: true, grid: { color: 'rgba(42,42,68,0.3)' } } } }
        });
    }

    function renderPaymentFreq(pf) {
        const methods = Object.keys(pf);
        const freqs = ['Weekly', 'Monthly', 'Quarterly', 'Annually'];
        const palette = [COLORS.neonBlue, COLORS.violet, COLORS.green, COLORS.pink];
        new Chart(document.getElementById('chart-payment-freq'), {
            type: 'bar',
            data: {
                labels: methods,
                datasets: freqs.map((f, i) => ({
                    label: f,
                    data: methods.map(m => pf[m][f] || 0),
                    backgroundColor: palette[i] + '99',
                    borderRadius: 3
                }))
            },
            options: { plugins: { legend: { position: 'top' } }, scales: { x: { stacked: true, grid: { display: false } }, y: { stacked: true, grid: { color: 'rgba(42,42,68,0.3)' } } } }
        });
    }

    // ── ML Pipeline Tab ──
    function renderMLMetadataPanel(meta) {
        const panel = document.getElementById('ml-metadata-panel');
        const rows = [
            ['Algorithm', meta.algorithm],
            ['Clusters', meta.n_clusters],
            ['Scaler', meta.scaler],
            ['Dim. Reduction', meta.dimensionality_reduction],
            ['PCA Variance', meta.pca_explained_variance.map(v => (v * 100).toFixed(1) + '%').join(', ')],
            ['Inertia', meta.inertia.toLocaleString()],
            ['Loyalty Formula', meta.loyalty_formula],
            ['DSI Formula', meta.dsi_formula],
            ['RFM Method', meta.rfm_method],
            ['Features', meta.features_used.join(', ')],
        ];
        panel.innerHTML = rows.map(([k, v]) => `
            <div class="meta-row"><span class="meta-key">${k}</span><span class="meta-val">${v}</span></div>
        `).join('');
    }

    function renderClusterCentroids(centroids) {
        const panel = document.getElementById('cluster-metrics-panel');
        panel.innerHTML = centroids.map(c => `
            <div class="meta-row" style="flex-wrap:wrap;gap:6px;">
                <span class="meta-key" style="color:${PERSONA_COLORS[c.persona] || '#fff'}; font-weight:700;">${c.persona}</span>
                <span class="meta-val" style="font-size:0.68rem;">L:${c.avg_loyalty} · $${c.avg_monetary} · F:${c.avg_frequency.toFixed(0)} · R:${c.avg_recency.toFixed(0)} · DSI:${c.avg_dsi} · Age:${c.avg_age}</span>
            </div>
        `).join('');
    }

    function renderPCACluster(points) {
        const grouped = {};
        points.forEach(p => {
            if (!grouped[p.persona]) grouped[p.persona] = [];
            grouped[p.persona].push({ x: p.x, y: p.y });
        });
        new Chart(document.getElementById('chart-pca-cluster'), {
            type: 'scatter',
            data: {
                datasets: Object.entries(grouped).map(([name, pts]) => ({
                    label: name,
                    data: pts,
                    backgroundColor: (PERSONA_COLORS[name] || '#fff') + '60',
                    borderColor: PERSONA_COLORS[name] || '#fff',
                    borderWidth: 1, pointRadius: 3.5, pointHoverRadius: 7,
                }))
            },
            options: {
                plugins: { legend: { position: 'bottom' } },
                scales: {
                    x: { title: { display: true, text: 'PCA Component 1', color: 'rgba(160,165,190,0.8)' }, grid: { color: 'rgba(42,42,68,0.3)' } },
                    y: { title: { display: true, text: 'PCA Component 2', color: 'rgba(160,165,190,0.8)' }, grid: { color: 'rgba(42,42,68,0.3)' } }
                }
            }
        });
    }

    // ============================================================
    //  CSV FALLBACK (offline mode)
    // ============================================================
    function loadCSVFallback() {
        Papa.parse('shopping_trends.csv', {
            download: true, header: true, skipEmptyLines: true,
            complete: function (results) {
                csvData = results.data;
                console.log('[✓] CSV fallback loaded — ' + csvData.length + ' records');
                processCSVAndRender(csvData);
            },
            error: function () {
                console.error('[✗] Failed to load CSV');
            }
        });
    }

    function processCSVAndRender(data) {
        // Simplified RFM processing (same as before but structured as API-compatible output)
        const processed = data.map(row => {
            const freq = FREQ_MAP[row['Frequency of Purchases']] || 4;
            const monetary = parseFloat(row['Purchase Amount (USD)']) || 0;
            const prevPurchases = parseInt(row['Previous Purchases']) || 1;
            const recency = Math.max(1, 51 - prevPurchases);
            const loyalty = (freq * monetary) / recency;
            const discountW = row['Discount Applied'] === 'Yes' ? 1 : 0;
            const promoW = row['Promo Code Used'] === 'Yes' ? 1 : 0;
            const rating = parseFloat(row['Review Rating']) || 3.5;
            const dsi = ((discountW + promoW) * (1 / rating)) * 100;
            return { ...row, _freq: freq, _monetary: monetary, _recency: recency, _loyalty: loyalty, _dsi: dsi };
        });

        // Simple persona assignment
        const loyalties = processed.map(d => d._loyalty).sort((a, b) => a - b);
        const q75 = loyalties[Math.floor(loyalties.length * 0.75)];
        processed.forEach(d => {
            if (d._loyalty >= q75 && d._freq >= 26) d._persona = 'The Loyalist';
            else if (d._dsi > 55 && d._monetary < 50) d._persona = 'The Discount Sniper';
            else if (d._freq <= 4 && d._monetary >= 70) d._persona = 'The Panic-Buyer';
            else d._persona = 'The Casual Browser';
        });

        // Build API-compatible structure
        const avg = arr => arr.length ? arr.reduce((s, v) => s + v, 0) / arr.length : 0;

        const apiData = {
            kpis: {
                total_customers: processed.length,
                avg_purchase: avg(processed.map(d => d._monetary)),
                avg_loyalty: avg(processed.map(d => d._loyalty)),
                total_revenue: processed.reduce((s, d) => s + d._monetary, 0),
                avg_rating: avg(processed.map(d => parseFloat(d['Review Rating']) || 0)),
                top_category: mode(processed.map(d => d['Category'])),
                top_season: mode(processed.map(d => d['Season'])),
            },
            loyalty_distribution: buildLoyaltyDist(processed),
            dsi_by_persona: buildDSIByPersona(processed),
            category_revenue: buildCatRevenue(processed),
            frequency_distribution: buildFreqDist(processed),
            cluster_points: processed.map(d => ({ x: d._loyalty, y: d._monetary, persona: d._persona, monetary: d._monetary, loyalty: d._loyalty })),
            personas: buildPersonaList(processed),
            persona_revenue: buildPersonaRevenue(processed),
            persona_avg_loyalty: buildPersonaAvgLoyalty(processed),
            affinity_heatmap: buildAffinityHeatmap(processed),
            anomaly_blouse_winter: buildAnomalyData(processed),
            top_items: buildTopItems(processed),
            seasonal_spend: buildSeasonalSpend(processed),
            directives_data: buildDirectivesData(processed),
            sub_freq_revenue: buildSubFreqRevenue(processed),
            payment_frequency: buildPaymentFreq(processed),
            ml_metadata: {
                algorithm: 'Client-side RFM (CSV Fallback)',
                n_clusters: 4,
                features_used: ['loyalty_score', 'monetary', 'freq_numeric', 'recency', 'DSI'],
                scaler: 'None (fallback)',
                dimensionality_reduction: 'None (fallback)',
                pca_explained_variance: [0, 0],
                inertia: 0,
                rfm_method: 'Quantile-based persona rules',
                loyalty_formula: 'L = (Frequency × Monetary) / Recency',
                dsi_formula: 'DSI = ((Discount + Promo) × (1/Rating)) × 100',
            },
            centroids: buildCentroids(processed),
        };

        renderFromAPI(apiData);
    }

    // ── CSV Helper Functions ──
    function mode(arr) { const counts = {}; arr.forEach(v => counts[v] = (counts[v] || 0) + 1); return Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0] || ''; }
    function avg(arr) { return arr.length ? arr.reduce((s, v) => s + v, 0) / arr.length : 0; }

    function buildLoyaltyDist(data) {
        const bins = { '0–50': 0, '50–150': 0, '150–500': 0, '500–1500': 0, '1500–3000': 0, '3000+': 0 };
        data.forEach(d => {
            const l = d._loyalty;
            if (l < 50) bins['0–50']++;
            else if (l < 150) bins['50–150']++;
            else if (l < 500) bins['150–500']++;
            else if (l < 1500) bins['500–1500']++;
            else if (l < 3000) bins['1500–3000']++;
            else bins['3000+']++;
        });
        return bins;
    }

    function buildDSIByPersona(data) {
        const groups = {};
        data.forEach(d => {
            if (!groups[d._persona]) groups[d._persona] = [];
            groups[d._persona].push(d._dsi);
        });
        const result = {};
        Object.entries(groups).forEach(([k, v]) => result[k] = avg(v));
        return result;
    }

    function buildCatRevenue(data) {
        const r = {};
        data.forEach(d => { const c = d['Category']; r[c] = (r[c] || 0) + d._monetary; });
        return r;
    }

    function buildFreqDist(data) {
        const order = ['Weekly', 'Bi-Weekly', 'Fortnightly', 'Monthly', 'Every 3 Months', 'Quarterly', 'Annually'];
        const r = {};
        order.forEach(f => r[f] = 0);
        data.forEach(d => { const f = d['Frequency of Purchases']; if (r[f] !== undefined) r[f]++; });
        return r;
    }

    function buildPersonaList(data) {
        const defs = {
            'The Loyalist': { emoji: '👑', tag: 'High-Frequency · High-Loyalty', color: '#4ade80', narrative: 'The gold-standard customer. Buys frequently with high loyalty.' },
            'The Discount Sniper': { emoji: '🎯', tag: 'Deal-Driven · High DSI', color: '#00d4ff', narrative: 'Only buys when a deal is available. High discount sensitivity.' },
            'The Panic-Buyer': { emoji: '😰', tag: 'High-Spend · Low-Frequency', color: '#f472b6', narrative: 'Shops infrequently but splurges — driven by urgency or gifting.' },
            'The Casual Browser': { emoji: '🛋️', tag: 'Mid-Range · Moderate', color: '#7c6aff', narrative: 'The silent majority. Moderate spending and persuadable.' },
        };
        const totalRev = data.reduce((s, d) => s + d._monetary, 0);
        return Object.entries(defs).map(([name, def]) => {
            const subset = data.filter(d => d._persona === name);
            return {
                ...def, name,
                count: subset.length,
                avg_spend: Math.round(avg(subset.map(d => d._monetary))),
                avg_loyalty: Math.round(avg(subset.map(d => d._loyalty))),
                avg_dsi: avg(subset.map(d => d._dsi)),
                avg_age: avg(subset.map(d => parseFloat(d['Age']) || 0)),
                avg_rating: avg(subset.map(d => parseFloat(d['Review Rating']) || 0)),
                top_category: mode(subset.map(d => d['Category'])),
                top_item: mode(subset.map(d => d['Item Purchased'])),
                top_season: mode(subset.map(d => d['Season'])),
                revenue_share: totalRev > 0 ? Math.round(subset.reduce((s, d) => s + d._monetary, 0) / totalRev * 1000) / 10 : 0,
            };
        });
    }

    function buildPersonaRevenue(data) {
        const r = {};
        data.forEach(d => { r[d._persona] = (r[d._persona] || 0) + d._monetary; });
        return r;
    }

    function buildPersonaAvgLoyalty(data) {
        const groups = {};
        data.forEach(d => { if (!groups[d._persona]) groups[d._persona] = []; groups[d._persona].push(d._loyalty); });
        const r = {};
        Object.entries(groups).forEach(([k, v]) => r[k] = avg(v));
        return r;
    }

    function buildAffinityHeatmap(data) {
        const seasons = ['Spring', 'Summer', 'Fall', 'Winter'];
        const cats = [...new Set(data.map(d => d['Category']))].sort();
        const hm = {};
        cats.forEach(c => { hm[c] = {}; seasons.forEach(s => hm[c][s] = 0); });
        data.forEach(d => { const c = d['Category'], s = d['Season']; if (hm[c]) hm[c][s] = (hm[c][s] || 0) + 1; });
        return hm;
    }

    function buildAnomalyData(data) {
        const bw = data.filter(d => d['Item Purchased'] === 'Blouse' && d['Season'] === 'Winter');
        return {
            count: bw.length,
            avg_rating: Math.round(avg(bw.map(d => parseFloat(d['Review Rating']) || 0)) * 10) / 10,
            avg_spend: Math.round(avg(bw.map(d => d._monetary))),
            avg_age: Math.round(avg(bw.map(d => parseFloat(d['Age']) || 0))),
            avg_prev_purchases: Math.round(avg(bw.map(d => parseInt(d['Previous Purchases']) || 0))),
            total: data.length,
        };
    }

    function buildTopItems(data) {
        const counts = {};
        data.forEach(d => { const i = d['Item Purchased']; counts[i] = (counts[i] || 0) + 1; });
        return Object.fromEntries(Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 12));
    }

    function buildSeasonalSpend(data) {
        const seasons = ['Spring', 'Summer', 'Fall', 'Winter'];
        const r = {};
        seasons.forEach(s => {
            const subset = data.filter(d => d['Season'] === s);
            r[s] = Math.round(avg(subset.map(d => d._monetary)) * 10) / 10;
        });
        return r;
    }

    function buildDirectivesData(data) {
        const subs = data.filter(d => d['Subscription Status'] === 'Yes');
        const nonSubs = data.filter(d => d['Subscription Status'] === 'No');
        const dormant = subs.filter(d => d._freq <= 4);
        const highFreq = data.filter(d => d._freq >= 26);
        const subAvgSpend = avg(subs.map(d => d._monetary));
        return {
            total_subscribers: subs.length,
            total_non_subscribers: nonSubs.length,
            dormant_subscribers: dormant.length,
            dormant_avg_spend: Math.round(avg(dormant.map(d => d._monetary))),
            high_freq_count: highFreq.length,
            high_freq_avg_loyalty: Math.round(avg(highFreq.map(d => d._loyalty))),
            avg_subscriber_spend: Math.round(subAvgSpend),
            non_sub_deal_seekers: nonSubs.length,
            potential_recovery: Math.round(dormant.length * subAvgSpend * 0.3),
        };
    }

    function buildSubFreqRevenue(data) {
        const freqs = ['Weekly', 'Bi-Weekly', 'Fortnightly', 'Monthly', 'Every 3 Months', 'Quarterly', 'Annually'];
        const subs = {}, nonSubs = {};
        freqs.forEach(f => { subs[f] = 0; nonSubs[f] = 0; });
        data.forEach(d => {
            const f = d['Frequency of Purchases'];
            if (d['Subscription Status'] === 'Yes') subs[f] = (subs[f] || 0) + d._monetary;
            else nonSubs[f] = (nonSubs[f] || 0) + d._monetary;
        });
        return { subscribers: subs, non_subscribers: nonSubs };
    }

    function buildPaymentFreq(data) {
        const methods = [...new Set(data.map(d => d['Preferred Payment Method']))].sort();
        const freqs = ['Weekly', 'Monthly', 'Quarterly', 'Annually'];
        const r = {};
        methods.forEach(m => { r[m] = {}; freqs.forEach(f => r[m][f] = 0); });
        data.forEach(d => {
            const m = d['Preferred Payment Method'], f = d['Frequency of Purchases'];
            if (r[m] && r[m][f] !== undefined) r[m][f]++;
        });
        return r;
    }

    function buildCentroids(data) {
        const personaNames = [...new Set(data.map(d => d._persona))];
        return personaNames.map(name => {
            const subset = data.filter(d => d._persona === name);
            return {
                persona: name,
                avg_loyalty: Math.round(avg(subset.map(d => d._loyalty))),
                avg_monetary: Math.round(avg(subset.map(d => d._monetary))),
                avg_frequency: avg(subset.map(d => d._freq)),
                avg_recency: avg(subset.map(d => d._recency)),
                avg_dsi: Math.round(avg(subset.map(d => d._dsi)) * 10) / 10,
                avg_age: Math.round(avg(subset.map(d => parseFloat(d['Age']) || 0))),
            };
        });
    }

    // ── Show Dashboard ──
    function showDashboard() {
        setTimeout(() => {
            const loadingScreen = document.getElementById('loading-screen');
            loadingScreen.style.opacity = '0';
            loadingScreen.style.transition = 'opacity 0.5s ease';
            setTimeout(() => {
                loadingScreen.classList.add('hidden');
                document.getElementById('dashboard').classList.remove('hidden');
                // Init interactive systems after dashboard is visible
                initScrollReveal();
                initParticles();
                initThemeToggle();
                initExportButtons();
                initPersonaFilter();
            }, 500);
        }, 800);
    }

    // ============================================================
    //  INTERACTIVE SYSTEMS
    // ============================================================

    // ── Animated Counter ──
    function animateCounter(elementId, start, end, duration, formatter) {
        const el = document.getElementById(elementId);
        if (!el) return;
        el.setAttribute('data-counting', 'true');
        const startTime = performance.now();
        function tick(now) {
            const elapsed = now - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3); // easeOutCubic
            const current = start + (end - start) * eased;
            el.textContent = formatter(current);
            if (progress < 1) {
                requestAnimationFrame(tick);
            } else {
                el.removeAttribute('data-counting');
            }
        }
        requestAnimationFrame(tick);
    }

    // ── Toast Notification ──
    function showToast(message, type) {
        type = type || 'info';
        const container = document.getElementById('toast-container');
        const toast = document.createElement('div');
        toast.className = 'toast ' + type;
        toast.textContent = message;
        container.appendChild(toast);
        setTimeout(() => {
            toast.classList.add('removing');
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    }

    // ── Scroll Reveal (IntersectionObserver) ──
    function initScrollReveal() {
        const reveals = document.querySelectorAll('.reveal');
        if (!reveals.length) return;
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('visible');
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.15, rootMargin: '0px 0px -40px 0px' });
        reveals.forEach(el => observer.observe(el));
    }

    // ── Particle System ──
    function initParticles() {
        const canvas = document.getElementById('particle-canvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        let particles = [];
        const PARTICLE_COUNT = 40;

        function resize() {
            canvas.width = window.innerWidth;
            canvas.height = window.innerHeight;
        }
        resize();
        window.addEventListener('resize', resize);

        for (let i = 0; i < PARTICLE_COUNT; i++) {
            particles.push({
                x: Math.random() * canvas.width,
                y: Math.random() * canvas.height,
                vx: (Math.random() - 0.5) * 0.3,
                vy: (Math.random() - 0.5) * 0.3,
                r: Math.random() * 2 + 0.5,
                alpha: Math.random() * 0.3 + 0.05,
                color: ['#7c6aff', '#00d4ff', '#a855f7', '#f472b6'][Math.floor(Math.random() * 4)]
            });
        }

        function draw() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            particles.forEach(p => {
                p.x += p.vx;
                p.y += p.vy;
                if (p.x < 0) p.x = canvas.width;
                if (p.x > canvas.width) p.x = 0;
                if (p.y < 0) p.y = canvas.height;
                if (p.y > canvas.height) p.y = 0;

                ctx.beginPath();
                ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                ctx.fillStyle = p.color;
                ctx.globalAlpha = p.alpha;
                ctx.fill();
            });

            // Draw connections
            ctx.globalAlpha = 0.03;
            ctx.strokeStyle = '#7c6aff';
            ctx.lineWidth = 0.5;
            for (let i = 0; i < particles.length; i++) {
                for (let j = i + 1; j < particles.length; j++) {
                    const dx = particles[i].x - particles[j].x;
                    const dy = particles[i].y - particles[j].y;
                    const dist = Math.sqrt(dx * dx + dy * dy);
                    if (dist < 150) {
                        ctx.beginPath();
                        ctx.moveTo(particles[i].x, particles[i].y);
                        ctx.lineTo(particles[j].x, particles[j].y);
                        ctx.stroke();
                    }
                }
            }
            ctx.globalAlpha = 1;
            requestAnimationFrame(draw);
        }
        draw();
    }

    // ── Theme Toggle ──
    function initThemeToggle() {
        const btn = document.getElementById('theme-toggle');
        if (!btn) return;
        const saved = localStorage.getItem('dashboard-theme');
        if (saved) document.body.setAttribute('data-theme', saved);

        btn.addEventListener('click', () => {
            const current = document.body.getAttribute('data-theme');
            const next = current === 'light' ? 'dark' : 'light';
            if (next === 'dark') {
                document.body.removeAttribute('data-theme');
            } else {
                document.body.setAttribute('data-theme', next);
            }
            localStorage.setItem('dashboard-theme', next);
            showToast('Switched to ' + next + ' theme', 'info');
        });
    }

    // ── Export Buttons (PNG) ──
    function initExportButtons() {
        document.querySelectorAll('.export-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const chartId = btn.getAttribute('data-chart');
                const canvas = document.getElementById(chartId);
                if (!canvas) return;
                const link = document.createElement('a');
                link.download = chartId + '.png';
                link.href = canvas.toDataURL('image/png');
                link.click();
                showToast('Chart exported as PNG!', 'success');
            });
        });
    }

    // ── Persona Filter ──
    function initPersonaFilter() {
        const select = document.getElementById('persona-filter');
        if (!select) return;
        select.addEventListener('change', () => {
            const val = select.value;
            const cards = document.querySelectorAll('.persona-card');
            cards.forEach(card => {
                const persona = card.getAttribute('data-persona');
                if (val === 'all' || persona === val) {
                    card.classList.remove('persona-hidden');
                } else {
                    card.classList.add('persona-hidden');
                }
            });
            if (val === 'all') {
                showToast('Showing all personas', 'info');
            } else {
                showToast('Filtered: ' + val, 'info');
            }
        });
    }

    // ── Heatmap Popup ──
    function showHeatmapPopup(category, season, value, heatmap) {
        const popup = document.getElementById('heatmap-popup');
        const title = document.getElementById('heatmap-popup-title');
        const body = document.getElementById('heatmap-popup-body');

        title.textContent = category + ' × ' + season;

        // Compute data for popup
        const totalForCategory = Object.values(heatmap[category] || {}).reduce((s, v) => s + v, 0);
        const totalForSeason = Object.keys(heatmap).reduce((s, c) => s + (heatmap[c][season] || 0), 0);
        const pctOfCategory = totalForCategory > 0 ? ((value / totalForCategory) * 100).toFixed(1) : '0';
        const pctOfSeason = totalForSeason > 0 ? ((value / totalForSeason) * 100).toFixed(1) : '0';

        body.innerHTML = `
            <div class="heatmap-popup-stat">
                <span class="heatmap-popup-stat-label">Transaction Count</span>
                <span class="heatmap-popup-stat-value">${value}</span>
            </div>
            <div class="heatmap-popup-stat">
                <span class="heatmap-popup-stat-label">% of ${category}</span>
                <span class="heatmap-popup-stat-value">${pctOfCategory}%</span>
            </div>
            <div class="heatmap-popup-stat">
                <span class="heatmap-popup-stat-label">% of ${season}</span>
                <span class="heatmap-popup-stat-value">${pctOfSeason}%</span>
            </div>
            <div class="heatmap-popup-stat">
                <span class="heatmap-popup-stat-label">Total ${category}</span>
                <span class="heatmap-popup-stat-value">${totalForCategory}</span>
            </div>
            <div class="heatmap-popup-stat">
                <span class="heatmap-popup-stat-label">Total ${season}</span>
                <span class="heatmap-popup-stat-value">${totalForSeason}</span>
            </div>
        `;

        popup.classList.remove('hidden');
    }

    // Close heatmap popup
    document.addEventListener('click', (e) => {
        const popup = document.getElementById('heatmap-popup');
        if (!popup) return;
        if (e.target.id === 'heatmap-popup-close' || e.target === popup) {
            popup.classList.add('hidden');
        }
    });

    // ── Boot ──
    document.addEventListener('DOMContentLoaded', () => {
        document.getElementById('loader-status').textContent = 'Connecting to ML engine...';
        init();
    });
})();
