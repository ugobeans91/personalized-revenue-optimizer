"""
Personalized Revenue Optimizer — Streamlit Dashboard
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Revenue Optimizer",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    
    .stApp { background-color: #0a0e1a; color: #e0e6ff; }
    
    .metric-card {
        background: linear-gradient(135deg, #111827 0%, #1e2a3a 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,100,255,0.1);
    }
    
    .metric-card h1 { font-family: 'IBM Plex Mono', monospace; color: #4af0b4; font-size: 2.2rem; margin: 0; }
    .metric-card p  { color: #8899aa; font-size: 0.85rem; margin: 4px 0 0; letter-spacing: 0.05em; text-transform: uppercase; }
    
    .score-bar-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; color: #8899aa; }
    
    .campaign-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    
    .badge-high { background: #1a3a2a; color: #4af0b4; border: 1px solid #4af0b4; }
    .badge-medium { background: #2a2a1a; color: #f0c44a; border: 1px solid #f0c44a; }
    .badge-low { background: #2a1a2a; color: #c44af0; border: 1px solid #c44af0; }
    
    .rationale-box {
        background: #111827;
        border-left: 3px solid #4af0b4;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        font-size: 0.88rem;
        color: #aabbcc;
        line-height: 1.6;
        margin-top: 12px;
    }
    
    div[data-testid="stSidebar"] { background-color: #0d1220 !important; }
    
    .stButton > button {
        background: linear-gradient(135deg, #0066ff, #00ccaa);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.05em;
        padding: 0.5rem 1.5rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
    
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { 
        background: #111827; border-radius: 8px 8px 0 0; 
        color: #8899aa; border: 1px solid #1e3a5f;
    }
    .stTabs [aria-selected="true"] { background: #1e2a3a; color: #4af0b4; }
</style>
""", unsafe_allow_html=True)


# ── Imports ───────────────────────────────────────────────────────────────────────
try:
    from app.services.decision_engine import decide
    from app.models.score import models_available, score_all
    from app.utils.config import CUSTOMERS_CSV, CAMPAIGN_CATALOGUE
    MODELS_OK = True
except ImportError as e:
    MODELS_OK = False
    IMPORT_ERR = str(e)


# ── Helpers ───────────────────────────────────────────────────────────────────────
RISK_COLORS = {"high_churn": "#ff4a6b", "medium_churn": "#f0c44a", "low_churn": "#4af0b4"}
CONFIDENCE_COLORS = {"high": "#4af0b4", "medium": "#f0c44a", "low": "#c44af0"}

def color_for_score(v: float, reverse: bool = False) -> str:
    if reverse:
        v = 1 - v
    if v >= 0.6:
        return "#4af0b4"
    elif v >= 0.35:
        return "#f0c44a"
    return "#ff4a6b"


def score_bar(label: str, value: float, reverse_color: bool = False):
    color = color_for_score(value, reverse_color)
    st.markdown(f'<p class="score-bar-label">{label}</p>', unsafe_allow_html=True)
    st.progress(float(value))
    st.markdown(f"<p style='font-family:IBM Plex Mono,monospace; font-size:1rem; color:{color}; margin-top:-10px;'>{value:.1%}</p>", unsafe_allow_html=True)


def metric_card(title: str, value: str):
    st.markdown(f"""
    <div class="metric-card">
        <h1>{value}</h1>
        <p>{title}</p>
    </div>""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💰 Revenue Optimizer")
    st.markdown("---")

    if not MODELS_OK:
        st.error(f"Import error: {IMPORT_ERR}")
        st.stop()

    avail = models_available()
    all_ok = all(avail.values())

    if all_ok:
        st.success("✅ All models loaded")
    else:
        st.warning("⚠️ Some models missing")
        for k, v in avail.items():
            icon = "✅" if v else "❌"
            st.write(f"{icon} {k}")

        st.markdown("---")
        if st.button("🚀 Train All Models"):
            with st.spinner("Training models (this may take ~60s)..."):
                try:
                    from app.models.train_propensity import train_propensity_model
                    from app.models.train_churn import train_churn_model
                    from app.models.train_uplift_proxy import train_uplift_model

                    r1 = train_propensity_model()
                    r2 = train_churn_model()
                    r3 = train_uplift_model()

                    from app.models.score import invalidate_model_cache
                    invalidate_model_cache()

                    st.success("Training complete!")
                    st.write(f"Propensity ROC-AUC: {r1['roc_auc']:.4f}")
                    st.write(f"Churn ROC-AUC: {r2['roc_auc']:.4f}")
                    st.write(f"Uplift Qini: {r3['roc_auc']:.4f}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {e}")

    st.markdown("---")
    page = st.radio("Navigation", [
        "🎯 Single Customer",
        "📊 Batch Analysis",
        "📈 Model Metrics",
        "🗂️ Campaign Catalogue",
    ])


# ── Data ──────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_customers():
    if CUSTOMERS_CSV.exists():
        return pd.read_csv(CUSTOMERS_CSV)
    return pd.DataFrame()


customers_df = load_customers()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Single Customer
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🎯 Single Customer":
    st.title("🎯 Single Customer Optimizer")
    st.caption("Score an individual customer and receive a personalized offer recommendation.")

    col_form, col_result = st.columns([1, 1.2], gap="large")

    with col_form:
        st.subheader("Customer Profile")

        with st.form("customer_form"):
            cid = st.text_input("Customer ID", value="CUST_DEMO_001")
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age", 18, 80, 38)
                tenure = st.slider("Tenure (months)", 0, 120, 24)
                spend = st.number_input("Monthly Spend ($)", 0.0, 2000.0, 145.0, step=5.0)
                logins = st.slider("Logins (30d)", 0, 50, 12)
                support = st.slider("Support Calls (90d)", 0, 15, 2)
            with c2:
                products = st.slider("Products Owned", 1, 7, 3)
                nps = st.slider("NPS Score", 0, 10, 7)
                segment = st.selectbox("Segment", ["bronze", "silver", "gold", "platinum"], index=2)
                channel = st.selectbox("Preferred Channel", ["email", "push", "sms", "in_app"])
                days_since = st.slider("Days Since Last Purchase", 0, 365, 14)
                clv = st.number_input("CLV ($)", 0.0, 50000.0, 3480.0, step=100.0)

            submitted = st.form_submit_button("⚡ Score Customer", use_container_width=True)

    with col_result:
        if submitted:
            if not all_ok:
                st.error("Models not loaded. Please train models first.")
            else:
                customer_dict = {
                    "customer_id": cid, "age": age, "tenure_months": tenure,
                    "monthly_spend": spend, "login_frequency_30d": logins,
                    "support_calls_90d": support, "products_owned": products,
                    "nps_score": nps, "segment": segment, "preferred_channel": channel,
                    "days_since_last_purchase": days_since, "customer_lifetime_value": clv,
                }
                df = pd.DataFrame([customer_dict])
                with st.spinner("Scoring..."):
                    try:
                        decisions = decide(df)
                        d = decisions[0]

                        st.subheader("📋 Decision Output")

                        # Scores
                        sc1, sc2, sc3 = st.columns(3)
                        with sc1:
                            score_bar("Propensity to Buy", d.scores.propensity_score)
                        with sc2:
                            score_bar("Churn Risk", d.scores.churn_score, reverse_color=True)
                        with sc3:
                            uplift_norm = min(max((d.scores.uplift_score + 0.3) / 0.6, 0), 1)
                            score_bar("Uplift Signal", uplift_norm)

                        st.markdown("---")

                        # Recommendation card
                        conf_class = f"badge-{d.recommendation.confidence}"
                        risk_color = RISK_COLORS.get(d.risk_tier, "#8899aa")

                        st.markdown(f"""
                        <div class="metric-card" style="text-align:left; padding: 24px;">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:16px;">
                                <span style="font-size:1.4rem; font-weight:700; color:#e0e6ff;">{d.recommendation.campaign_label}</span>
                                <span class="campaign-badge {conf_class}">{d.recommendation.confidence} confidence</span>
                            </div>
                            <p style="color:#8899aa; margin:0 0 16px;">{d.recommendation.description}</p>
                            <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px;">
                                <div>
                                    <p style="color:#556677; font-size:0.75rem; margin:0; text-transform:uppercase;">Channel</p>
                                    <p style="color:#4af0b4; font-family:'IBM Plex Mono',monospace; font-weight:600; margin:4px 0 0;">{d.recommendation.recommended_channel.upper()}</p>
                                </div>
                                <div>
                                    <p style="color:#556677; font-size:0.75rem; margin:0; text-transform:uppercase;">Offer Value</p>
                                    <p style="color:#4af0b4; font-family:'IBM Plex Mono',monospace; font-weight:600; margin:4px 0 0;">${d.recommendation.recommended_offer_value}</p>
                                </div>
                                <div>
                                    <p style="color:#556677; font-size:0.75rem; margin:0; text-transform:uppercase;">Expected Lift</p>
                                    <p style="color:#4af0b4; font-family:'IBM Plex Mono',monospace; font-weight:600; margin:4px 0 0;">${d.recommendation.expected_revenue_lift:.0f}</p>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        st.markdown("---")

                        # SHAP / explainability
                        st.subheader("🔍 Explanation")
                        features = d.explainability.top_features
                        feat_df = pd.DataFrame({
                            "Feature": list(features.keys()),
                            "SHAP Value": list(features.values()),
                        }).sort_values("SHAP Value", key=abs, ascending=True)

                        fig = px.bar(
                            feat_df, x="SHAP Value", y="Feature",
                            orientation="h",
                            color="SHAP Value",
                            color_continuous_scale=["#ff4a6b", "#1e2a3a", "#4af0b4"],
                            template="plotly_dark",
                        )
                        fig.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            coloraxis_showscale=False,
                            height=300,
                            margin=dict(l=0, r=0, t=10, b=0),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        st.markdown(f'<div class="rationale-box">{d.explainability.decision_rationale}</div>', unsafe_allow_html=True)

                    except Exception as e:
                        st.error(f"Scoring error: {e}")
        else:
            st.info("Fill in the customer profile on the left and click **Score Customer**.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Batch Analysis
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Batch Analysis":
    st.title("📊 Batch Analysis")

    if customers_df.empty:
        st.warning("No customer data found. Generate data first.")
        st.stop()

    if not all_ok:
        st.error("Models not loaded. Please train models first.")
        st.stop()

    n_sample = st.slider("Customers to analyze", 50, min(500, len(customers_df)), 100, 50)
    sample_df = customers_df.sample(n=n_sample, random_state=42).reset_index(drop=True)

    if st.button("🚀 Run Batch Scoring"):
        with st.spinner(f"Scoring {n_sample} customers..."):
            try:
                decisions = decide(sample_df)
                
                # Build results dataframe
                rows = []
                for d in decisions:
                    rows.append({
                        "customer_id": d.customer_id,
                        "propensity_score": d.scores.propensity_score,
                        "churn_score": d.scores.churn_score,
                        "uplift_score": d.scores.uplift_score,
                        "campaign_type": d.recommendation.campaign_type,
                        "channel": d.recommendation.recommended_channel,
                        "offer_value": d.recommendation.recommended_offer_value,
                        "expected_lift": d.recommendation.expected_revenue_lift,
                        "confidence": d.recommendation.confidence,
                        "risk_tier": d.risk_tier,
                        "value_tier": d.value_tier,
                    })

                results_df = pd.DataFrame(rows)

                # KPI row
                st.markdown("### 📌 Key Metrics")
                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    metric_card("High Churn", str((results_df["risk_tier"] == "high_churn").sum()))
                with k2:
                    metric_card("High Propensity", str((results_df["propensity_score"] >= 0.6).sum()))
                with k3:
                    metric_card("Avg Expected Lift", f"${results_df['expected_lift'].mean():.0f}")
                with k4:
                    metric_card("Total Rev Potential", f"${results_df['expected_lift'].sum():,.0f}")

                st.markdown("---")

                # Score distributions
                fig = make_subplots(rows=1, cols=3, subplot_titles=["Propensity", "Churn Risk", "Uplift"])
                for i, col in enumerate(["propensity_score", "churn_score", "uplift_score"], 1):
                    fig.add_trace(
                        go.Histogram(
                            x=results_df[col], name=col,
                            marker_color=["#4af0b4", "#ff4a6b", "#4a9af0"][i-1],
                            opacity=0.8, nbinsx=20,
                        ),
                        row=1, col=i,
                    )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(17,24,39,1)",
                    showlegend=False,
                    height=300,
                    margin=dict(t=30, b=10),
                )
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("---")
                col_l, col_r = st.columns(2)

                with col_l:
                    # Campaign distribution
                    camp_counts = results_df["campaign_type"].value_counts().reset_index()
                    camp_counts.columns = ["campaign", "count"]
                    fig2 = px.pie(
                        camp_counts, values="count", names="campaign",
                        title="Campaign Distribution",
                        template="plotly_dark",
                        color_discrete_sequence=["#4af0b4", "#4a9af0", "#f04a9a", "#f0c44a", "#c44af0"],
                    )
                    fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=320)
                    st.plotly_chart(fig2, use_container_width=True)

                with col_r:
                    # Revenue lift by risk tier
                    lift_by_tier = results_df.groupby("risk_tier")["expected_lift"].mean().reset_index()
                    fig3 = px.bar(
                        lift_by_tier, x="risk_tier", y="expected_lift",
                        title="Avg Expected Lift by Risk Tier",
                        template="plotly_dark",
                        color="risk_tier",
                        color_discrete_map={
                            "high_churn": "#ff4a6b",
                            "medium_churn": "#f0c44a",
                            "low_churn": "#4af0b4",
                        },
                    )
                    fig3.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(17,24,39,1)",
                        showlegend=False, height=320,
                    )
                    st.plotly_chart(fig3, use_container_width=True)

                # Results table
                st.markdown("### 📋 Customer Results")
                st.dataframe(
                    results_df.style.background_gradient(
                        subset=["propensity_score"], cmap="Greens"
                    ).background_gradient(
                        subset=["churn_score"], cmap="Reds"
                    ).format({
                        "propensity_score": "{:.1%}",
                        "churn_score": "{:.1%}",
                        "uplift_score": "{:+.3f}",
                        "expected_lift": "${:.0f}",
                    }),
                    use_container_width=True,
                    height=400,
                )

                # Download
                csv = results_df.to_csv(index=False)
                st.download_button(
                    "⬇️ Download Results CSV",
                    data=csv,
                    file_name="batch_scoring_results.csv",
                    mime="text/csv",
                )

            except Exception as e:
                st.error(f"Batch scoring error: {e}")
                import traceback
                st.code(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Metrics
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Metrics":
    st.title("📈 Model Performance Metrics")

    import joblib
    from app.utils.config import PROPENSITY_MODEL_PATH, CHURN_MODEL_PATH, UPLIFT_MODEL_PATH

    model_files = {
        "🎯 Propensity": PROPENSITY_MODEL_PATH,
        "🔴 Churn": CHURN_MODEL_PATH,
        "⬆️ Uplift": UPLIFT_MODEL_PATH,
    }

    for model_name, path in model_files.items():
        st.subheader(model_name)
        if not path.exists():
            st.warning("Not trained yet.")
            continue

        artifact = joblib.load(path)
        metrics = artifact.get("metrics", {})
        fi = artifact.get("feature_importances", {})

        m1, m2, m3 = st.columns(3)
        for col, (k, v) in zip([m1, m2, m3], metrics.items()):
            with col:
                metric_card(k.replace("_", " ").upper(), f"{v:.4f}")

        if fi:
            top_fi = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True)[:12])
            fi_df = pd.DataFrame({"Feature": list(top_fi.keys()), "Importance": list(top_fi.values())})
            fig = px.bar(
                fi_df.sort_values("Importance"),
                x="Importance", y="Feature",
                orientation="h",
                template="plotly_dark",
                color="Importance",
                color_continuous_scale=["#1e2a3a", "#4af0b4"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,1)",
                coloraxis_showscale=False,
                height=350,
                margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: Campaign Catalogue
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🗂️ Campaign Catalogue":
    st.title("🗂️ Campaign Catalogue")
    st.caption("Available campaign types and their configuration.")

    for ctype, info in CAMPAIGN_CATALOGUE.items():
        with st.expander(f"**{info['label']}** — `{ctype}`", expanded=False):
            st.write(f"**Description:** {info['description']}")
            st.write(f"**Best Channels:** {', '.join(info['best_channels'])}")
            st.write(f"**Offer Values ($):** {', '.join(map(str, info['offer_values']))}")

    # EDA on campaigns
    st.markdown("---")
    st.subheader("📊 Historical Campaign Performance")

    from app.utils.config import CAMPAIGNS_CSV
    if CAMPAIGNS_CSV.exists():
        camp_df = pd.read_csv(CAMPAIGNS_CSV)
        
        c1, c2 = st.columns(2)
        with c1:
            rr = camp_df.groupby("campaign_type")["responded"].mean().reset_index()
            rr.columns = ["campaign_type", "response_rate"]
            fig = px.bar(rr.sort_values("response_rate"), x="response_rate", y="campaign_type",
                        orientation="h", title="Response Rate by Campaign",
                        template="plotly_dark", color="response_rate",
                        color_continuous_scale=["#1e2a3a", "#4af0b4"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,1)",
                            coloraxis_showscale=False, height=300)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            rev = camp_df.groupby("channel")["revenue_generated"].mean().reset_index()
            fig2 = px.bar(rev.sort_values("revenue_generated"), x="revenue_generated", y="channel",
                        orientation="h", title="Avg Revenue by Channel",
                        template="plotly_dark", color="revenue_generated",
                        color_continuous_scale=["#1e2a3a", "#4a9af0"])
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,1)",
                            coloraxis_showscale=False, height=300)
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Generate data first to see campaign analytics.")
