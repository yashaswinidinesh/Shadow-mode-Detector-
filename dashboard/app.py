"""
Shadow Mode Real-Time Dashboard
=================================
Streamlit dashboard for monitoring live shadow mode disagreement events.
Shows disagreement rates, severity distribution, class confusion heatmap,
and flags critical events in real time.

Usage:
    streamlit run dashboard/app.py
"""

import time
import json
import random
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Shadow Mode Monitor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-critical { color: #ff4444; font-weight: bold; font-size: 1.4em; }
    .metric-moderate { color: #ffaa00; font-weight: bold; }
    .metric-agreement { color: #44ff88; font-weight: bold; }
    .stMetric label { font-size: 0.85rem; color: #aaa; }
    [data-testid="stMetricValue"] { font-size: 2rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic live data generator (replace with EventStore.to_dataframe() in prod)
# ─────────────────────────────────────────────────────────────────────────────

CLASS_NAMES = ["vehicle", "pedestrian", "cyclist", "free_space",
               "stop_sign", "red_light", "unknown"]
SEVERITIES = ["agreement", "minor", "moderate", "critical"]
SEV_WEIGHTS = [0.72, 0.15, 0.09, 0.04]  # realistic distribution


@st.cache_data(ttl=2)
def get_live_events(n: int = 500) -> pd.DataFrame:
    """Simulate streaming events. Replace with DB query in production."""
    np.random.seed(int(time.time()) % 100)
    records = []
    t_start = time.time() - 3600  # last hour

    for i in range(n):
        sev = np.random.choice(SEVERITIES, p=SEV_WEIGHTS)
        dep_class = np.random.choice(CLASS_NAMES)

        if sev in ("critical", "moderate"):
            chal_class = np.random.choice([c for c in CLASS_NAMES if c != dep_class])
        else:
            chal_class = dep_class

        records.append({
            "timestamp": t_start + (i / n) * 3600,
            "severity": sev,
            "deployed_class": dep_class,
            "challenger_class": chal_class,
            "js_divergence": np.random.beta(2, 5) if sev == "critical"
                             else np.random.beta(1, 8),
            "conf_delta": np.random.uniform(0.01, 0.45),
            "sample_id": f"sample_{i:05d}",
        })

    df = pd.DataFrame(records)
    df["time"] = pd.to_datetime(df["timestamp"], unit="s")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────────────────

st.title("🚗 Tesla Shadow Mode — Disagreement Monitor")
st.caption("Real-time validation of challenger model vs deployed model predictions")

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Configuration")
    auto_refresh = st.toggle("Auto-refresh (5s)", value=False)
    deployed_ver = st.selectbox("Deployed Model", ["autopilot_v11.4.2", "autopilot_v11.3.0"])
    challenger_ver = st.selectbox("Challenger Model", ["autopilot_v12.0.0-beta", "autopilot_v11.5.0-rc"])
    severity_filter = st.multiselect("Show severities",
                                      SEVERITIES, default=SEVERITIES)
    st.divider()
    st.markdown("**Promotion Thresholds**")
    max_critical = st.slider("Max Critical Rate (%)", 0.1, 2.0, 0.5, 0.1) / 100
    min_samples = st.number_input("Min Samples", 100, 10000, 1000)

if auto_refresh:
    time.sleep(5)
    st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────
df = get_live_events(500)
df_filtered = df[df["severity"].isin(severity_filter)]

# ─────────────────────────────────────────────────────────────────────────────
# Top-line metrics
# ─────────────────────────────────────────────────────────────────────────────
total = len(df)
critical_n = (df["severity"] == "critical").sum()
moderate_n = (df["severity"] == "moderate").sum()
agreement_n = (df["severity"] == "agreement").sum()
critical_rate = critical_n / total * 100

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Evaluated", f"{total:,}")
col2.metric("🔴 Critical", f"{critical_n}",
            delta=f"{critical_rate:.2f}% rate",
            delta_color="inverse")
col3.metric("🟡 Moderate", f"{moderate_n}")
col4.metric("🟢 Agreement", f"{agreement_n}")
col5.metric("JS Divergence (avg)", f"{df['js_divergence'].mean():.3f}")

# Promotion banner
st.divider()
promote_ok = critical_rate / 100 <= max_critical and total >= min_samples
if promote_ok:
    st.success(f"✅ **RECOMMEND PROMOTE** — Critical rate {critical_rate:.2f}% is within threshold")
else:
    reason = (f"Critical rate {critical_rate:.2f}% exceeds max {max_critical*100:.1f}%"
              if critical_rate / 100 > max_critical
              else f"Insufficient samples: {total} < {min_samples}")
    st.error(f"⛔ **DO NOT PROMOTE** — {reason}")

# ─────────────────────────────────────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────────────────────────────────────

row2_col1, row2_col2 = st.columns([2, 1])

with row2_col1:
    st.subheader("Disagreement Rate Over Time")
    df_time = df_filtered.copy()
    df_time["time_bin"] = df_time["time"].dt.floor("5min")
    time_series = (df_time.groupby(["time_bin", "severity"])
                   .size().unstack(fill_value=0).reset_index())

    fig_time = go.Figure()
    colors = {"critical": "#ff4444", "moderate": "#ffaa00",
               "minor": "#4488ff", "agreement": "#44ff88"}
    for sev in SEVERITIES:
        if sev in time_series.columns:
            fig_time.add_trace(go.Scatter(
                x=time_series["time_bin"], y=time_series[sev],
                name=sev.capitalize(), mode="lines+markers",
                line=dict(color=colors[sev], width=2),
                fill="tozeroy" if sev == "agreement" else None,
                fillcolor=colors[sev] + "22" if sev == "agreement" else None,
            ))
    fig_time.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.1)",
        font_color="white", legend_bgcolor="rgba(0,0,0,0.3)",
        xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
        height=300, margin=dict(t=10, b=20),
    )
    st.plotly_chart(fig_time, use_container_width=True)

with row2_col2:
    st.subheader("Severity Distribution")
    sev_counts = df_filtered["severity"].value_counts()
    fig_pie = go.Figure(go.Pie(
        labels=sev_counts.index,
        values=sev_counts.values,
        hole=0.5,
        marker_colors=[colors.get(s, "#888") for s in sev_counts.index],
    ))
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font_color="white",
        legend_bgcolor="rgba(0,0,0,0.3)",
        height=300, margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

# Class confusion heatmap
st.subheader("Class Disagreement Heatmap (Deployed vs Challenger)")
disagreements = df_filtered[df_filtered["severity"].isin(["critical", "moderate"])]
if len(disagreements) > 0:
    pivot = (disagreements.groupby(["deployed_class", "challenger_class"])
             .size().unstack(fill_value=0))
    fig_heat = px.imshow(
        pivot, text_auto=True, aspect="auto",
        color_continuous_scale="Reds",
        labels=dict(x="Challenger Prediction", y="Deployed Prediction", color="Count"),
    )
    fig_heat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="white", height=350, margin=dict(t=10),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# Recent critical events table
st.subheader("🔴 Recent Critical Events")
critical_df = df[df["severity"] == "critical"].tail(10)[[
    "time", "sample_id", "deployed_class", "challenger_class",
    "js_divergence", "conf_delta"
]].sort_values("time", ascending=False)

if critical_df.empty:
    st.info("No critical events in window ✓")
else:
    st.dataframe(
        critical_df.style.format({
            "js_divergence": "{:.3f}",
            "conf_delta": "{:.3f}",
        }).background_gradient(subset=["js_divergence"], cmap="Reds"),
        use_container_width=True, height=250,
    )

st.caption(f"Deployed: `{deployed_ver}` | Challenger: `{challenger_ver}` | "
           f"Last updated: {pd.Timestamp.now().strftime('%H:%M:%S')}")
