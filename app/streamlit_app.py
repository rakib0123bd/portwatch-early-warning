"""PortWatch dashboard.

Run with:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from portwatch import __version__, config  # noqa: E402
from portwatch.alerts import build_alerts  # noqa: E402
from portwatch.baseline import seasonal_expected_teu  # noqa: E402
from portwatch.features import add_pressure_and_label, build_feature_frame, modeling_rows  # noqa: E402
from portwatch.ingest import load_dataset  # noqa: E402
from portwatch.scoring import score_next_period  # noqa: E402
from portwatch.validation import make_folds, run_validation, walk_forward_predictions  # noqa: E402

PUBLIC_OPTION = "Public BTS snapshot (2019-2023)"
SYNTHETIC_OPTION = "Synthetic demo data"
# Status palette: always shown together with the level name, never colour alone.
LEVEL_COLORS = {"low": "#0aac23", "moderate": "#fbb315", "high": "#f18a59", "critical": "#dc3c3d"}
SERIES_BLUE, SERIES_ORANGE, SERIES_AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL, GRID = "#7a7a7a", "rgba(128,128,128,0.25)"
MODEL_LABELS = {
    "baseline_seasonal": "Seasonal baseline",
    "stat_zscore": "Z-score detector",
    "ml_logistic": "Logistic regression (primary)",
    "ml_gbm": "Gradient boosting",
}

st.set_page_config(page_title="PortWatch early warning", layout="wide")


@st.cache_data(show_spinner="Scoring ports and running the walk-forward validation...")
def compute(kind: str) -> dict:
    df, label = load_dataset(kind)
    feats = build_feature_frame(df)
    folds = make_folds(modeling_rows(feats)["target_period"])
    return {
        "df": add_pressure_and_label(df),
        "label": label,
        "scores": score_next_period(df),
        "validation": run_validation(df, label),
        "predictions": walk_forward_predictions(feats, folds),
    }


def base_layout(fig: go.Figure, height: int, y_title: str) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0),
        yaxis=dict(title=y_title, gridcolor=GRID, zeroline=False),
        xaxis=dict(gridcolor=GRID),
    )
    return fig


def risk_bar_chart(scores: pd.DataFrame) -> go.Figure:
    s = scores.sort_values("risk_score")
    fig = go.Figure(
        go.Bar(
            x=s["risk_score"], y=s["port_name"], orientation="h", width=0.6,
            marker=dict(color=[LEVEL_COLORS[lv] for lv in s["risk_level"]], cornerradius=4),
            text=[f"{v:.2f} - {lv}" for v, lv in zip(s["risk_score"], s["risk_level"])],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y}<br>risk score %{x:.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=config.ALERT_THRESHOLD, line_dash="dash", line_color=NEUTRAL, line_width=1,
                  annotation_text=f"alert threshold {config.ALERT_THRESHOLD:.2f}",
                  annotation_position="top")
    fig.update_layout(height=60 + 34 * len(s), margin=dict(l=10, r=40, t=30, b=10),
                      xaxis=dict(range=[0, 1.12], title="Risk score (0-1)", gridcolor=GRID),
                      yaxis=dict(title=None))
    return fig


def throughput_chart(port: pd.DataFrame) -> go.Figure:
    elevated = port[port["elevated"] == 1]
    fig = go.Figure()
    fig.add_scatter(x=port["period"], y=port["trail_mean"], name="Trailing 12-month average",
                    mode="lines", line=dict(color=NEUTRAL, width=2, dash="dot"))
    fig.add_scatter(x=port["period"], y=seasonal_expected_teu(port), mode="lines",
                    name="Historical average, same month", line=dict(color=SERIES_AQUA, width=2, dash="dash"))
    fig.add_scatter(x=port["period"], y=port["teu"], name="Monthly TEU", mode="lines",
                    line=dict(color=SERIES_BLUE, width=2))
    fig.add_scatter(x=elevated["period"], y=elevated["teu"], name="Elevated month (label)",
                    mode="markers", marker=dict(color=SERIES_ORANGE, size=9,
                                                line=dict(color="white", width=2)))
    return base_layout(fig, 330, "TEU per month")


def risk_history_chart(pred: pd.DataFrame) -> go.Figure:
    hit = pred[pred["y"] == 1]
    fig = go.Figure()
    fig.add_scatter(x=pred["target_period"], y=pred["baseline_seasonal"], name="Seasonal baseline",
                    mode="lines", line=dict(color=NEUTRAL, width=2, dash="dot"))
    fig.add_scatter(x=pred["target_period"], y=pred["ml_logistic"], name="Risk score (primary model)",
                    mode="lines+markers", line=dict(color=SERIES_BLUE, width=2), marker=dict(size=6))
    fig.add_scatter(x=hit["target_period"], y=hit["ml_logistic"], name="Month turned out elevated",
                    mode="markers", marker=dict(color=SERIES_ORANGE, size=11, symbol="diamond",
                                                line=dict(color="white", width=2)))
    fig.add_hline(y=config.ALERT_THRESHOLD, line_dash="dash", line_color=NEUTRAL, line_width=1,
                  annotation_text="alert threshold", annotation_position="bottom right")
    fig = base_layout(fig, 330, "Out-of-sample forecast probability")
    fig.update_yaxes(range=[0, 1.02])
    return fig


def reliability_chart(h1: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Perfect calibration", mode="lines",
                    line=dict(color=NEUTRAL, width=1, dash="dot"), hoverinfo="skip")
    for name, color in (("baseline_seasonal", NEUTRAL), ("ml_logistic", SERIES_BLUE)):
        rows = [r for r in h1["models"][name]["reliability"] if r["n"] > 0]
        fig.add_scatter(
            x=[r["mean_predicted"] for r in rows], y=[r["observed_rate"] for r in rows],
            name=MODEL_LABELS[name], mode="lines+markers", line=dict(color=color, width=2),
            marker=dict(size=9, line=dict(color="white", width=2)),
            customdata=[r["n"] for r in rows],
            hovertemplate="forecast %{x:.2f}<br>observed %{y:.2f}<br>n = %{customdata}",
        )
    fig = base_layout(fig, 360, "Observed share of elevated months")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[0, 1], title="Mean forecast probability (bin)")
    fig.update_yaxes(range=[-0.02, 1])
    return fig


# ---------------------------------------------------------------- sidebar
options = ([PUBLIC_OPTION] if config.public_csv().exists() else []) + [SYNTHETIC_OPTION]
st.sidebar.title("PortWatch")
st.sidebar.caption(f"Early-warning research prototype v{__version__}")
choice = st.sidebar.selectbox("Data source", options, key="data_source")
data = compute("public" if choice == PUBLIC_OPTION else "synthetic")
df, label, scores, val = data["df"], data["label"], data["scores"], data["validation"]
port_names = dict(zip(df["port_code"], df["port_name"]))
port_code = st.sidebar.selectbox("Port", sorted(port_names), key=f"port_{label}",
                                 format_func=lambda c: f"{port_names[c]} ({c})")
st.sidebar.markdown(
    "Risk levels: low < 0.20, moderate < 0.40, high < 0.70, critical >= 0.70. "
    "An alert is raised at high or critical."
)

# ---------------------------------------------------------------- header + banner
st.title("PortWatch - port congestion early warning")
target = pd.Timestamp(scores["period"].iloc[0])
as_of = pd.Timestamp(scores["as_of"].iloc[0])
failed = [c["id"] for c in val["acceptance"] if not c["passed"]]
verdict = f"Retrospective validation verdict on this data: {val['overall']}" + (
    f" (criteria not met: {', '.join(failed)})." if failed else ".")
if label == "synthetic":
    st.error(
        "SYNTHETIC DATA - pipeline demonstration only. Ports, volumes and alerts on this page are "
        "generated by a seeded simulator and do not describe real port conditions. Results on "
        "synthetic data are not a validation of real-world predictive performance. " + verdict
    )
else:
    st.warning(
        f"PUBLIC DATA, RETROSPECTIVE - U.S. DOT BTS snapshot, {val['data_start']} to {val['data_end']}. "
        "This is not a live feed: scores describe the month after the snapshot ends, not today. "
        "'Elevated' is a throughput proxy (TEU at least 10 % above the port's trailing 12-month "
        "average), not a direct measure of congestion or delay. " + verdict
    )

alerts = build_alerts(scores)
top = scores.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast month", f"{target:%b %Y}", help=f"Uses data through {as_of:%b %Y}")
c2.metric("Ports monitored", len(scores))
c3.metric("Alerts (high or critical)", len(alerts))
c4.metric(f"Highest risk: {top['port_name']}", f"{top['risk_score']:.2f}",
          help=f"Risk level: {top['risk_level']}")
c4.caption(f"Risk level: {top['risk_level']}")

# ---------------------------------------------------------------- risk overview
st.subheader(f"Risk of elevated throughput pressure in {target:%B %Y}")
left, right = st.columns([3, 2])
left.plotly_chart(risk_bar_chart(scores), width="stretch", key="risk_bars")
with right:
    st.markdown("**Early-warning alerts**")
    if alerts:
        for a in alerts:
            st.markdown(f"**{a.port_name} ({a.port_code})** - {a.risk_level}, score {a.risk_score:.2f}")
            st.caption("; ".join(a.drivers))
    else:
        st.info("No port is at high or critical risk for this month.")
with st.expander("Table view: all ports with drivers"):
    table = scores.assign(period=scores["period"].dt.strftime("%Y-%m"),
                          drivers=scores["drivers"].map("; ".join)).drop(columns="as_of")
    st.dataframe(table, hide_index=True, width="stretch")

# ---------------------------------------------------------------- port detail
st.subheader(f"{port_names[port_code]} ({port_code})")
port = df[df["port_code"] == port_code]
pred = data["predictions"][data["predictions"]["port_code"] == port_code]
a, b = st.columns(2)
a.markdown("**Monthly throughput and elevated months**")
a.plotly_chart(throughput_chart(port), width="stretch", key="throughput")
b.markdown("**Walk-forward forecasts over the test months (1 month ahead)**")
b.plotly_chart(risk_history_chart(pred), width="stretch", key="risk_history")

# ---------------------------------------------------------------- validation
st.subheader("Retrospective validation (walk-forward, held-out months)")
h1 = val["horizons"]["1"]
st.caption(
    f"{h1['n_test']} test port-months from {h1['folds'][0]['test_start']} to "
    f"{h1['folds'][-1]['test_end']}, {h1['n_positive']} elevated. "
    "Every detector is compared with the seasonal historical-average baseline. "
    "Full details: reports/validation_report.pdf and docs/validation_protocol.md."
)
metrics = pd.DataFrame(
    [
        {
            "Detector": MODEL_LABELS[name],
            "Detection rate (recall)": m["recall"],
            "Precision": m["precision"],
            "False alerts per 100 periods": m["false_alerts_per_100"],
            "Brier score": m["brier"],
            "Onsets warned >= 1 month ahead": val["lead_time"][name]["onset_warning_rate"],
            "Mean lead (months)": val["lead_time"][name]["mean_lead_months"],
        }
        for name, m in h1["models"].items()
    ]
)
v1, v2 = st.columns([3, 2])
v1.markdown("**Detectors vs. the seasonal baseline (1 month ahead)**")
v1.dataframe(metrics.round(3), hide_index=True, width="stretch")
v2.markdown("**Calibration (reliability diagram)**")
v2.plotly_chart(reliability_chart(h1), width="stretch", key="reliability")
criteria = pd.DataFrame(val["acceptance"]).assign(
    result=lambda d: d["passed"].map({True: "PASS", False: "FAIL"}))[["id", "result", "observed", "criterion"]]
st.markdown(f"**Predefined acceptance criteria - overall verdict: {val['overall']}**")
st.dataframe(criteria, hide_index=True, width="stretch")

st.caption(
    "PortWatch is a research prototype. It is not an operational forecasting service and must not "
    "be the sole basis for routing, inventory or purchasing decisions. See docs/limitations.md."
)
