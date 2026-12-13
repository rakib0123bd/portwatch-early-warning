"""Run the retrospective validation and build the report artefacts.

Outputs (all numbers come from the run performed by this script):
    reports/validation_metrics.json
    reports/validation_report.pdf

Usage:
    python scripts/build_validation_report.py
"""
from __future__ import annotations

import datetime as dt
import io
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sklearn  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portwatch import __version__, config  # noqa: E402
from portwatch.ingest import load_dataset  # noqa: E402
from portwatch.validation import (  # noqa: E402
    headline, results_markdown, run_validation, sensitivity_excluding_adjusted,
)

REPORTS = ROOT / "reports"
MODEL_LABELS = {
    "baseline_seasonal": "Seasonal baseline",
    "stat_zscore": "Z-score detector",
    "ml_logistic": "Logistic regression (primary)",
    "ml_gbm": "Gradient boosting",
}
# Baseline in neutral ink; detectors take categorical slots 1-3 in fixed order.
MODEL_COLORS = {
    "baseline_seasonal": "#666666", "ml_logistic": "#257de0",
    "ml_gbm": "#f47230", "stat_zscore": "#00b894",
}
MODEL_MARKERS = {"baseline_seasonal": "s", "ml_logistic": "o", "ml_gbm": "^", "stat_zscore": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

STYLES = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=STYLES["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10.5)
H1 = ParagraphStyle("h1", parent=STYLES["Heading1"], fontSize=17, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=STYLES["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
BANNER = ParagraphStyle("banner", parent=BODY, backColor=colors.HexColor("#fff3cd"),
                        borderColor=colors.HexColor("#b8860b"), borderWidth=0.8, borderPadding=6,
                        spaceBefore=6, spaceAfter=10)


def fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def table(rows: list[list], widths: list[float] | None = None, header_rows: int = 1) -> Table:
    data = [[Paragraph(str(c), SMALL) for c in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=header_rows)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#efefef")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bdbdbd")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_to_image(fig, width: float) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    w, h = ImageReader(buf).getSize()
    buf.seek(0)
    return Image(buf, width=width, height=width * h / w)


def reliability_figure(h1: dict, title: str) -> Image:
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="Perfect calibration")
    for name, label in MODEL_LABELS.items():
        pts = [(r["mean_predicted"], r["observed_rate"]) for r in h1["models"][name]["reliability"]
               if r["n"] > 0]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=MODEL_COLORS[name], linewidth=2,
                marker=MODEL_MARKERS[name], markersize=6, markeredgecolor="white",
                markeredgewidth=1, label=label)
    ax.set_xlim(0, 1), ax.set_ylim(-0.03, 1)
    ax.set_xlabel("Mean forecast probability (bin)", fontsize=8.5, color=INK)
    ax.set_ylabel("Observed share of elevated months", fontsize=8.5, color=INK)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    _style_axes(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    return fig_to_image(fig, 3.6 * inch)


def monthly_figure(h1: dict, title: str) -> Image:
    periods = [m["period"] for m in h1["monthly"]]
    x = range(len(periods))
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.bar(x, [m["observed_rate"] for m in h1["monthly"]], width=0.6, color="#cfcfcf",
           label="Observed share of ports elevated")
    for name in ("baseline_seasonal", "ml_logistic"):
        ax.plot(x, [m[name] for m in h1["monthly"]], color=MODEL_COLORS[name], linewidth=2,
                marker=MODEL_MARKERS[name], markersize=4.5, label=f"Mean forecast - {MODEL_LABELS[name]}")
    ax.axhline(config.ALERT_THRESHOLD, color=MUTED, linewidth=1, linestyle="--")
    ax.text(len(periods) - 0.5, config.ALERT_THRESHOLD + 0.02, "alert threshold 0.40", fontsize=7,
            color=MUTED, ha="right")
    ax.set_xticks(list(x)[::3]), ax.set_xticklabels(periods[::3])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share / probability", fontsize=8.5, color=INK)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    _style_axes(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    return fig_to_image(fig, 6.6 * inch)


def metrics_rows(h: dict) -> list[list]:
    rows = [["Detector", "Alerts", "TP", "FP", "FN", "Detection rate (recall)", "Precision",
             "False alerts / 100 periods", "Brier score"]]
    for name, label in MODEL_LABELS.items():
        m = h["models"][name]
        rows.append([label, m["tp"] + m["fp"], m["tp"], m["fp"], m["fn"], fmt(m["recall"]),
                     fmt(m["precision"]), fmt(m["false_alerts_per_100"], 1), fmt(m["brier"], 4)])
    return rows


def run_section(result: dict, story: list, title: str) -> None:
    """Append the full set of result tables for one validation run."""
    h1 = result["horizons"]["1"]
    story.append(Paragraph(title, H2))
    story.append(Paragraph(
        f"Data: <b>{result['data_label'].upper()}</b> - {result['n_ports']} ports "
        f"({', '.join(result['ports'])}), {result['data_start']} to {result['data_end']}. "
        f"Source id(s): {'; '.join(result['sources'])}. "
        f"Level-adjusted port-months: {result['n_adjusted_port_months']}.<br/>"
        f"Label: {result['label_definition']}.<br/>"
        f"Split: {result['protocol']['split']}. Alert rule: risk score >= "
        f"{result['protocol']['alert_threshold']:.2f}.", BODY))

    story.append(Paragraph("Chronological split (horizon 1 month)", H2))
    rows = [["Block", "Training target months", "Test target months", "Train rows", "Test rows"]]
    rows += [[f["fold"], f"{f['train_start']} to {f['train_end']}",
              f"{f['test_start']} to {f['test_end']}", f["n_train_rows"], f["n_test_rows"]]
             for f in h1["folds"]]
    story.append(table(rows))
    story.append(Paragraph(
        f"Pooled test set: {h1['n_test']} port-months, {h1['n_positive']} elevated "
        f"(base rate {h1['base_rate']:.3f}); base rate in the first training window "
        f"{h1['train_base_rate_first_fold']:.3f}.", BODY))

    story.append(Paragraph("Metrics on pooled out-of-sample forecasts (horizon 1 month)", H2))
    story.append(table(metrics_rows(h1)))
    b = result["bootstrap"]
    story.append(Paragraph(
        f"Brier skill score of the primary model vs. the seasonal baseline: "
        f"{b['brier_skill_score']:.3f} (95 % interval {b['ci95_low']:.3f} to {b['ci95_high']:.3f}; "
        f"{b['method']}).", BODY))

    story.append(Paragraph("Longer horizons (same test months)", H2))
    rows = [["Horizon", "Detector", "Detection rate", "Precision", "False alerts / 100", "Brier"]]
    for h in ("2", "3"):
        for name, label in MODEL_LABELS.items():
            m = result["horizons"][h]["models"][name]
            rows.append([f"{h} months", label, fmt(m["recall"]), fmt(m["precision"]),
                         fmt(m["false_alerts_per_100"], 1), fmt(m["brier"], 4)])
    story.append(table(rows))

    story.append(Paragraph("Warning lead time (episode onsets in the test span)", H2))
    rows = [["Detector", "Onsets", "Warned >= 1 month ahead", "Mean lead (months)",
             "Median lead (months)", "Lead distribution 0 / 1 / 2 / 3 months"]]
    for name, label in MODEL_LABELS.items():
        lt = result["lead_time"][name]
        dist = " / ".join(str(lt["lead_distribution"][k]) for k in ("0", "1", "2", "3"))
        rows.append([label, lt["n_onsets"], fmt(lt["onset_warning_rate"]),
                     fmt(lt["mean_lead_months"], 2), fmt(lt["median_lead_months"], 1), dist])
    story.append(table(rows))

    story.append(Paragraph("Calibration: reliability tables (horizon 1 month)", H2))
    rows = [["Probability bin"] + [f"{MODEL_LABELS[n]}: n / mean forecast / observed"
                                   for n in ("baseline_seasonal", "ml_logistic")]]
    for i, r in enumerate(h1["models"]["baseline_seasonal"]["reliability"]):
        cells = [r["bin"]]
        for n in ("baseline_seasonal", "ml_logistic"):
            q = h1["models"][n]["reliability"][i]
            cells.append(f"{q['n']} / {fmt(q['mean_predicted'])} / {fmt(q['observed_rate'])}")
        rows.append(cells)
    story.append(table(rows))
    story.append(Spacer(1, 6))
    story.append(reliability_figure(h1, f"Reliability diagram - {result['data_label']} data"))
    story.append(monthly_figure(h1, f"Test months: forecasts vs. outcomes - {result['data_label']} data"))

    story.append(Paragraph("Per-block results (horizon 1 month)", H2))
    rows = [["Block", "Elevated / rows", "Detector", "Detection rate", "Precision",
             "False alerts / 100", "Brier"]]
    for name in ("baseline_seasonal", "ml_logistic"):
        for f in h1["models"][name]["per_fold"]:
            rows.append([f["fold"], f"{f['n_positive']} / {f['n']}", MODEL_LABELS[name],
                         fmt(f["recall"]), fmt(f["precision"]),
                         fmt(f["false_alerts_per_100"], 1), fmt(f["brier"], 4)])
    story.append(table(rows))

    story.append(Paragraph("Predefined acceptance criteria", H2))
    rows = [["ID", "Criterion", "Observed", "Result"]]
    rows += [[c["id"], c["criterion"], c["observed"], "PASS" if c["passed"] else "FAIL"]
             for c in result["acceptance"]]
    story.append(table(rows, widths=[0.5 * inch, 3.6 * inch, 2.0 * inch, 0.7 * inch]))
    story.append(Paragraph(f"<b>Overall verdict ({result['data_label']} data): {result['overall']}</b>", BODY))


def build_pdf(metrics: dict, path: Path) -> None:
    runs = metrics["runs"]
    public = runs.get("public")
    story: list = [Paragraph("PortWatch - Retrospective Validation Report", H1)]
    story.append(Paragraph(
        f"Generated {metrics['generated_at']} by <font face='Courier'>scripts/build_validation_report.py</font> "
        f"(portwatch {metrics['portwatch_version']}, Python {metrics['python_version']}, "
        f"scikit-learn {metrics['sklearn_version']}). Protocol: "
        "<font face='Courier'>docs/validation_protocol.md</font> v1.0. Every figure in this "
        "report is computed by the script from the run it performed.", BODY))

    if public:
        failed = [c["id"] for c in public["acceptance"] if not c["passed"]]
        passed = [c["id"] for c in public["acceptance"] if c["passed"]]
        story.append(Paragraph(
            f"<b>Data type: PUBLIC</b> (U.S. DOT Bureau of Transportation Statistics snapshot, "
            f"{public['data_start']} to {public['data_end']}), plus a separate, clearly labelled "
            f"SYNTHETIC pipeline run.<br/><b>Verdict on public data: {public['overall']}.</b> "
            f"Criteria passed: {', '.join(passed) or 'none'}. Criteria failed: "
            f"{', '.join(failed) or 'none'}.<br/>The label is a throughput-pressure proxy, not a "
            "direct measurement of congestion or delay; the snapshot ends in 2023 and covers 9 ports.",
            BANNER))
        run_section(public, story, "1. Public-data retrospective validation")
        sens = metrics.get("sensitivity_public_excluding_adjusted")
        if sens:
            story.append(Paragraph("Sensitivity: level-adjusted port excluded", H2))
            rows = [["Detector", "Detection rate", "Precision", "False alerts / 100", "Brier"]]
            for name in ("baseline_seasonal", "ml_logistic"):
                m = sens[name]
                rows.append([MODEL_LABELS[name], fmt(m["recall"]), fmt(m["precision"]),
                             fmt(m["false_alerts_per_100"], 1), fmt(m["brier"], 4)])
            story.append(table(rows))
            verdicts = ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in sens["acceptance"].items())
            story.append(Paragraph(
                f"Excluding {', '.join(sens['excluded_ports'])}: {sens['n_test']} test port-months, "
                f"{sens['n_positive']} elevated. {verdicts}. Overall: {sens['overall']}.", BODY))
    else:
        story.append(Paragraph(
            "<b>Data type: SYNTHETIC ONLY.</b> No public data snapshot was available to this run. "
            "Real-data retrospective validation is pending. Synthetic results demonstrate the "
            "pipeline only and are not a validation of real-world predictive performance.", BANNER))

    story.append(PageBreak())
    story.append(Paragraph(
        "<b>SYNTHETIC DATA - pipeline demonstration only.</b> The following section applies the "
        "same protocol to data produced by the seeded generator in "
        "<font face='Courier'>portwatch.synthetic</font>. It shows that the pipeline runs end to "
        "end. It is not evidence of real-world predictive performance.", BANNER))
    run_section(runs["synthetic"], story, "2. Synthetic-data pipeline run")

    story.append(Paragraph("3. Limitations", H2))
    for text in metrics["limitations"]:
        story.append(Paragraph(f"- {text}", BODY))
    story.append(Paragraph("4. Deviations from the protocol", H2))
    story.append(Paragraph(metrics["protocol_deviations"], BODY))

    doc = SimpleDocTemplate(str(path), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                            title="PortWatch retrospective validation report", author="Molla Al Rakib Hasan")
    doc.build(story)


LIMITATIONS = [
    "The label is a proxy. 'Elevated' means monthly TEU throughput at least 10 % above the port's "
    "own trailing 12-month average. It is not a measurement of vessel queues, berth or yard "
    "congestion, or shipment delay, and a congested port can show flat or falling throughput.",
    "Small sample. The public snapshot has 9 ports and 56 months (Jan 2019 - Aug 2023); the pooled "
    "test set has few elevated port-months, so all estimates are imprecise and port-months within "
    "a month are correlated.",
    "Regime shift. Training windows are dominated by the 2020-2021 import surge while the test "
    "span covers the 2022-2023 decline; base rates differ sharply between them.",
    "Not current. The public snapshot ends in August 2023. Scores exported from it are "
    "retrospective, not a live assessment of today's port conditions.",
    "Publication lag is ignored. Forecasts assume a month's data is available at month end; BTS "
    "data is published later, which would shorten real lead times.",
    "The dwell-time feature is a single national average for the top 25 container ports, not a "
    "port-level series, and the 2019 Seattle-Tacoma values are level-adjusted during ingestion.",
    "No independent review. The protocol was written before test results were computed, but it was "
    "not externally registered and the validation has not been independently replicated.",
]


README_START, README_END = "<!-- results:start -->", "<!-- results:end -->"


def write_markdown(metrics: dict) -> None:
    """Write reports/validation_summary.md and refresh the results block in README.md."""
    runs = metrics["runs"]
    parts = [f"# PortWatch validation summary\n\nGenerated {metrics['generated_at']} by "
             f"`{metrics['generated_by']}`. Do not edit by hand.\n"]
    if "public" in runs:
        parts.append("## Public data (retrospective validation)\n\n" + results_markdown(runs["public"]) + "\n")
    parts.append("## Synthetic data (pipeline demonstration only - not a validation of real-world "
                 "performance)\n\n" + results_markdown(runs["synthetic"]) + "\n")
    (REPORTS / "validation_summary.md").write_text("\n".join(parts), encoding="utf-8", newline="\n")

    readme = ROOT / "README.md"
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8")
    if README_START in text and README_END in text:
        block = results_markdown(runs.get("public", runs["synthetic"]))
        head, rest = text.split(README_START, 1)
        tail = rest.split(README_END, 1)[1]
        readme.write_text(f"{head}{README_START}\n{block}\n{README_END}{tail}", encoding="utf-8", newline="\n")


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    runs: dict[str, dict] = {}
    sensitivity = None
    if config.public_csv().exists():
        df, label = load_dataset("public")
        runs["public"] = run_validation(df, label)
        sensitivity = sensitivity_excluding_adjusted(df, label)
    df, label = load_dataset("synthetic")
    runs["synthetic"] = run_validation(df, label)

    metrics = {
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "generated_by": "scripts/build_validation_report.py",
        "portwatch_version": __version__,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "protocol": "docs/validation_protocol.md v1.0",
        "note": "The 'synthetic' run demonstrates the pipeline only and is not a validation of "
                "real-world predictive performance.",
        "headline": {k: headline(v) for k, v in runs.items()},
        "sensitivity_public_excluding_adjusted": sensitivity,
        "limitations": LIMITATIONS,
        "protocol_deviations": "None.",
        "runs": runs,
    }
    (REPORTS / "validation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    build_pdf(metrics, REPORTS / "validation_report.pdf")
    write_markdown(metrics)
    for name, run in runs.items():
        print(f"{name}: overall {run['overall']} - "
              + ", ".join(f"{c['id']}={'PASS' if c['passed'] else 'FAIL'}" for c in run["acceptance"]))
    print(f"wrote {REPORTS / 'validation_metrics.json'} and {REPORTS / 'validation_report.pdf'}")


if __name__ == "__main__":
    main()
