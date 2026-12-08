"""Streamlit dashboard. Run from the project folder: streamlit run app.py

Needs the files written by train.py (model, data/processed/latest_run.csv, reports/curves.json)."""
import io
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Patch

import core

st.set_page_config(page_title="FRIES: Forecast Reliability Intelligence & Evaluation System", layout="wide", initial_sidebar_state="expanded")

NAVY, SLATE, GRID, ACCENT = "#0b2540", "#5b6b7c", "#e8edf2", "#2563a8"
LEVEL_COL = {"High": "#2e8b6e", "Medium": "#d6a02a", "Low": "#c0443c"}
C_TRAIN, C_VAL = ACCENT, "#e07b39"
CURVES = core.BASE / "reports" / "curves.json"
METRICS = core.BASE / "reports" / "test_metrics.json"
COMPARISON = core.BASE / "reports" / "ensemble_comparison.csv"
MAP_H = 420          # map and table share this height
FIG_MARGINS = dict(left=0.14, right=0.97, top=0.88, bottom=0.2)   # same margins for every grid chart
_MAP = components.declare_component("city_map", path=str(core.BASE / "map_component"))   # map_component/ frontend; returns {id, city} on click

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c9d2dc", "axes.labelcolor": SLATE, "xtick.color": SLATE,
    "ytick.color": SLATE, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": NAVY, "legend.frameon": False})

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.hdr, .sec, .kpi, .note, .badge, .chip, .stMarkdown { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
.block-container { padding-top: 4.6rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }
.hdr { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem;
    border-bottom: 1px solid #dde3ea; padding-bottom: .9rem; margin-bottom: 1.1rem; }
.hdr h1 { font-size: 1.55rem; font-weight: 700; color: inherit; margin: 0; padding: 0; letter-spacing: -.01em; }
.hdr p { color: #5b6b7c; margin: .25rem 0 0; font-size: .92rem; }
.chip { background: #eaf0f7; color: #2563a8; border-radius: 999px; padding: .3rem .85rem;
        font-size: .8rem; font-weight: 600; white-space: nowrap; }
.kpi { background: rgba(127,127,127,.09); border: 1px solid rgba(127,127,127,.28); border-radius: 10px;
    padding: .8rem 1rem; margin-bottom: .5rem; min-height: 6.4rem; box-sizing: border-box; }
.kpi-l { font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; font-weight: 600; opacity: .65; }
.kpi-v { font-size: 1.55rem; font-weight: 700; line-height: 1.35; }
.kpi-s { font-size: .8rem; opacity: .65; }
h2, h3, h4 { font-weight: 600; letter-spacing: -.01em; }
button[data-baseweb="tab"] { font-weight: 600; }
section[data-testid="stSidebar"] { border-right: 1px solid #e1e7ee; }
.sec { font-size: .76rem; text-transform: uppercase; letter-spacing: .07em; color: #5b6b7c;
    font-weight: 600; margin: 1.3rem 0 .45rem; }
.badge { display: inline-block; padding: .14rem .65rem; border-radius: 999px; color: #fff;
        font-size: .78rem; font-weight: 600; }
.note { color: #5b6b7c; font-size: .85rem; }
</style>
"""

@st.cache_resource
def bundle():
    return core.load()


@st.cache_data(ttl=3600, show_spinner="Scoring forecast...")
def scored(source):
    """Forecast summary. `source` "live" fetches Open-Meteo; anything else reads the archived run."""
    b = bundle()
    if source == "live":
        df = core.ref_features(core.base_features(core.fetch_live(b.get("cities"))), b["ref"])
        return core.summarize(core.score(df, b), b)
    df = pd.read_csv(core.PROC / "latest_run.csv", parse_dates=["run_time", "forecast_valid_time"])
    return core.summarize(core.score(df, b), b)


def signed(d):
    return "0" if d == 0 else f"{d:+d}".replace("-", "\u2212")


def day_label(d, dates):
    dt = pd.Timestamp(dates[d]).strftime("%a %d %b") if d in dates else ""
    return f"Day {signed(d)} \u00b7 {dt}"


def badge(level):
    return f'<span class="badge" style="background:{LEVEL_COL[level]}">{level} confidence</span>'


def kpi(col, label, value, sub=""):
    sub_html = f'<div class="kpi-s">{sub or "&nbsp;"}</div>'
    col.markdown(f'<div class="kpi"><div class="kpi-l">{label}</div><div class="kpi-v">{value}</div>{sub_html}</div>',
                unsafe_allow_html=True)


def show_fig(fig, dpi=120):
    """Render at a fixed pixel size so grid charts line up."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    st.image(buf.getvalue())


def section(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def timeline_fig(c, sel_day):
    """Confidence bars for Day 0..10; diamonds mark observed values where available."""
    days = c["days"]
    x = np.array([d["day"] for d in days])
    conf = np.array([d["confidence"] for d in days])
    cols = [LEVEL_COL[d["level"]] for d in days]
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    for xi, ci, col in zip(x, conf, cols):
        ax.bar(xi, ci, width=0.72, color=col, zorder=2)
    if sel_day in x:
        i = int(np.where(x == sel_day)[0][0])
        ax.bar(x[i], conf[i], width=0.72, fill=False, edgecolor=NAVY, linewidth=2, zorder=4)
    obs = [(d["day"], 100 - d["actual"]) for d in days if "actual" in d]
    if obs:
        ax.scatter(*zip(*obs), marker="D", s=26, color=NAVY, zorder=5)
    ax.set_xticks(x); ax.set_xticklabels([signed(v) for v in x])
    ax.set_xlim(x.min() - 0.7, x.max() + 0.7); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Day relative to today (Day 0 = date of the forecast run)"); ax.set_ylabel("Confidence (%)")
    ax.grid(axis="x", visible=False)
    ax.text(x.min() - 0.5, 104, f"TODAY AND THE NEXT {int((x > 0).sum())} DAYS \u00b7 forecast", fontsize=7.5, color=SLATE, va="center")
    handles = [Patch(color=LEVEL_COL[k], label=k) for k in ("High", "Medium", "Low")]
    if obs:
        handles.append(Line2D([], [], marker="D", ls="", color=NAVY, markersize=5, label="Observed (100 \u2212 bust %)"))
    ax.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, bbox_to_anchor=(0.5, -0.42))
    fig.tight_layout()
    return fig


def forecast_tab(D, day, dates):
    rows = []
    for c in D["cities"]:
        d = next((x for x in c["days"] if x["day"] == day), None)
        if d:
            rows.append(dict(city=c["city"], lat=c["lat"], lon=c["lon"], confidence=d["confidence"],
                            bust_prob=d["bust_prob"], level=d["level"], actual=d.get("actual")))
    if not rows:
        st.info("No data for this day.")
        return
    df = pd.DataFrame(rows).sort_values("bust_prob", ascending=False).reset_index(drop=True)
    if st.session_state.get("city") not in set(df.city):
        st.session_state["city"] = df.city[0]            # riskiest city (df is sorted by bust_prob)

    k = st.columns(4)
    kpi(k[0], "Average confidence", f"{df.confidence.mean():.1f}%")
    kpi(k[1], "Least confident city", df.city[0], f"{df.confidence[0]:.1f}% confidence")
    kpi(k[2], "Cities at low confidence", f"{int((df.level == 'Low').sum())} of {len(df)}")
    kpi(k[3], "Typical bust rate", f"{D['base_rate']:.0%}")

    section(f"{day_label(day, dates)} \u00b7 forecast")
    left, right = st.columns([3, 2])
    with left:
        m = df[["city", "lat", "lon", "confidence", "level"]].copy()
        m["obs"] = ""   # key the map component may read
        click = _MAP(cities=m.to_dict("records"), colors=LEVEL_COL, selected=st.session_state["city"],
                    height=MAP_H, key="city_map", default=None)
        # the component repeats its last value; compare ids to spot a new click
        if click and click.get("id") != st.session_state.get("map_click_id"):
            st.session_state["map_click_id"] = click["id"]
            if click.get("city") in set(df.city):
                st.session_state["city"] = click["city"]
                st.rerun()
    with right:
        tbl = df[["city", "confidence", "level"]].rename(
            columns={"city": "City", "confidence": "Confidence (%)", "level": "Level"})
        cfg = {"Confidence (%)": st.column_config.ProgressColumn(
            "Confidence (%)", min_value=0, max_value=100, format="%.1f")}
        st.dataframe(tbl, hide_index=True, column_config=cfg, height=MAP_H)
        st.markdown('<div class="note">Confidence = 100 \u2212 predicted bust probability. A bust is a large temperature '
                    'or rain error. Level compares the day\'s risk with the typical bust rate.</div>',
                    unsafe_allow_html=True)

    section("City detail \u00b7 click a dot on the map or pick a city")
    city = st.selectbox("City", sorted(df.city), key="city", label_visibility="collapsed")   # shared with the map click handler
    c = next(x for x in D["cities"] if x["city"] == city)
    cd = next(x for x in c["days"] if x["day"] == day)
    a, b = st.columns([3, 2])
    with a:
        st.markdown(f"#### {city}: confidence, today and the next 10 days")
        fig = timeline_fig(c, day)
        show_fig(fig, dpi=110)
    with b:
        st.markdown(f"#### Risk factors \u00b7 {day_label(day, dates)}")
        st.markdown(badge(cd["level"]) + f"&nbsp; predicted bust probability {cd['bust_prob']:.1f}%",
                    unsafe_allow_html=True)
        for r in cd["reasons"]:
            st.markdown(f"- {r}")
        if not cd["reasons"]:
            st.write("No factor raises error risk above normal.")
        if "actual" in cd:
            m1, m2 = st.columns(2)
            kpi(m1, "Observed bust hours", f"{cd['actual']:.1f}%", f"predicted {cd['bust_prob']:.1f}%")
            if "temp_err" in cd:
                kpi(m2, "Mean error", f"{cd['temp_err']:.1f} \u00b0C", f"rain {cd['rain_err']:.2f} mm/h")

    with st.expander("Day-by-day detail"):
        t = pd.DataFrame([{
            "Day": signed(d["day"]), "Date": d["date"], "Confidence (%)": d["confidence"], "Level": d["level"],
            "Predicted bust (%)": d["bust_prob"], "Observed bust (%)": d.get("actual"),
            "Lead (days)": d.get("lead_day"), "Temp error (\u00b0C)": d.get("temp_err"), "Main risk factor": d["reasons"][0] if d["reasons"] else "-"}
            for d in c["days"]])
        st.dataframe(t, hide_index=True)


@st.cache_data
def curves():
    return json.loads(CURVES.read_text()) if CURVES.exists() else None


def draw(ax, x, c, xlabel, title, log=False, ticks=None, ylim=None):
    """Train/validation mean with a +/- 1 std band; `c` is one curves.json entry."""
    for key, col, lab in (("train", C_TRAIN, "training"), ("val", C_VAL, "validation")):
        m, sd = np.array(c[key]["mean"]), np.array(c[key]["std"])
        ax.plot(x, m, "o-", color=col, label=lab, lw=2, ms=4)
        ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.15)
    if log:
        ax.set_xscale("log")
    if ticks is not None:
        ax.set_xticks(x); ax.set_xticklabels(ticks)
    ax.set(xlabel=xlabel, ylabel="PR-AUC", title=title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.legend(loc="best", fontsize=8)


def learning_note(c, meta=None):
    """One-line verdict for a learning curve (thresholds are heuristics)."""
    tr, va = c["train"]["mean"][-1], c["val"]["mean"][-1]
    slope = c["val"]["mean"][-1] - c["val"]["mean"][-2]
    gap = tr - va
    r_tr, r_va = (meta or {}).get("learning_train_rate"), (meta or {}).get("learning_val_rate")
    if gap < -0.03:
        why = (f" The validation window has a higher bust rate ({r_va:.0%} vs {r_tr:.0%}), and PR-AUC rises with the "
            "base rate, so compare the curve shapes, not the levels.") if r_tr and r_va else \
            " The validation runs come later in time and can be easier or have a higher bust rate, so compare the curve shapes, not the levels."
        verdict = ("Validation scores above training because of a shift between the early and late runs, not because of "
                "a bug." + why + (" The validation curve is still rising, so more data would help." if slope > 0.005
                                    else " The validation curve has levelled off."))
    elif va < 0.5 and gap < 0.1:
        verdict = "High bias: both curves are low and close, so the model is too simple for this signal."
    elif gap > 0.15 and slope > 0.005:
        verdict = "High variance, and the validation score is still rising: more training data should help."
    elif gap > 0.15:
        verdict = "Overfits (large gap) and validation has flattened: regularise or simplify rather than add data."
    else:
        verdict = "Well fitted: small train-validation gap and validation has levelled off."
    return f"At {c['sizes'][-1]:,} rows: train {tr:.3f}, validation {va:.3f} (gap {gap:.3f}). {verdict}"


def validation_note(c):
    """Best validation value and the train-validation gap."""
    v = np.array(c["val"]["mean"]); t = np.array(c["train"]["mean"]); i = int(v.argmax())
    gap_end = t[-1] - v[-1]
    return (f"Best validation PR-AUC {v[i]:.3f} at {c['param']} = {c['values'][i]}. "
            f"Train-validation gap at the last value: {gap_end:.3f}. {c['note']}.")


def shared_ylim(items):
    """One y-range for a whole grid so charts can be compared by eye."""
    lo = min((np.array(c[k]["mean"]) - np.array(c[k]["std"])).min() for c in items for k in ("train", "val"))
    hi = max((np.array(c[k]["mean"]) + np.array(c[k]["std"])).max() for c in items for k in ("train", "val"))
    pad = 0.04 * (hi - lo)
    return max(0.0, lo - pad), min(1.0, hi + pad)


def chart_grid(items, make_axes, note):
    """Two charts per row."""
    ylim = shared_ylim(items)
    for i in range(0, len(items), 2):
        for col, c in zip(st.columns(2), items[i:i + 2]):
            with col:
                fig, ax = plt.subplots(figsize=(5.2, 3.3))
                fig.subplots_adjust(**FIG_MARGINS)
                make_axes(ax, c, ylim)
                show_fig(fig)
                st.caption(note(c))


def evaluation_section():
    """Test metrics (test_metrics.json) and model comparison (ensemble_comparison.csv), both written by train.py."""
    section("Test-set evaluation")
    if not METRICS.exists():
        st.info("No test metrics yet. Run `python train.py` to generate reports/test_metrics.json.")
    else:
        t = json.loads(METRICS.read_text())
        k = st.columns(4)
        kpi(k[0], "ROC-AUC", f"{t['roc_auc']:.3f}", f"lead-day baseline {t['roc_auc_lead_day_baseline']:.3f}")
        kpi(k[1], "PR-AUC", f"{t['pr_auc']:.3f}", f"no skill {t['base_rate_test']:.3f}")
        kpi(k[2], "Brier score", f"{t['brier']:.3f}", f"lead-day baseline {t['brier_lead_day_baseline']:.3f}")
        kpi(k[3], "F1", f"{t['f1']:.3f}", f"threshold {t['threshold']:.2f}")
        k = st.columns(4)
        kpi(k[0], "Precision", f"{t['precision']:.3f}", "share of alarms that were busts")
        kpi(k[1], "Recall", f"{t['recall']:.3f}", "share of busts caught")
        kpi(k[2], "Accuracy", f"{t['accuracy']:.3f}")
        kpi(k[3], "Test bust rate", f"{t['base_rate_test']:.1%}")
        (tn, fp), (fn, tp) = t["confusion_matrix"]   # sklearn layout: rows = actual, columns = predicted
        cm = pd.DataFrame([[f"{tn:,}", f"{fp:,}"], [f"{fn:,}", f"{tp:,}"]],
                        index=["Actual: no bust", "Actual: bust"], columns=["Predicted: no bust", "Predicted: bust"])
        st.caption(f"Deployed model: {t['model']}. Threshold chosen on the validation runs; scores on the held-out test runs.")
        st.dataframe(cm)

    section("Model comparison")
    if not COMPARISON.exists():
        st.info("No model comparison yet. Run `python train.py` to generate reports/ensemble_comparison.csv.")
    else:
        cmp = pd.read_csv(COMPARISON).rename(columns={"model": "Model", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "brier": "Brier"})
        st.dataframe(cmp, hide_index=True, column_config={c: st.column_config.NumberColumn(c, format="%.3f")
                                                        for c in ("ROC-AUC", "PR-AUC", "Brier")})
        st.caption("Cross-validated on a training subsample with time-ordered folds. Higher ROC-AUC / PR-AUC and lower Brier are better.")
    st.divider()


def diagnostics_tab():
    evaluation_section()
    C = curves()
    if C is None:
        st.info("No curves yet. Run `python curves.py` to generate reports/curves.json.")
        return
    m = C["meta"]
    st.markdown(
        "**Learning curves** show how the score changes as the model sees more training rows. **Validation curves** "
        "show how it changes as one hyperparameter goes from simple to complex. A big gap between the training and "
        "validation lines means overfitting; two low, close lines mean underfitting.")
    k = st.columns(4)
    kpi(k[0], "Metric", m["metric"])
    kpi(k[1], "Training rows sampled", f"{m['rows']:,}")
    kpi(k[2], "CV folds", f"{m['folds']}")
    kpi(k[3], "No-skill PR-AUC", f"{m['positive_rate']:.2f}")
    st.caption("Learning curves: train on random subsets of the earliest forecast runs, validate on the latest runs "
            f"({m.get('gap_runs', 10)}-run gap), band = std over 3 random subsets. "
            f"Validation curves: {m['folds']}-fold {m['cv']}, band = std over folds.")

    section("Learning curves")
    L = C["learning"]
    chart_grid(L, lambda ax, c, yl: draw(ax, c["sizes"], c, "training rows", c["model"], ylim=yl),
            lambda c: learning_note(c, m))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for c in L:
        ax.plot(c["sizes"], c["val"]["mean"], "o-", label=c["model"], lw=2, ms=4)
    ax.set(xlabel="training rows", ylabel="validation PR-AUC", title="Validation score by model")
    ax.legend(fontsize=8)
    fig.tight_layout(); show_fig(fig)

    section("Validation curves")
    chart_grid(C["validation"],
            lambda ax, c, yl: draw(ax, np.arange(len(c["values"])), c, c["param"], c["title"],
                                    ticks=[str(v) for v in c["values"]], ylim=yl),
            validation_note)


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.markdown("### Controls")
    source = st.sidebar.radio("Forecast source", ["Archived run", "Live forecast"])
    D, err = None, None
    try:
        D = scored("live" if source == "Live forecast" else "demo")   # "demo" = archived run
    except Exception as e:  # e.g. offline in live mode, or train.py not run
        err = e

    run = f"Run {D['run_time'][:16]} UTC" if D else "No forecast loaded"
    st.markdown(f'<div class="hdr"><div><h1>Forecast Reliability Intelligence &amp; Evaluation System (FRIES)</h1>'
                f'<p>Where and when weather forecasts are most likely to be wrong: today and the next 10 days.</p>'
                f'</div><div class="chip">{run}</div></div>', unsafe_allow_html=True)

    dates, day = {}, 0
    if D:
        dates = {x["day"]: x["date"] for c in D["cities"] for x in c["days"]}
        day = st.sidebar.select_slider("Day", options=sorted(dates), value=0 if 0 in dates else min(dates),
                                    format_func=lambda d: day_label(d, dates))
        st.sidebar.caption("Day 0 is today: the date of the latest forecast run. Positive days are the forecast ahead.")
        trained_h = bundle().get("horizon_hours")
        if source == "Live forecast" and trained_h and trained_h < core.LIVE_DAYS * 24:
            st.sidebar.warning(f"The model was trained on Day 0 to +{(trained_h - 1) // 24} only. Later live days reuse "
                            "the last trained day's statistics. Re-download 264 h runs and retrain to learn them.")
        st.sidebar.download_button("Download JSON", json.dumps(D, indent=1), "confidence.json", "application/json")

    tab_f, tab_d = st.tabs(["Forecast confidence", "Model diagnostics"])
    with tab_f:
        if D:
            forecast_tab(D, day, dates)
        else:
            st.error(f"Could not load forecast: {err}")
    with tab_d:
        diagnostics_tab()


main()
