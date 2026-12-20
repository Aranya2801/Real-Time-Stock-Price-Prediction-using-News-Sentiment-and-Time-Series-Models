"""Browser demo: run the walk-forward experiment on a simulated market.

Runs the same code as `python -m stocksent run`, cut down so it fits a free
Streamlit Cloud instance: lexicon scorer instead of FinBERT, ridge and gradient
boosting instead of the LSTM.

    streamlit run demo/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from stocksent.evaluation.backtest import buy_and_hold, run_backtest
from stocksent.evaluation.metrics import forecast_table, sentiment_gain_table
from stocksent.evaluation.walkforward import walk_forward
from stocksent.pipeline import load_config, load_data, make_panel, score_news
from stocksent.sentiment.align import assign_sessions
from stocksent.sentiment.lexicon import score_text

SPECS = [("zero", "price"), ("ridge", "price"), ("ridge", "price+sent"), ("ridge", "sent"),
         ("hgb", "price"), ("hgb", "price+sent")]
LABELS = ["ridge[price]", "ridge[price+sent]", "ridge[sent]", "hgb[price]", "hgb[price+sent]"]
NAMES = {
    "ridge[price]": "Ridge, prices only",
    "ridge[price+sent]": "Ridge, prices + sentiment",
    "ridge[sent]": "Ridge, sentiment only",
    "hgb[price]": "Gradient boosting, prices only",
    "hgb[price+sent]": "Gradient boosting, prices + sentiment",
}
ALIGN = {"Correct (16:00 ET cutoff)": "cutoff", "Same calendar day (leaky)": "calendar"}

st.set_page_config(page_title="stocksent: does news predict returns?", layout="wide")


@st.cache_data(show_spinner=False, max_entries=24)
def simulate_and_score(effect: float, years: int, seed: int):
    cfg = load_config(ROOT / "configs" / "synthetic.toml")
    cfg["synthetic"].update(effect=effect, n_days=252 * years, seed=seed)
    prices, news = load_data(cfg)
    return cfg, prices, score_news(news, cfg)


@st.cache_data(show_spinner=False, max_entries=24)
def run_experiment(effect: float, years: int, seed: int, align: str):
    cfg, prices, scored = simulate_and_score(effect, years, seed)
    panel = make_panel(prices, scored, cfg, align=align)
    ev = cfg["eval"]
    return walk_forward(panel, SPECS, ev["min_train"], ev["step"], ev["embargo"])


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Market")
    effect = st.slider("True news effect b", 0.0, 0.15, 0.08, 0.01,
                       help="Correlation between today's news state and tomorrow's return. "
                            "0 means headlines carry no information about the future.")
    years = st.slider("Years of daily data", 4, 10, 10,
                      help="The first two years are used for training only.")
    seed = st.number_input("Random seed", 0, 9999, 7, help="Change it to draw a different market.")
    st.header("Evaluation")
    align_label = st.radio("Headline timing", list(ALIGN))
    cost = st.slider("Trading cost (bp per unit of turnover)", 0.0, 20.0, 5.0, 0.5)
    st.caption("Four simulated stocks, refit every quarter, one-day embargo between train and test.")

align = ALIGN[align_label]

st.title("Does today's news predict tomorrow's return?")
REPO = "https://github.com/Aranya2801/Real-Time-Stock-Price-Prediction-using-News-Sentiment-and-Time-Series-Models"
st.write(
    f"This runs the walk-forward experiment from the [repository]({REPO}) "
    "on a simulated market where you set how much the news is worth. Pick a value of b, "
    "then switch the headline timing to see how a one-day alignment mistake makes a useless "
    "signal look like a money printer."
)

with st.spinner("Simulating headlines and running the walk-forward (about 10 s the first time)..."):
    preds = run_experiment(effect, years, int(seed), align)

ft = forecast_table(preds, LABELS)
sg = sentiment_gain_table(preds, bases=("ridge", "hgb"))
bts = {m: run_backtest(preds, m, cost) for m in LABELS}

if align == "calendar":
    st.warning("Leaky timing: headlines are matched to the return of their own calendar day, so reports "
               "like \"shares of X fall 3%\" are used to predict that same fall. Any skill you see below "
               "comes from the timestamp mistake, not from the model.")

# ---------------------------------------------------------------- headline numbers
best = "ridge[sent]" if effect > 0 else "ridge[price+sent]"
c1, c2, c3, c4 = st.columns(4)
c1.metric("Directional hit rate", f"{ft.loc['ridge[price+sent]', 'hit_rate_pct']:.1f}%",
          help="Ridge, prices + sentiment. 50% is a coin flip.")
c2.metric("Out-of-sample R² vs zero forecast", f"{ft.loc['ridge[price+sent]', 'r2_oos_pct']:.2f}%",
          help="Ridge, prices + sentiment. Negative means worse than always predicting zero.")
c3.metric("Sharpe after costs", f"{bts['ridge[price+sent]']['sharpe']:.2f}",
          delta=f"{bts['ridge[price+sent]']['sharpe'] - bts['ridge[price+sent]']['sharpe_gross']:.2f} from costs",
          delta_color="off", help="Long/short by the sign of the ridge (prices + sentiment) forecast.")
c4.metric("Test period", f"{preds['date'].nunique()} days",
          help=f"{preds['date'].min().date()} to {preds['date'].max().date()}")

tab_res, tab_time, tab_head, tab_about = st.tabs(
    ["Results", "How the timing works", "Score a headline", "About"])

# ---------------------------------------------------------------- results
with tab_res:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Growth of $1, long/short by forecast sign, after costs")
        eq = pd.DataFrame({NAMES[m]: (1 + bts[m]["daily"]).cumprod() for m in
                           ["ridge[price]", "ridge[price+sent]", "hgb[price+sent]"]})
        eq["Buy and hold (equal weight)"] = (1 + buy_and_hold(preds)["daily"]).cumprod()
        st.line_chart(eq, height=360)
    with right:
        st.subheader("Does adding sentiment help?")
        st.caption("Clark-West test of each price-only model against the same model with sentiment added.")
        if len(sg):
            t = pd.DataFrame({
                "Model": [{"ridge": "Ridge", "hgb": "Gradient boosting"}[f] for f in sg.index],
                "MSE reduction": [f"{v:.3f}%" for v in sg["mse_reduction_pct"]],
                "p-value": [fmt_p(p) for p in sg["cw_p"]],
            })
            st.dataframe(t, hide_index=True, width="stretch")
        st.caption("With b = 0 and correct timing, p-values below 0.05 still turn up more often than 5% "
                   "of the time. The power study in the repo measures by how much.")

    st.subheader("All models")
    tbl = pd.DataFrame({
        "Model": [NAMES[m] for m in LABELS],
        "Hit rate (%)": ft.loc[LABELS, "hit_rate_pct"].round(2).to_numpy(),
        "R² vs zero (%)": ft.loc[LABELS, "r2_oos_pct"].round(3).to_numpy(),
        "RMSE (bp)": ft.loc[LABELS, "rmse_bp"].round(1).to_numpy(),
        "Sharpe gross": [round(bts[m]["sharpe_gross"], 2) for m in LABELS],
        "Sharpe net": [round(bts[m]["sharpe"], 2) for m in LABELS],
        "Max drawdown (%)": [round(bts[m]["max_dd_pct"], 1) for m in LABELS],
    })
    st.dataframe(tbl, hide_index=True, width="stretch")
    if effect > 0 and align == "cutoff":
        r2 = ft.loc[best, "r2_oos_pct"]
        st.write(f"Even with a real effect, the gain is small: the sentiment-only ridge reaches an R² of "
                 f"{r2:.2f}% against the zero forecast. Daily returns are mostly noise, so a fraction of a "
                 f"percent is about as good as it gets.")

# ---------------------------------------------------------------- timing
with tab_time:
    st.write("Each row of the panel holds what is known at the 16:00 ET close of day t, and its target is "
             "the return from close t to close t+1. Here are some simulated headlines for one stock, with the "
             "trading day each rule attaches them to.")
    cfg, prices, scored = simulate_and_score(effect, years, int(seed))
    tk = prices["ticker"].iloc[0]
    days = pd.DatetimeIndex(prices.loc[prices["ticker"] == tk, "date"].unique()).sort_values()
    mid = days[len(days) // 2]
    sample = scored[(scored["ticker"] == tk) & (scored["timestamp"] >= mid)
                    & (scored["timestamp"] < mid + pd.Timedelta(days=3))].head(14)
    view = pd.DataFrame({
        "Published": sample["timestamp"].dt.strftime("%a %Y-%m-%d %H:%M"),
        "Headline": sample["headline"],
        "Score": sample["score"].round(2),
        "Correct row": assign_sessions(sample, days, "cutoff").dt.strftime("%a %m-%d").to_numpy(),
        "Leaky row": assign_sessions(sample, days, "calendar").dt.strftime("%a %m-%d").to_numpy(),
    })
    st.dataframe(view, hide_index=True, width="stretch")
    st.write("Look for headlines such as \"shares of ... jump 3%\". They describe a price move that has already "
             "happened. Under the leaky rule they land on the row whose target is that same move, so the model "
             "learns to read the answer off the news.")

# ---------------------------------------------------------------- scorer
with tab_head:
    st.write("The demo uses the repo's finance lexicon scorer, which handles negation (\"no growth\") and "
             "returns a score between -1 and 1. Real runs can swap in FinBERT.")
    text = st.text_input("Headline", "Acme beats estimates and raises full-year guidance")
    if text.strip():
        s = score_text(text)
        st.metric("Lexicon score", f"{s:+.2f}",
                  delta="positive" if s > 0.05 else "negative" if s < -0.05 else "neutral", delta_color="off")

# ---------------------------------------------------------------- about
with tab_about:
    st.write(
        "Why a simulated market? On real data nobody knows the right answer, so you can't tell whether a "
        "method found an effect that is there or fitted noise. Here returns follow a GARCH process with "
        "Student-t shocks, and tomorrow's return loads on today's news state with weight b. Informative "
        "headlines are published before the close. Reactive ones (\"X shares jump 3%\") are written during "
        "and after the session about moves that already happened."
    )
    st.write("What this demo leaves out compared with the full repo: FinBERT scoring, the ARIMA and LSTM "
             "models, the power study, real price and headline data, and the FastAPI live predictor. "
             "See the README for how to run those.")
    rep = ROOT / "reports"
    cols = st.columns(2)
    if (rep / "leakage" / "leakage.png").exists():
        cols[0].image(str(rep / "leakage" / "leakage.png"), caption="Leakage experiment (full run)")
    if (rep / "power" / "power_curves.png").exists():
        cols[1].image(str(rep / "power" / "power_curves.png"), caption="Power study (full run)")

st.caption(f"Ran {len(SPECS) - 1} models on {preds['ticker'].nunique()} stocks, "
           f"{np.round(len(preds) / 1000, 1)}k out-of-sample forecasts.")
