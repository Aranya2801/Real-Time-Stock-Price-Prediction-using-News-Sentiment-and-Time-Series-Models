# Real-time stock price prediction using news sentiment and time-series models

Does the tone of today's headlines help predict tomorrow's stock return, once you are careful about timing and test the result properly?

This repo is my attempt to answer that without fooling myself. It has a leak-free pipeline from raw headlines to daily features, six forecasting models (from a zero forecast up to an LSTM), each run with and without sentiment, walk-forward evaluation with the statistical tests the forecasting literature uses, a cost-aware backtest, and an online predictor with a small HTTP API that produces the same numbers live as in the backtest.

The experiments run on a simulated market where I set exactly how much the news is worth. That sounds like a step back from real data, but it is the only way to check whether a method finds an effect that is there and ignores one that isn't. Everything also runs on real prices and headlines (see [Running on real data](#running-on-real-data)).

## Findings

1. Getting the timestamp wrong is worth more than any model. If headlines are matched to the return of the same calendar day (the setup used by the popular Kaggle DJIA-news dataset and many notebooks built on it), a ridge regression scores a 64.6% directional hit rate and a net Sharpe ratio of 7.9 on a market where news has no predictive power at all. With correct timing the same model is at 49.6%.
2. When the effect is real, the gain is small but measurable. With a planted effect of b = 0.08, adding sentiment improved every model family over its price-only version (Clark-West p < 0.001 for ridge, gradient boosting and the LSTM). Only one model beat the plain zero forecast in squared error: ridge on sentiment features alone, with an out-of-sample R² of 0.33%.
3. More model was worse. The LSTM and gradient boosting did worse than ridge on the same features. Price-only models lost to the zero forecast, because in this market past prices carry no signal and the models fit noise.
4. Costs take about half. At 5 bp per unit of turnover, the best strategy's Sharpe drops from 1.36 gross to 0.72 net.
5. The standard test over-rejects here. With no effect (and GARCH volatility with Student-t shocks), the Clark-West test at the 5% level rejected in 9 to 17% of simulated markets for test periods of 2 to 8 years. A single p = 0.04 from one backtest is weaker evidence than it looks.
6. You need years of data. After correcting for that size distortion, detecting b = 0.05 (an R² of about 0.25%) at least half the time takes about 8 years of daily data on four stocks.

## How it works

```
headlines.csv ──► score (lexicon or FinBERT) ──► assign to trading session ──► daily sentiment features ─┐
                                                 (16:00 ET cutoff)                                        ├─► panel ──► walk-forward ──► tests, backtest
prices.csv ─────► returns, volatility, momentum, RSI, volume ────────────────────────────────────────────┘                │
                                                                                                                          ▼
                                                      live bars + headlines ──► OnlinePredictor ──► FastAPI /predict
```

### Timing

The row for stock i on day t holds what is known at the 16:00 ET close of day t. Its target is the log return from close t to close t+1. A headline can feed row t only if it was published before close t. A headline at 17:30 on Monday goes into Tuesday's row, weekend news goes into Monday's, and a headline stamped exactly 16:00:00 counts as after the close.

Many free news datasets have dates without times. For those, the loader puts the headline at 12:00, which only lets it predict the next day. Assuming 23:59 would be the leaky choice.

`tests/test_no_lookahead.py` enforces this. It scrambles all prices and headlines after a date D, rebuilds everything, and checks that no feature and no forecast for any date up to D changes. It runs for every model, including ARIMA and the LSTM.

### Sentiment

There are two scorers, and both return a score in [-1, 1] per headline:

* `lexicon`: my own finance word list (100 words) with negation handling. It scores 60k headlines in a fraction of a second, which is what the simulation experiments need.
* `finbert`: [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert), scored as p(positive) - p(negative). Scores are cached on disk by a hash of the text, so a second run only pays for headlines it hasn't seen.

Per stock and day these become six features: mean score, net share of positive minus negative headlines, log headline count, a count-weighted exponentially decayed average (half-life 3 days), the "shock" of today's tone against that average, and abnormal news volume.

### Models

| name | what it is | features |
|---|---|---|
| `zero` | random walk, forecasts a 0 return | none |
| `mean` | historical mean of training returns | none |
| `arima` | ARIMA(1,0,1) per stock, refit each period | own returns |
| `ridge` | pooled ridge regression, alpha by CV | price, sent, or both |
| `hgb` | histogram gradient boosting, shallow and regularised | price or both |
| `lstm` | one-layer LSTM over the last 20 days, early stopping | price or both |

The price features are 1, 2, 3, 5 and 21-day returns, 5 and 21-day volatility and their ratio, RSI(14), distance from the 20-day average, volume z-score and the equal-weight market return. Training targets are winsorised at 5 standard deviations; evaluation targets never are.

### Evaluation

Walk-forward with an expanding window: train on everything so far, forecast the next 63 trading days, refit, repeat. The first two years are training only.

Errors on the same day are strongly correlated across stocks, so every test first averages losses across stocks for each day and then runs on that daily series with a Newey-West variance. Treating every stock-day as independent would overstate the evidence by roughly the number of stocks.

* out-of-sample R² against the zero forecast (Campbell and Thompson 2008)
* Diebold-Mariano test with the Harvey-Leybourne-Newbold correction, against the zero forecast
* Clark-West test for nested models (price-only vs price+sentiment). This is the right test for "does adding X help", where DM is undersized
* Pesaran-Timmermann test of directional accuracy, so that a 53% hit rate in a market that went up 53% of days isn't counted as skill
* backtest: long or short each stock by the sign of its forecast, equal weight, costs on turnover; also a market-neutral version. Sharpe standard errors follow Lo (2002).

## Results

All numbers come from `reports/` and are reproduced by the commands below. The market has 4 stocks over 10 years (2,520 trading days), GARCH(1,1) volatility with Student-t shocks, a common market factor, about 5 informative and 1.5 "shares jump x%" headlines per stock per day, and a true news effect of b = 0.08 (`configs/synthetic.toml`). The test period is 1,994 days.

### Forecast accuracy

| model | RMSE (bp) | R² oos (%) | hit rate (%) | DM p | PT p |
|---|---:|---:|---:|---:|---:|
| zero | 154.74 | 0.00 | | | |
| mean | 154.77 | -0.03 | 50.3 | 0.69 | 0.75 |
| arima | 155.01 | -0.35 | 51.0 | 0.91 | 0.11 |
| ridge[price] | 154.93 | -0.25 | 51.0 | 0.96 | 0.09 |
| ridge[price+sent] | 154.77 | -0.04 | 52.0 | 0.58 | <0.001 |
| ridge[sent] | 154.49 | 0.33 | 52.5 | 0.001 | <0.001 |
| hgb[price] | 155.55 | -1.05 | 49.9 | 1.00 | 0.71 |
| hgb[price+sent] | 155.38 | -0.82 | 51.7 | 0.99 | 0.002 |
| lstm[price] | 155.19 | -0.57 | 49.7 | 1.00 | 0.80 |
| lstm[price+sent] | 154.86 | -0.15 | 51.2 | 0.79 | 0.03 |

![out-of-sample R²](reports/synthetic/r2_oos.png)

### Does sentiment help? (Clark-West, price-only vs price+sentiment)

| family | MSE reduction (%) | CW stat | p |
|---|---:|---:|---:|
| ridge | 0.21 | 3.38 | 0.0004 |
| hgb | 0.22 | 3.43 | 0.0003 |
| lstm | 0.42 | 5.46 | <0.0001 |

### Backtest (sign strategy, 5 bp costs)

| strategy | ann. return (%) | Sharpe net | Sharpe gross | max DD (%) | daily turnover |
|---|---:|---:|---:|---:|---:|
| buy & hold | -5.96 | -0.32 | | -66.6 | 0 |
| ridge[price] | -8.45 | -0.58 | -0.13 | -61.0 | 0.48 |
| ridge[price+sent] | 1.09 | 0.15 | 0.79 | -30.8 | 0.64 |
| ridge[sent] | 8.44 | 0.72 | 1.36 | -28.6 | 0.63 |
| lstm[price+sent] | -2.57 | -0.14 | 0.39 | -37.1 | 0.53 |

The standard error on every Sharpe ratio here is about 0.36, so only the gap between the best and worst rows is clearly outside noise. Buy & hold lost money because this simulated market happened to drift down. The market-neutral version, which removes that drift, tells the same story (`reports/synthetic/results.md`).

![equity curves](reports/synthetic/equity_curves.png)

### Leakage

Same data, same models; only the rule for which day a headline belongs to changes.

| true effect | alignment | model | hit rate (%) | R² oos (%) | Sharpe net |
|---:|---|---|---:|---:|---:|
| 0 | cutoff | ridge[price+sent] | 49.6 | -0.39 | -1.07 |
| 0 | calendar | ridge[price+sent] | 64.6 | 9.28 | 7.88 |
| 0.08 | cutoff | ridge[price+sent] | 52.0 | -0.04 | 0.15 |
| 0.08 | calendar | ridge[price+sent] | 63.9 | 10.26 | 7.92 |

![leakage](reports/leakage/leakage.png)

The calendar rule picks up headlines like "Northwind shares jump 3.1%" that were written during the very session being predicted. The size of the illusion depends on how many such headlines there are (1.5 per stock per day here), but the direction doesn't: any dataset with daily news timestamps and same-day labels has this problem. A real effect doesn't make the leak smaller; the leaky numbers are almost the same with b = 0 and b = 0.08.

### How much data do you need?

1,000 simulated markets: 30 per cell for each effect size, 130 per cell for b = 0, and test periods of 2, 4, 8 and 16 years after 2 years of training. Each market goes through ridge[price] vs ridge[price+sent] and a Clark-West test.

![power curves](reports/power/power_curves.png)

| b | 2 yrs | 4 yrs | 8 yrs | 16 yrs |
|---:|---:|---:|---:|---:|
| 0 (nominal test) | 14.6% | 9.2% | 16.9% | 5.4% |
| 0.03 | 7% | 13% | 33% | 53% |
| 0.05 | 3% | 23% | 57% | 97% |
| 0.08 | 33% | 80% | 93% | 100% |
| 0.12 | 77% | 100% | 100% | 100% |

The first row is how often the test rejects at p < 0.05 when there is nothing to find, which should be 5%. The other rows are size-adjusted power: the share of markets where the CW statistic exceeds the 95th percentile of its no-effect distribution for the same sample length. For scale, b = 0.05 means a perfect forecaster would have an R² of 0.25% on the stock-specific part of returns.

## Running it

Python 3.11 or newer. The commands work the same in PowerShell, cmd and bash.

```bash
git clone https://github.com/Aranya2801/Real-Time-Stock-Price-Prediction-using-News-Sentiment-and-Time-Series-Models.git
cd Real-Time-Stock-Price-Prediction-using-News-Sentiment-and-Time-Series-Models
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest                          # 25 tests, under 10 seconds
```

Reproduce the results:

```bash
python -m stocksent run -c configs/synthetic.toml       # main comparison, ~2 min
python -m stocksent leakage -c configs/synthetic.toml --out reports/leakage
python -m stocksent power --out reports/power           # 20-30 min on 2 cores, resumable
```

The online predictor and the API:

```bash
# stream the last 60 days through the live predictor and compare with batch forecasts
python -m stocksent replay -c configs/synthetic.toml --days 60
#   -> 240 forecasts compared; max |online - batch| = 1.44e-08

python -m stocksent train -c configs/synthetic.toml --model ridge --features sent --save models/model.pkl
python -m stocksent serve --model models/model.pkl
```

Then push bars and headlines as they arrive and ask for forecasts:

```bash
curl -X POST localhost:8000/bars -H "content-type: application/json" \
     -d '{"ticker":"NWD","date":"2026-03-02","close":51.2,"volume":1200000}'
curl -X POST localhost:8000/news -H "content-type: application/json" \
     -d '{"ticker":"NWD","timestamp":"2026-03-03T09:40:00","headline":"Northwind raises full-year guidance"}'
curl localhost:8000/predict/NWD
```

The online predictor does not have its own feature code. It keeps a rolling buffer and calls the same functions the backtest uses, then takes the last row. That is slower than incremental updates but cannot drift out of sync with training, and the `replay` command (and a test) checks that it doesn't.

### Browser demo

`demo/streamlit_app.py` runs a smaller version of the main comparison in the browser. It has sliders for the news effect b, years of data, the seed and trading costs, plus a switch between correct and same-day headline timing. To fit a free hosting tier it uses the lexicon scorer, ridge and gradient boosting, and leaves out FinBERT, ARIMA and the LSTM.

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

## Running on real data

You need a price file and a headline file:

```bash
pip install yfinance
python -m stocksent fetch-prices AAPL MSFT NVDA AMZN GOOGL META --start 2015-01-01 --out data/real/prices.csv
```

For headlines, any CSV with a timestamp, ticker and headline column works. [FNSPID](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) (Dong et al., 2024) has headlines for S&P 500 stocks from 1999 to 2023, and `configs/real.toml` already has its column names. Then:

```bash
python -m stocksent run -c configs/real.toml
python -m stocksent leakage -c configs/real.toml --out reports/real_leakage
```

FinBERT scoring is the slow step on a CPU, so a large news file takes a while the first time. After that the cache makes re-runs fast.

On real data I would expect the forecast-level gains to be even smaller than in the simulation. Effects published in the literature are mostly at b < 0.05, and much of the news is already in the price by the time it is published. The power table above says how long a sample you need before any answer means much.

## Limitations

* The simulator is mine and the headline templates are simple, so the lexicon scorer does better on them than it would on real news. That is acceptable for testing the pipeline and the statistics, but it says nothing about how good the lexicon is on real text.
* The backtest trades at the same close used for the features. In practice you trade a few minutes earlier or at the next open; the cost parameter is the crude way to account for that.
* The online predictor forecasts once a day at the close. Headlines that arrive after the close are held for the next session, the same as in training. Intraday updating would need intraday prices and a different target.
* Four stocks is a small cross-section. More stocks mean more power, but also more correlated errors, which the tests handle by averaging across stocks per day.

## Repository layout

```
stocksent/
  data/            loaders for prices and news, yfinance download, market simulator
  sentiment/       lexicon and FinBERT scorers, session alignment, daily features
  features.py      price features, target, panel
  models/          zero, mean, ARIMA, ridge, gradient boosting, LSTM
  evaluation/      walk-forward, DM / CW / PT tests, backtest
  experiments/     compare, leakage, power
  stream.py        online predictor and replay
  api.py           FastAPI app
  cli.py           python -m stocksent ...
configs/           synthetic.toml, real.toml
reports/           tables (md, json, csv) and figures from the runs above
tests/             alignment, no-lookahead, metrics, backtest, streaming, API
demo/              Streamlit app for the browser demo
```

## References

* Clark, T. E. and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics* 138(1), 291-311.
* Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3), 253-263.
* Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting* 13(2), 281-291.
* Pesaran, M. H. and Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics* 10(4), 461-465.
* Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample: can anything beat the historical average? *Review of Financial Studies* 21(4), 1509-1531.
* Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal* 58(4), 36-52.
* Tetlock, P. C. (2007). Giving content to investor sentiment: the role of media in the stock market. *Journal of Finance* 62(3), 1139-1168.
* Araci, D. (2019). FinBERT: financial sentiment analysis with pre-trained language models. [arXiv:1908.10063](https://arxiv.org/abs/1908.10063).
* Dong, Z., Fan, X. and Peng, Z. (2024). FNSPID: a comprehensive financial news dataset in time series. [arXiv:2402.06698](https://arxiv.org/abs/2402.06698).

## License

MIT, see [LICENSE](LICENSE).
