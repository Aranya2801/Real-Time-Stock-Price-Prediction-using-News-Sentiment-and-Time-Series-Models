Test period: 2018-01-08 to 2025-08-28 (1994 days)

Forecast accuracy (bp = basis points of daily log return; DM test vs zero forecast)

| model | rmse_bp | mae_bp | r2_oos_pct | hit_rate_pct | dm_p | pt_p |
|---|---:|---:|---:|---:|---:|---:|
| zero | 154.744 | 114.704 | 0.000 |  |  |  |
| mean | 154.765 | 114.689 | -0.028 | 50.288 | 0.692 | 0.745 |
| arima | 155.013 | 114.801 | -0.349 | 50.953 | 0.911 | 0.107 |
| ridge[price] | 154.934 | 114.776 | -0.246 | 51.041 | 0.962 | 0.088 |
| ridge[price+sent] | 154.774 | 114.592 | -0.039 | 52.031 | 0.582 | 0.000 |
| hgb[price] | 155.554 | 115.213 | -1.050 | 49.887 | 0.999 | 0.708 |
| hgb[price+sent] | 155.380 | 114.991 | -0.824 | 51.743 | 0.993 | 0.002 |
| lstm[price] | 155.187 | 115.005 | -0.574 | 49.737 | 1.000 | 0.799 |
| lstm[price+sent] | 154.858 | 114.696 | -0.148 | 51.166 | 0.786 | 0.028 |
| ridge[sent] | 154.485 | 114.457 | 0.333 | 52.470 | 0.001 | 0.000 |

Does sentiment help? (Clark-West test, price-only vs price+sentiment)

| family | mse_reduction_pct | cw_stat | cw_p |
|---|---:|---:|---:|
| ridge | 0.2068 | 3.3760 | 0.0004 |
| hgb | 0.2240 | 3.4338 | 0.0003 |
| lstm | 0.4230 | 5.4596 | 0.0000 |

Long/short by sign of forecast, 5 bp costs

| index | ann_return_pct | ann_vol_pct | sharpe | sharpe_se | sharpe_gross | max_dd_pct | turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| buy&hold | -5.96 | 15.55 | -0.32 | 0.36 |  | -66.56 | 0.00 |
| mean | -8.04 | 15.54 | -0.46 | 0.36 | -0.46 | -62.94 | 0.00 |
| arima | -6.96 | 12.28 | -0.53 | 0.36 | 0.36 | -58.93 | 0.87 |
| ridge[price] | -8.45 | 13.69 | -0.58 | 0.36 | -0.13 | -61.00 | 0.48 |
| ridge[price+sent] | 1.09 | 12.54 | 0.15 | 0.36 | 0.79 | -30.84 | 0.64 |
| hgb[price] | -13.55 | 12.85 | -1.07 | 0.36 | -0.36 | -72.86 | 0.72 |
| hgb[price+sent] | -3.05 | 12.49 | -0.19 | 0.36 | 0.60 | -44.95 | 0.77 |
| lstm[price] | -8.14 | 13.60 | -0.56 | 0.36 | -0.25 | -58.70 | 0.33 |
| lstm[price+sent] | -2.57 | 12.63 | -0.14 | 0.36 | 0.39 | -37.09 | 0.53 |
| ridge[sent] | 8.44 | 12.33 | 0.72 | 0.36 | 1.36 | -28.59 | 0.63 |

Market-neutral (cross-sectional), 5 bp costs

| index | ann_return_pct | ann_vol_pct | sharpe | sharpe_se | sharpe_gross | max_dd_pct | turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| arima | -11.06 | 11.41 | -0.97 | 0.36 | 0.18 | -60.44 | 1.04 |
| ridge[price] | -8.48 | 11.29 | -0.73 | 0.36 | -0.13 | -53.43 | 0.54 |
| ridge[price+sent] | 1.66 | 11.33 | 0.20 | 0.36 | 0.95 | -34.70 | 0.67 |
| hgb[price] | -14.66 | 11.36 | -1.34 | 0.36 | -0.49 | -72.82 | 0.76 |
| hgb[price+sent] | -4.84 | 11.41 | -0.38 | 0.36 | 0.49 | -45.39 | 0.78 |
| lstm[price] | -10.46 | 11.61 | -0.89 | 0.36 | -0.39 | -61.91 | 0.46 |
| lstm[price+sent] | 3.11 | 11.32 | 0.33 | 0.36 | 0.95 | -21.20 | 0.55 |
| ridge[sent] | 8.32 | 11.14 | 0.77 | 0.36 | 1.54 | -20.00 | 0.68 |
