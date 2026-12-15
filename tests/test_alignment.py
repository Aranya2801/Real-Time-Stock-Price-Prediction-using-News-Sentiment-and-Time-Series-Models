import pandas as pd

from stocksent.sentiment.align import assign_sessions, daily_sentiment

DAYS = pd.bdate_range("2024-03-04", "2024-03-15")  # Mon 4th .. Fri 15th


def _news(*stamps):
    return pd.DataFrame({"timestamp": pd.to_datetime(list(stamps), format="mixed"), "ticker": "X", "headline": "h"})


def test_cutoff_boundaries():
    n = _news("2024-03-05 09:00", "2024-03-05 15:59:59", "2024-03-05 16:00", "2024-03-05 23:00")
    s = assign_sessions(n, DAYS, "cutoff")
    assert list(s.dt.day) == [5, 5, 6, 6]


def test_weekend_news_goes_to_monday():
    n = _news("2024-03-08 18:00", "2024-03-09 12:00", "2024-03-10 22:00")
    s = assign_sessions(n, DAYS, "cutoff")
    assert list(s.dt.day) == [11, 11, 11]


def test_after_last_close_is_dropped():
    s = assign_sessions(_news("2024-03-15 17:00"), DAYS, "cutoff")
    assert s.isna().all()


def test_calendar_mode_attaches_to_previous_row():
    # headline dated Tue 5th predicts Tuesday's return, which lives on Monday's row
    s = assign_sessions(_news("2024-03-05 18:00"), DAYS, "calendar")
    assert s.iloc[0] == pd.Timestamp("2024-03-04")


def test_daily_features_use_only_past_news():
    prices = pd.DataFrame({"date": DAYS, "ticker": "X", "close": 100.0})
    scored = _news("2024-03-05 10:00", "2024-03-05 17:00").assign(score=[1.0, -1.0])
    f = daily_sentiment(scored, prices).set_index("date")
    assert f.loc["2024-03-05", "sent_mean"] == 1.0
    assert f.loc["2024-03-06", "sent_mean"] == -1.0
    assert f.loc["2024-03-04", "sent_log_n"] == 0.0
