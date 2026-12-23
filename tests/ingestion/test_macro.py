import pandas as pd

from src.ingestion.macro import fetch_macro_table, fetch_series, save_macro_table

VIX_CSV = "observation_date,VIXCLS\n2015-01-02,17.79\n2015-01-05,19.92\n2015-01-06,.\n"
T10Y2Y_CSV = "observation_date,T10Y2Y\n2015-01-02,1.46\n2015-01-05,1.36\n"


class _FakeResponse:
    def __init__(self, text):
        self.text = text
        self.raise_for_status_calls = 0

    def raise_for_status(self):
        self.raise_for_status_calls += 1


def test_fetch_series_parses_dot_as_nan():
    response = _FakeResponse(VIX_CSV)
    calls = []

    def fake_get(base_url, params, timeout):
        calls.append((base_url, params, timeout))
        return response

    df = fetch_series(
        "VIXCLS", "2015-01-01", "2015-01-10", base_url="http://fake-fred", get=fake_get
    )

    assert calls == [(
        "http://fake-fred",
        {"id": "VIXCLS", "cosd": "2015-01-01", "coed": "2015-01-10"},
        30,
    )]
    assert response.raise_for_status_calls == 1
    assert list(df.columns) == ["date", "VIXCLS"]
    assert df["VIXCLS"].isna().sum() == 1
    assert df["date"].dtype.kind == "M"


def test_fetch_macro_table_outer_joins_series():
    responses = {"VIXCLS": _FakeResponse(VIX_CSV), "T10Y2Y": _FakeResponse(T10Y2Y_CSV)}
    requested = []

    def fake_get(base_url, params, timeout):
        requested.append(params["id"])
        return responses[params["id"]]

    df = fetch_macro_table(
        ["VIXCLS", "T10Y2Y"], "2015-01-01", "2015-01-10",
        base_url="http://fake-fred", get=fake_get,
    )

    assert requested == ["VIXCLS", "T10Y2Y"]  # `get` is threaded through to fetch_series
    assert list(df.columns) == ["date", "VIXCLS", "T10Y2Y"]
    assert len(df) == 3  # union of both series' dates


def test_save_macro_table_writes_csv(tmp_path):
    df = pd.DataFrame({"date": pd.to_datetime(["2015-01-02"]), "VIXCLS": [17.79]})
    out_path = tmp_path / "nested" / "macro.csv"

    save_macro_table(df, out_path)

    loaded = pd.read_csv(out_path, parse_dates=["date"])
    pd.testing.assert_frame_equal(loaded, df)
