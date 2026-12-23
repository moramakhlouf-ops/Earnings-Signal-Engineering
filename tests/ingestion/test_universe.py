import pandas as pd

from src.ingestion.universe import fetch_universe, load_universe, save_universe

SAMPLE_HTML = """
<table id="constituents">
<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th></tr>
<tr><td>AAPL</td><td>Apple Inc.</td><td>Information Technology</td><td>Technology Hardware</td></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td><td>Multi-Sector Holdings</td></tr>
<tr><td>MSFT</td><td>Microsoft Corp.</td><td>Information Technology</td><td>Software</td></tr>
</table>
"""


class _FakeResponse:
    def __init__(self, text):
        self.text = text
        self.raise_for_status_calls = 0

    def raise_for_status(self):
        self.raise_for_status_calls += 1


def test_fetch_universe_parses_and_normalizes_tickers():
    response = _FakeResponse(SAMPLE_HTML)
    calls = []

    def fake_get(url, headers, timeout):
        calls.append((url, headers, timeout))
        return response

    df = fetch_universe(url="http://fake-url", user_agent="test-agent", get=fake_get)

    assert calls == [("http://fake-url", {"User-Agent": "test-agent"}, 30)]
    assert response.raise_for_status_calls == 1
    assert list(df.columns) == ["ticker", "company_name", "gics_sector"]
    assert "BRK-B" in df["ticker"].values
    assert "BRK.B" not in df["ticker"].values
    assert len(df) == 3


def test_save_and_load_universe_roundtrip(tmp_path):
    df = pd.DataFrame({
        "ticker": ["AAPL", "MSFT"],
        "company_name": ["Apple Inc.", "Microsoft Corp."],
        "gics_sector": ["Information Technology", "Information Technology"],
    })
    out_path = tmp_path / "nested" / "universe.csv"

    save_universe(df, out_path)
    loaded = load_universe(out_path)

    pd.testing.assert_frame_equal(loaded, df)
