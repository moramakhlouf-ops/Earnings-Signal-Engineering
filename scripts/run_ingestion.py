"""Entry point for Stage 1 (ingestion) of the earnings-signal pipeline.

Usage:
    python scripts/run_ingestion.py --config config/data.yaml
    python scripts/run_ingestion.py --config config/data.yaml --tickers AAPL MSFT GOOGL
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.ingestion.build_events import build_events, save_events
from src.ingestion.earnings import fetch_all_earnings, save_earnings
from src.ingestion.macro import fetch_macro_table, save_macro_table
from src.ingestion.prices import fetch_all_prices, save_prices
from src.ingestion.risk_free import fetch_risk_free, save_risk_free
from src.ingestion.universe import fetch_universe, save_universe
from src.logging_utils import get_logger

logger = get_logger("run_ingestion")


def main(config_path: str, tickers_override: list[str] | None = None) -> None:
    config = load_config(config_path)
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    start, end = config["date_range"]["start"], config["date_range"]["end"]
    net = config["network"]

    logger.info("=== Stage 1: Ingestion starting ===")

    universe = fetch_universe(config["universe"]["wikipedia_url"], net["user_agent"])
    save_universe(universe, raw_dir / "universe.csv")

    tickers = tickers_override if tickers_override else universe["ticker"].tolist()
    logger.info("Running ingestion for %d tickers", len(tickers))

    prices = fetch_all_prices(
        tickers, start, end,
        batch_size=net["price_batch_size"],
        retry_delay_seconds=net["retry_backoff_seconds"],
        max_retries=net["max_retries"],
    )
    save_prices(prices, raw_dir / "prices.parquet")

    macro = fetch_macro_table(config["macro"]["series"], start, end, config["macro"]["fred_csv_base_url"])
    save_macro_table(macro, raw_dir / "macro.csv")

    save_risk_free(fetch_risk_free(start, end), raw_dir / "risk_free.csv")

    earnings = fetch_all_earnings(
        tickers,
        limit=config["earnings"]["history_limit"],
        delay_seconds=net["earnings_request_delay_seconds"],
        max_retries=net["max_retries"],
        retry_backoff_seconds=net["retry_backoff_seconds"],
    )
    save_earnings(earnings, raw_dir / "earnings.parquet")

    events = build_events(earnings, universe, start, end)
    save_events(events, processed_dir / "events.parquet")

    logger.info("=== Stage 1: Ingestion complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stage 1 (ingestion) of the pipeline.")
    parser.add_argument("--config", default="config/data.yaml")
    parser.add_argument("--tickers", nargs="*", default=None, help="Override: fetch only these tickers")
    args = parser.parse_args()
    main(args.config, tickers_override=args.tickers)
