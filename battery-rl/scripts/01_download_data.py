"""
Script 1: Download all raw data sources.

Usage:
  cd battery-rl
  python scripts/01_download_data.py

Requirements before running:
  1. ENTSO-E API key in .env:
       ENTSOE_API_KEY=your_token_here
     Register at https://transparency.entsoe.eu/ → My Account → Security Token
     (Takes ~1 business day for approval)

  2. TTF/EUA CSVs (manual export):
       data/raw/ttf_prices.csv
       data/raw/eua_prices.csv
     See src/data/gas_carbon_loader.py for download instructions.

Open-Meteo (weather) requires no credentials and will download automatically.
IPTO/ADMIE data will use a synthetic fallback if scraping fails.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("01_download_data")

START = "2022-01-01"
END   = "2026-04-30"


def main():
    logger.info("=== Step 1: DAM prices (ENTSO-E) ===")
    try:
        from src.data.henex_loader import load_dam_prices_15min
        prices = load_dam_prices_15min(start=START, end=END)
        logger.info("DAM prices: %d rows, %.1f–%.1f EUR/MWh",
                    len(prices), prices.min(), prices.max())
    except EnvironmentError as e:
        logger.error("DAM prices SKIPPED: %s", e)
        logger.error("Set ENTSOE_API_KEY in .env and re-run.")

    logger.info("=== Step 2: Weather (Open-Meteo) ===")
    from src.data.weather_loader import load_weather_15min
    weather = load_weather_15min(start=START, end=END)
    logger.info("Weather: %d rows, cols: %s", len(weather), list(weather.columns))

    logger.info("=== Step 3: IPTO load/RES ===")
    from src.data.ipto_loader import load_ipto_15min
    ipto = load_ipto_15min(start=START, end=END)
    logger.info("IPTO: %d rows, cols: %s", len(ipto), list(ipto.columns))

    logger.info("=== Step 4: Gas/Carbon ===")
    from src.data.gas_carbon_loader import load_gas_carbon_15min
    fuel = load_gas_carbon_15min(start=START, end=END)
    logger.info("Gas/Carbon: %d rows, TTF mean=%.1f, EUA mean=%.1f",
                len(fuel), fuel["ttf_eur_mwh"].mean(), fuel["eua_eur_t"].mean())

    logger.info("=== Download complete. Run scripts/02_build_dataset.py next. ===")


if __name__ == "__main__":
    main()
