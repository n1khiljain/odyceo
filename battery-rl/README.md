# battery-rl: Greek DAM Battery Optimization

Imitation learning from a perfect-foresight MILP oracle, fine-tuned with PPO.

## Setup

```bash
cd battery-rl
pip install -e ".[dev]"
cp .env.example .env
# Add your ENTSOE_API_KEY to .env
```

## Pipeline

```bash
# Stage 1: Data
python scripts/01_download_data.py    # fetch all raw sources
python scripts/02_build_dataset.py   # merge + validate → data/processed/

# Stage 2: Battery + MILP
pytest tests/test_milp.py -v

# Stage 3: Forecaster
python scripts/03_train_forecaster.py

# Stage 4: Generate oracle dataset
python scripts/04_generate_oracle.py

# Stage 5: Behavioral Cloning
python scripts/05_train_bc.py

# Stage 6: PPO fine-tuning
python scripts/06_train_ppo.py

# Stage 7: Backtest + dashboard
python scripts/07_run_backtest.py
streamlit run src/viz/dashboard.py
```

## Data Sources

| Source | Method | Auth |
|--------|--------|------|
| DAM prices (HEnEx) | ENTSO-E API | API token (`.env`) |
| Weather | Open-Meteo | None |
| Load/RES forecasts | ADMIE scraper / synthetic fallback | None |
| TTF gas prices | Manual CSV export | None |
| EUA carbon prices | Manual CSV export | None |

## Approach

1. **Oracle**: Perfect-foresight MILP (CVXPY+HiGHS) gives optimal actions on historical days.
2. **Behavioral Cloning**: MLP policy imitates oracle but conditioned on *forecasted* prices.
3. **PPO fine-tuning**: Fine-tune BC policy under realistic forecast noise. KL-regularized.

**Target**: RL policy captures 80%+ of perfect-foresight revenue vs 65–70% for forecast-MILP.
