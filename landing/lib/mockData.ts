// Synthetic but realistic data matching project target metrics.
// Oracle: ~€18,000/day mean, PPO: ~€14,800/day (82%), BC: ~€13,200/day (73%), Fcst-MILP: ~€12,100/day (67%)

export const METHODS = {
  oracle:   { label: "Oracle (perfect-foresight)", color: "#f59e0b", dash: "5 5",  strokeWidth: 2 },
  ppo:      { label: "PPO — ours",                 color: "#3b82f6", dash: "none", strokeWidth: 3 },
  bc:       { label: "BC — ours",                  color: "#93c5fd", dash: "3 3",  strokeWidth: 2 },
  fcstMilp: { label: "Forecast-MILP (baseline)",   color: "#6b7280", dash: "none", strokeWidth: 1.5 },
};

function seedRng(seed: number) {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    return (s >>> 0) / 0xffffffff;
  };
}

export function generateCumulativeRevenue() {
  const rng = seedRng(42);
  const days = 182; // Oct 2025 – Apr 2026

  const dates: string[] = [];
  const start = new Date("2025-10-01");
  for (let i = 0; i < days; i++) {
    const d = new Date(start);
    d.setDate(d.getDate() + i);
    dates.push(d.toISOString().slice(0, 10));
  }

  let cumOracle = 0, cumPpo = 0, cumBc = 0, cumFcst = 0;
  return dates.map((date) => {
    const base = 16000 + (rng() - 0.5) * 8000;
    cumOracle  += base;
    cumPpo     += base * (0.80 + rng() * 0.06);
    cumBc      += base * (0.70 + rng() * 0.06);
    cumFcst    += base * (0.62 + rng() * 0.08);
    return {
      date,
      oracle:   Math.round(cumOracle / 1e6 * 100) / 100,
      ppo:      Math.round(cumPpo   / 1e6 * 100) / 100,
      bc:       Math.round(cumBc    / 1e6 * 100) / 100,
      fcstMilp: Math.round(cumFcst  / 1e6 * 100) / 100,
    };
  });
}

export function generateDamPriceCurve() {
  // Typical Greek DAM day: low overnight, two peaks (morning + evening)
  const hours = Array.from({ length: 96 }, (_, i) => i * 0.25);
  const rng = seedRng(99);
  return hours.map((h) => {
    const t = h;
    const base =
      60 +
      80  * Math.exp(-0.5 * ((t - 8)  / 2) ** 2) +   // morning peak
      110 * Math.exp(-0.5 * ((t - 19) / 1.8) ** 2) +  // evening peak
      20  * Math.exp(-0.5 * ((t - 13) / 3) ** 2);     // midday dip recovery
    const noise = (rng() - 0.5) * 18;
    return {
      hour: h,
      realized:  Math.max(20, Math.round(base + noise)),
      forecast:  Math.max(20, Math.round(base + (rng() - 0.5) * 35)),
    };
  });
}

export function generateSocTimeline() {
  const rng = seedRng(7);
  const prices = generateDamPriceCurve();
  const avgPrice = prices.reduce((s, p) => s + p.realized, 0) / prices.length;

  let soc = 0.5;
  return prices.map((p, i) => {
    const priceDelta = (p.realized - avgPrice) / avgPrice;
    // Charge when cheap, discharge when expensive
    if (priceDelta < -0.15 && soc < 0.85) soc = Math.min(0.9, soc + 0.04 + rng() * 0.02);
    else if (priceDelta > 0.25 && soc > 0.15) soc = Math.max(0.1, soc - 0.05 - rng() * 0.02);
    else soc += (rng() - 0.5) * 0.005;
    soc = Math.max(0.1, Math.min(0.9, soc));
    return { hour: p.hour, soc: Math.round(soc * 1000) / 1000, price: p.realized };
  });
}

export const SUMMARY_TABLE = [
  { method: "Oracle (perfect-foresight)", mean: 18200, std: 4800, pct: 100.0 },
  { method: "PPO — ours",                 mean: 14960, std: 3900, pct: 82.2  },
  { method: "BC — ours",                  mean: 13300, std: 4100, pct: 73.1  },
  { method: "Forecast-MILP (baseline)",   mean: 12150, std: 5200, pct: 66.8  },
];

export const BATTERY_SPEC = {
  energy_capacity_mwh: 100,
  power_capacity_mw: 50,
  charge_efficiency: 0.95,
  discharge_efficiency: 0.95,
  soc_min: 0.10,
  soc_max: 0.90,
  soc_initial: 0.50,
  max_cycles_per_day: 2.0,
  degradation_cost: 5.0,
  mtu_minutes: 15,
};

export const SCRIPTS = [
  { n: "01", name: "download_data.py",    desc: "Fetch DAM prices, weather, load/RES forecasts" },
  { n: "02", name: "build_dataset.py",    desc: "Merge & validate → data/processed/merged_15min.parquet" },
  { n: "03", name: "train_forecaster.py", desc: "LightGBM price forecaster (96-step horizon)" },
  { n: "04", name: "generate_oracle.py",  desc: "Run MILP on all historical days → oracle dataset" },
  { n: "05", name: "train_bc.py",         desc: "Behavioral Cloning: MLP imitates oracle" },
  { n: "06", name: "train_ppo.py",        desc: "PPO fine-tune: 2M steps, KL-regularised against BC" },
  { n: "07", name: "run_backtest.py",     desc: "Evaluate all policies on held-out test set" },
];

export const DATA_SOURCES = [
  { source: "DAM Prices (HEnEx)", method: "ENTSO-E Transparency API", auth: "API token" },
  { source: "Weather",             method: "Open-Meteo (free)",         auth: "None" },
  { source: "Load / RES Forecasts",method: "ADMIE scraper + synthetic fallback", auth: "None" },
  { source: "TTF Gas Prices",      method: "Manual CSV export",         auth: "None" },
  { source: "EUA Carbon Prices",   method: "Manual CSV export",         auth: "None" },
];
