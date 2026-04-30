"use client";

import { motion, useInView } from "framer-motion";
import { useRef } from "react";

const STAGES = [
  {
    num: "01",
    title: "Oracle MILP",
    subtitle: "Perfect-foresight upper bound",
    color: "#f59e0b",
    icon: (
      <svg width="28" height="28" viewBox="0 0 28 28" fill="none">
        <circle cx="14" cy="14" r="13" stroke="#f59e0b" strokeWidth="1.5" />
        <path d="M8 14h12M14 8v12" stroke="#f59e0b" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
    ),
    what: "What would a god-like optimizer do?",
    how: "Solve a Mixed-Integer Linear Program with realized prices — as if you already knew tomorrow.",
    output: "Optimal (charge, discharge) for every historical day",
    detail: [
      "CVXPY + HiGHS solver",
      "96-step horizon (one full day)",
      "No-simultaneous-operation constraint",
      "Degradation cost: €5/MWh throughput",
    ],
    code: `maximize  Σ p[t]·dt·(d[t] − c[t]) − λ·Σ(c[t]+d[t])·dt
subject to  battery physics, SoC ∈ [10%, 90%]
            c,d ∈ [0, P_max],  z binary (no sim-op)`,
  },
  {
    num: "02",
    title: "Behavioral Cloning",
    subtitle: "Learn to imitate under uncertainty",
    color: "#93c5fd",
    icon: (
      <svg width="28" height="28" viewBox="0 0 28 28" fill="none">
        <rect x="2" y="6" width="24" height="16" rx="3" stroke="#93c5fd" strokeWidth="1.5" />
        <path d="M8 14l4 4 8-8" stroke="#93c5fd" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    ),
    what: "Mimic the oracle — but with imperfect inputs.",
    how: "Train an MLP policy on (forecast features → oracle actions). The model never sees realized prices; it must generalise over forecast errors.",
    output: "MLP policy: obs → action ∈ [−1, 1]",
    detail: [
      "Input: 96-step price forecast + 24-step lookback",
      "Input: load/RES forecasts, SoC, time features",
      "Supervised MSE loss on oracle actions",
      "Trained on 3 years of historical days",
    ],
    code: `obs = [price_forecast(96), price_history(24),
        res_forecast(96), soc, hour_sin, hour_cos]
policy: obs → action ∈ [-1, 1]
loss = MSE(π(obs), oracle_action)`,
  },
  {
    num: "03",
    title: "PPO Fine-tuning",
    subtitle: "Practice under realistic noise",
    color: "#3b82f6",
    icon: (
      <svg width="28" height="28" viewBox="0 0 28 28" fill="none">
        <path d="M6 22L14 6l8 16" stroke="#3b82f6" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M9 16h10" stroke="#3b82f6" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
    ),
    what: "Fine-tune the BC policy by actually experiencing the market.",
    how: "PPO with KL-regularisation against the BC prior. The agent trains in a Gym environment with realistic forecast noise sampled from historical residuals.",
    output: "Final RL policy capturing 80%+ of oracle revenue",
    detail: [
      "2,000,000 total timesteps",
      "8 parallel environments",
      "KL coef: 0.5 → 0 (annealed)",
      "Forecast noise: empirical residuals",
    ],
    code: `reward = p_realized[t] · p_discharge · dt
       − p_realized[t] · p_charge · dt
       − λ · throughput[t]
L_PPO + β(t) · KL(π || π_BC)`,
  },
];

export default function OurApproach() {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-80px" });

  const fadeUp = {
    hidden: { opacity: 0, y: 30 },
    visible: { opacity: 1, y: 0 },
  };

  return (
    <section
      className="py-28 px-6 md:px-16 max-w-6xl mx-auto border-t border-[#1e1e2e]"
      ref={ref}
    >
      <motion.p
        className="section-number mb-4"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
      >
        04 / Our Approach
      </motion.p>

      <motion.h2
        className="display-font text-4xl md:text-5xl mb-4 text-[#e8e8f0] leading-tight"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.1 }}
      >
        Three stages.
        <br />
        Each one builds
        <br />
        on the last.
      </motion.h2>

      <motion.p
        className="text-sm text-[#8888aa] max-w-xl mb-20 leading-relaxed"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.2 }}
      >
        Instead of planning from forecasts alone, we train an agent that has
        internalised optimal behaviour from perfect-foresight data — then
        hardened it against real forecast noise via reinforcement learning.
      </motion.p>

      {/* Pipeline flow */}
      <div className="relative">
        {/* Connector line */}
        <div className="hidden md:block absolute top-[52px] left-[calc(33.33%-20px)] right-[calc(33.33%-20px)] h-px bg-gradient-to-r from-[#f59e0b] via-[#93c5fd] to-[#3b82f6] opacity-30" />

        <div className="grid md:grid-cols-3 gap-6">
          {STAGES.map((stage, i) => (
            <motion.div
              key={stage.num}
              variants={fadeUp}
              initial="hidden"
              animate={inView ? "visible" : "hidden"}
              transition={{ delay: 0.25 + i * 0.15, duration: 0.7 }}
            >
              {/* Stage card */}
              <div
                className="relative p-6 rounded-xl border h-full flex flex-col"
                style={{
                  borderColor: stage.color + "30",
                  background: stage.color + "06",
                }}
              >
                {/* Number badge */}
                <div
                  className="absolute -top-3 left-6 px-2 py-0.5 rounded text-xs font-medium"
                  style={{
                    background: stage.color + "20",
                    color: stage.color,
                    border: `1px solid ${stage.color}40`,
                    fontFamily: "IBM Plex Mono, monospace",
                  }}
                >
                  Stage {stage.num}
                </div>

                <div className="flex items-start gap-3 mb-4 mt-2">
                  {stage.icon}
                  <div>
                    <h3
                      className="display-font text-xl"
                      style={{ color: stage.color }}
                    >
                      {stage.title}
                    </h3>
                    <p className="text-xs text-[#4a4a6a]">{stage.subtitle}</p>
                  </div>
                </div>

                <p className="text-xs text-[#e8e8f0] font-medium mb-2 leading-relaxed">
                  {stage.what}
                </p>
                <p className="text-xs text-[#6b6b8b] mb-4 leading-relaxed">
                  {stage.how}
                </p>

                {/* Details list */}
                <ul className="space-y-1.5 mb-4 flex-1">
                  {stage.detail.map((d) => (
                    <li key={d} className="flex gap-2 items-start">
                      <span style={{ color: stage.color }} className="text-xs mt-0.5">
                        ·
                      </span>
                      <span className="text-xs text-[#6b6b8b]">{d}</span>
                    </li>
                  ))}
                </ul>

                {/* Code block */}
                <div
                  className="p-3 rounded-lg text-xs leading-relaxed"
                  style={{
                    background: "#0a0a0f",
                    border: "1px solid #1e1e2e",
                    fontFamily: "IBM Plex Mono, monospace",
                    color: stage.color,
                    whiteSpace: "pre",
                    overflowX: "auto",
                    fontSize: "0.65rem",
                  }}
                >
                  {stage.code}
                </div>

                {/* Output */}
                <div
                  className="mt-4 pt-4 border-t"
                  style={{ borderColor: stage.color + "20" }}
                >
                  <p className="text-xs text-[#4a4a6a] mb-1 tracking-widest uppercase">
                    Output
                  </p>
                  <p className="text-xs" style={{ color: stage.color }}>
                    {stage.output}
                  </p>
                </div>
              </div>
            </motion.div>
          ))}
        </div>

        {/* Arrow connectors visible on md+ */}
        <div className="hidden md:flex justify-around mt-4 px-[calc(16.67%+20px)]">
          {["→", "→"].map((arrow, i) => (
            <span key={i} className="text-[#2a2a3e] text-2xl">
              {arrow}
            </span>
          ))}
        </div>
      </div>

      {/* Key insight box */}
      <motion.div
        className="mt-16 p-6 rounded-xl border border-[#3b82f6]/20 relative overflow-hidden"
        style={{ background: "rgba(59,130,246,0.04)" }}
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.7 }}
      >
        <div
          className="absolute top-0 left-0 bottom-0 w-1 rounded-l-xl"
          style={{ background: "linear-gradient(to bottom, #f59e0b, #93c5fd, #3b82f6)" }}
        />
        <p className="text-xs text-[#4a4a6a] mb-3 tracking-widest uppercase ml-4">
          The key insight
        </p>
        <p className="text-sm text-[#e8e8f0] leading-relaxed ml-4">
          Behavioural Cloning gives the PPO agent a{" "}
          <span className="text-[#93c5fd]">strong warm start</span> — it already
          knows approximately when to charge and discharge. The KL regularisation
          prevents PPO from forgetting this structure while it explores. The
          result is an agent that is{" "}
          <span className="text-[#3b82f6]">robust to forecast errors</span> in a
          way that pure Forecast-MILP cannot be.
        </p>
      </motion.div>
    </section>
  );
}
