"use client";

import { motion, useInView } from "framer-motion";
import { useRef } from "react";
import { BATTERY_SPEC, SCRIPTS, DATA_SOURCES } from "@/lib/mockData";

export default function UnderTheHood() {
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
        06 / Under the Hood
      </motion.p>

      <motion.h2
        className="display-font text-4xl md:text-5xl mb-16 text-[#e8e8f0] leading-tight"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.1 }}
      >
        Full technical
        <br />
        specification.
      </motion.h2>

      {/* 3 cards row */}
      <div className="grid md:grid-cols-3 gap-6 mb-16">
        {/* Battery Spec */}
        <motion.div
          className="p-6 rounded-xl border border-[#1e1e2e]"
          style={{ background: "#0f0f18" }}
          variants={fadeUp}
          initial="hidden"
          animate={inView ? "visible" : "hidden"}
          transition={{ delay: 0.2 }}
        >
          <p className="text-xs text-[#4a4a6a] mb-4 tracking-widest uppercase">
            Battery spec
          </p>
          <div className="space-y-3">
            {[
              ["Energy capacity", `${BATTERY_SPEC.energy_capacity_mwh} MWh`],
              ["Power capacity", `${BATTERY_SPEC.power_capacity_mw} MW`],
              ["Charge efficiency", `${BATTERY_SPEC.charge_efficiency * 100}%`],
              ["Discharge efficiency", `${BATTERY_SPEC.discharge_efficiency * 100}%`],
              ["SoC range", `${BATTERY_SPEC.soc_min * 100}% – ${BATTERY_SPEC.soc_max * 100}%`],
              ["Max cycles / day", `${BATTERY_SPEC.max_cycles_per_day}`],
              ["Degradation cost", `€${BATTERY_SPEC.degradation_cost} / MWh throughput`],
              ["Resolution (MTU)", `${BATTERY_SPEC.mtu_minutes} min`],
            ].map(([k, v]) => (
              <div key={k} className="flex justify-between items-baseline gap-4">
                <span className="text-xs text-[#4a4a6a] flex-shrink-0">{k}</span>
                <span className="text-xs text-[#f59e0b] text-right">{v}</span>
              </div>
            ))}
          </div>
        </motion.div>

        {/* MILP formulation */}
        <motion.div
          className="p-6 rounded-xl border border-[#1e1e2e]"
          style={{ background: "#0f0f18" }}
          variants={fadeUp}
          initial="hidden"
          animate={inView ? "visible" : "hidden"}
          transition={{ delay: 0.25 }}
        >
          <p className="text-xs text-[#4a4a6a] mb-4 tracking-widest uppercase">
            MILP objective
          </p>
          <pre
            className="text-[0.6rem] leading-relaxed"
            style={{ color: "#f59e0b", fontFamily: "IBM Plex Mono, monospace", whiteSpace: "pre-wrap" }}
          >
{`max  Σₜ p[t]·dt·(d[t]−c[t])
     − λ·Σₜ(c[t]+d[t])·dt

s.t. s[t+1] = s[t]
       + (ηc·c[t] − d[t]/ηd)·dt
     s[t] ∈ [Emin, Emax]
     c[t] ≤ P·z[t]
     d[t] ≤ P·(1−z[t])
     z[t] ∈ {0,1}

solver: CVXPY + HiGHS
time: ~1–2s per day`}
          </pre>
          <div className="mt-4 pt-4 border-t border-[#1e1e2e] space-y-1">
            {[
              ["p[t]", "DAM price (EUR/MWh)"],
              ["c[t], d[t]", "charge / discharge (MW)"],
              ["s[t]", "energy stored (MWh)"],
              ["z[t]", "binary: 1 = charging"],
              ["λ", "€5 degradation cost"],
            ].map(([sym, desc]) => (
              <div key={sym} className="flex gap-3 text-xs">
                <span style={{ color: "#f59e0b", fontFamily: "IBM Plex Mono, monospace", minWidth: 60 }}>
                  {sym}
                </span>
                <span className="text-[#4a4a6a]">{desc}</span>
              </div>
            ))}
          </div>
        </motion.div>

        {/* PPO hyperparams */}
        <motion.div
          className="p-6 rounded-xl border border-[#1e1e2e]"
          style={{ background: "#0f0f18" }}
          variants={fadeUp}
          initial="hidden"
          animate={inView ? "visible" : "hidden"}
          transition={{ delay: 0.3 }}
        >
          <p className="text-xs text-[#4a4a6a] mb-4 tracking-widest uppercase">
            PPO hyperparameters
          </p>
          <div className="space-y-3">
            {[
              ["Total timesteps", "2,000,000"],
              ["Parallel envs", "8"],
              ["Rollout steps", "2,048"],
              ["Batch size", "256"],
              ["Epochs / update", "10"],
              ["Learning rate", "1e-4"],
              ["Discount γ", "0.99"],
              ["GAE λ", "0.95"],
              ["Clip range ε", "0.2"],
              ["KL coef init", "0.5 → 0 (annealed)"],
              ["Value fn coef", "0.5"],
            ].map(([k, v]) => (
              <div key={k} className="flex justify-between items-baseline gap-4">
                <span className="text-xs text-[#4a4a6a]">{k}</span>
                <span className="text-xs text-[#3b82f6]">{v}</span>
              </div>
            ))}
          </div>
        </motion.div>
      </div>

      {/* Script pipeline */}
      <motion.div
        className="mb-16"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.35 }}
      >
        <p className="text-xs text-[#4a4a6a] mb-6 tracking-widest uppercase">
          Training pipeline — 7 scripts
        </p>
        <div className="flex flex-col gap-0">
          {SCRIPTS.map((s, i) => (
            <div key={s.n} className="flex gap-4 items-stretch">
              {/* Left: step number + connector */}
              <div className="flex flex-col items-center">
                <div
                  className="w-8 h-8 rounded-full flex items-center justify-center text-xs font-medium flex-shrink-0"
                  style={{
                    background: "#0f0f18",
                    border: "1px solid #f59e0b40",
                    color: "#f59e0b",
                    fontFamily: "IBM Plex Mono, monospace",
                  }}
                >
                  {s.n}
                </div>
                {i < SCRIPTS.length - 1 && (
                  <div className="w-px flex-1 my-1" style={{ background: "#1e1e2e" }} />
                )}
              </div>

              {/* Right: content */}
              <div className="flex-1 pb-5">
                <div className="flex gap-3 items-baseline flex-wrap">
                  <span
                    className="text-xs"
                    style={{ color: "#f59e0b", fontFamily: "IBM Plex Mono, monospace" }}
                  >
                    {s.name}
                  </span>
                </div>
                <p className="text-xs text-[#6b6b8b] mt-0.5">{s.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </motion.div>

      {/* Data sources */}
      <motion.div
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.4 }}
      >
        <p className="text-xs text-[#4a4a6a] mb-4 tracking-widest uppercase">
          Data sources
        </p>
        <div
          className="rounded-xl border border-[#1e1e2e] overflow-hidden"
          style={{ background: "#0f0f18" }}
        >
          <table className="w-full text-xs" style={{ fontFamily: "IBM Plex Mono, monospace" }}>
            <thead>
              <tr className="border-b border-[#1e1e2e]">
                {["Source", "Method", "Auth"].map((h) => (
                  <th
                    key={h}
                    className="text-left p-4 font-normal tracking-widest uppercase text-[10px] text-[#4a4a6a]"
                  >
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {DATA_SOURCES.map((row) => (
                <tr key={row.source} className="border-b border-[#1e1e2e] last:border-0">
                  <td className="p-4 text-[#e8e8f0]">{row.source}</td>
                  <td className="p-4 text-[#6b6b8b]">{row.method}</td>
                  <td className="p-4">
                    <span
                      className="px-2 py-0.5 rounded text-[10px]"
                      style={
                        row.auth === "None"
                          ? { background: "#1e1e2e", color: "#4a4a6a" }
                          : { background: "#f59e0b20", color: "#f59e0b", border: "1px solid #f59e0b30" }
                      }
                    >
                      {row.auth}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </motion.div>
    </section>
  );
}
