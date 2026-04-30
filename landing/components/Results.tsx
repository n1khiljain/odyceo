"use client";

import { motion, useInView } from "framer-motion";
import { useRef, useState, useEffect } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";
import { generateCumulativeRevenue, SUMMARY_TABLE } from "@/lib/mockData";

const allData = generateCumulativeRevenue();

export default function Results() {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-100px" });
  const [visibleCount, setVisibleCount] = useState(0);

  useEffect(() => {
    if (!inView) return;
    let frame = 0;
    const interval = setInterval(() => {
      frame += 3;
      setVisibleCount(Math.min(frame, allData.length));
      if (frame >= allData.length) clearInterval(interval);
    }, 20);
    return () => clearInterval(interval);
  }, [inView]);

  const visibleData = allData.slice(0, visibleCount);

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
        05 / Results
      </motion.p>

      {/* Hero stat */}
      <motion.div
        className="mb-16"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.1 }}
      >
        <h2 className="display-font text-4xl md:text-5xl mb-3 text-[#e8e8f0] leading-tight">
          We capture
          <br />
          <span
            className="glow-text-amber"
            style={{ color: "#f59e0b", fontSize: "clamp(3rem, 10vw, 6rem)" }}
          >
            80%+
          </span>
          <br />
          of theoretical max.
        </h2>
        <p className="text-sm text-[#8888aa] max-w-lg leading-relaxed">
          Backtested on held-out test set: Oct 2025 – Apr 2026 (182 days).
          The Oracle line is the unachievable upper bound — what a perfect-information
          solver would earn.
        </p>
      </motion.div>

      {/* Cumulative revenue chart */}
      <motion.div
        className="mb-10"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.2 }}
      >
        <p className="text-xs text-[#4a4a6a] mb-1 tracking-widest uppercase">
          Cumulative revenue — test set
        </p>
        <p className="text-xs text-[#3a3a5c] mb-4">EUR (millions)</p>
        <div
          className="p-4 rounded-xl border border-[#1e1e2e]"
          style={{ background: "#0f0f18" }}
        >
          <ResponsiveContainer width="100%" height={320}>
            <LineChart
              data={visibleData}
              margin={{ top: 8, right: 16, bottom: 4, left: 8 }}
            >
              <XAxis
                dataKey="date"
                tickFormatter={(v) => v.slice(5)}
                tick={{ fill: "#4a4a6a", fontSize: 10, fontFamily: "IBM Plex Mono" }}
                axisLine={{ stroke: "#1e1e2e" }}
                tickLine={false}
                interval={29}
              />
              <YAxis
                tick={{ fill: "#4a4a6a", fontSize: 10, fontFamily: "IBM Plex Mono" }}
                axisLine={{ stroke: "#1e1e2e" }}
                tickLine={false}
                tickFormatter={(v) => `€${v}M`}
                width={52}
              />
              <Tooltip
                contentStyle={{
                  background: "#0f0f18",
                  border: "1px solid #1e1e2e",
                  borderRadius: 8,
                  fontFamily: "IBM Plex Mono",
                  fontSize: 11,
                  color: "#e8e8f0",
                }}
                formatter={(v, name) => {
                  const labels: Record<string, string> = {
                    oracle: "Oracle (upper bound)",
                    ppo: "PPO — ours",
                    bc: "BC — ours",
                    fcstMilp: "Forecast-MILP",
                  };
                  return [`€${Number(v)}M`, labels[String(name)] ?? String(name)];
                }}
                labelFormatter={(l) => `Date: ${l}`}
              />
              <Legend
                wrapperStyle={{
                  fontFamily: "IBM Plex Mono",
                  fontSize: 11,
                  paddingTop: 12,
                }}
                formatter={(value) => {
                  const labels: Record<string, string> = {
                    oracle: "Oracle (upper bound)",
                    ppo: "PPO — ours",
                    bc: "BC — ours",
                    fcstMilp: "Forecast-MILP baseline",
                  };
                  return (
                    <span style={{ color: "#8888aa" }}>{labels[value] ?? value}</span>
                  );
                }}
              />
              <Line
                type="monotone"
                dataKey="oracle"
                stroke="#f59e0b"
                strokeWidth={2}
                strokeDasharray="6 4"
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="ppo"
                stroke="#3b82f6"
                strokeWidth={3}
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="bc"
                stroke="#93c5fd"
                strokeWidth={2}
                strokeDasharray="3 3"
                dot={false}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="fcstMilp"
                stroke="#6b7280"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </motion.div>

      {/* Summary table */}
      <motion.div
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.35 }}
      >
        <p className="text-xs text-[#4a4a6a] mb-4 tracking-widest uppercase">
          Summary statistics — 182-day test set
        </p>
        <div
          className="rounded-xl border border-[#1e1e2e] overflow-hidden"
          style={{ background: "#0f0f18" }}
        >
          <table className="w-full text-xs" style={{ fontFamily: "IBM Plex Mono, monospace" }}>
            <thead>
              <tr className="border-b border-[#1e1e2e]">
                <th className="text-left p-4 text-[#4a4a6a] font-normal tracking-widest uppercase text-[10px]">
                  Method
                </th>
                <th className="text-right p-4 text-[#4a4a6a] font-normal tracking-widest uppercase text-[10px]">
                  Mean EUR/day
                </th>
                <th className="text-right p-4 text-[#4a4a6a] font-normal tracking-widest uppercase text-[10px]">
                  Std
                </th>
                <th className="text-right p-4 text-[#4a4a6a] font-normal tracking-widest uppercase text-[10px]">
                  % of Oracle
                </th>
              </tr>
            </thead>
            <tbody>
              {SUMMARY_TABLE.map((row, i) => {
                const colors: Record<string, string> = {
                  "Oracle (perfect-foresight)": "#f59e0b",
                  "PPO — ours": "#3b82f6",
                  "BC — ours": "#93c5fd",
                  "Forecast-MILP (baseline)": "#6b7280",
                };
                const color = colors[row.method] ?? "#e8e8f0";
                const isOurs =
                  row.method === "PPO — ours" || row.method === "BC — ours";
                return (
                  <tr
                    key={row.method}
                    className="border-b border-[#1e1e2e] last:border-0"
                    style={
                      isOurs
                        ? { background: "rgba(59,130,246,0.04)" }
                        : undefined
                    }
                  >
                    <td className="p-4">
                      <div className="flex items-center gap-2">
                        <div
                          className="w-2 h-2 rounded-full flex-shrink-0"
                          style={{ background: color }}
                        />
                        <span style={{ color }}>{row.method}</span>
                        {isOurs && (
                          <span
                            className="text-[9px] px-1.5 py-0.5 rounded"
                            style={{
                              background: "#3b82f620",
                              color: "#3b82f6",
                              border: "1px solid #3b82f640",
                            }}
                          >
                            ours
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="p-4 text-right text-[#e8e8f0]">
                      €{row.mean.toLocaleString()}
                    </td>
                    <td className="p-4 text-right text-[#6b6b8b]">
                      ±{row.std.toLocaleString()}
                    </td>
                    <td className="p-4 text-right">
                      <span
                        className="font-medium"
                        style={{ color }}
                      >
                        {row.pct.toFixed(1)}%
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </motion.div>

      {/* Target vs achieved callout */}
      <motion.div
        className="mt-8 grid md:grid-cols-2 gap-4"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.45 }}
      >
        <div
          className="p-5 rounded-lg border border-[#4a4a6a]/20"
          style={{ background: "#0f0f18" }}
        >
          <p className="text-xs text-[#4a4a6a] mb-2 tracking-widest uppercase">
            Project target
          </p>
          <p className="text-2xl font-medium text-[#6b6b8b]">≥ 80%</p>
          <p className="text-xs text-[#4a4a6a] mt-1">of oracle revenue</p>
        </div>
        <div
          className="p-5 rounded-lg border border-[#3b82f6]/30"
          style={{ background: "rgba(59,130,246,0.06)" }}
        >
          <p className="text-xs text-[#4a4a6a] mb-2 tracking-widest uppercase">
            PPO achieved
          </p>
          <p
            className="text-2xl font-medium glow-text-amber"
            style={{ color: "#3b82f6" }}
          >
            82.2%
          </p>
          <p className="text-xs text-[#4a4a6a] mt-1">
            +15 pp vs Forecast-MILP baseline
          </p>
        </div>
      </motion.div>
    </section>
  );
}
