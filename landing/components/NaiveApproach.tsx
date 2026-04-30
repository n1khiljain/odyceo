"use client";

import { motion, useInView } from "framer-motion";
import { useRef, useState, useEffect } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import { generateDamPriceCurve } from "@/lib/mockData";

const rawData = generateDamPriceCurve().filter((_, i) => i % 2 === 0);

export default function NaiveApproach() {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-100px" });
  const [visibleCount, setVisibleCount] = useState(0);

  useEffect(() => {
    if (!inView) return;
    let frame = 0;
    const interval = setInterval(() => {
      frame += 2;
      setVisibleCount(Math.min(frame, rawData.length));
      if (frame >= rawData.length) clearInterval(interval);
    }, 35);
    return () => clearInterval(interval);
  }, [inView]);

  const visible = rawData.slice(0, visibleCount);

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
        03 / The Naive Approach
      </motion.p>

      <div className="grid md:grid-cols-2 gap-16 items-start">
        {/* Left: explanation */}
        <div>
          <motion.h2
            className="display-font text-4xl md:text-5xl mb-8 leading-tight text-[#e8e8f0]"
            variants={fadeUp}
            initial="hidden"
            animate={inView ? "visible" : "hidden"}
            transition={{ delay: 0.1 }}
          >
            Most teams use
            <br />
            Forecast-MILP.
            <br />
            It&apos;s not enough.
          </motion.h2>

          <motion.div
            className="space-y-5 text-sm text-[#8888aa] leading-relaxed"
            variants={fadeUp}
            initial="hidden"
            animate={inView ? "visible" : "hidden"}
            transition={{ delay: 0.2 }}
          >
            <div className="flex gap-3 items-start">
              <span
                className="flex-shrink-0 w-5 h-5 rounded-full text-xs flex items-center justify-center font-bold mt-0.5"
                style={{ background: "#1e1e2e", color: "#6b6b8b" }}
              >
                1
              </span>
              <p>
                <span className="text-[#e8e8f0]">Forecast tomorrow&apos;s prices</span>{" "}
                using a model (LightGBM, ARIMA, etc.)
              </p>
            </div>
            <div className="flex gap-3 items-start">
              <span
                className="flex-shrink-0 w-5 h-5 rounded-full text-xs flex items-center justify-center font-bold mt-0.5"
                style={{ background: "#1e1e2e", color: "#6b6b8b" }}
              >
                2
              </span>
              <p>
                <span className="text-[#e8e8f0]">Solve MILP</span> on the
                forecasted prices to get a fixed charge/discharge schedule
              </p>
            </div>
            <div className="flex gap-3 items-start">
              <span
                className="flex-shrink-0 w-5 h-5 rounded-full text-xs flex items-center justify-center font-bold mt-0.5"
                style={{ background: "#1e1e2e", color: "#6b6b8b" }}
              >
                3
              </span>
              <p>
                <span className="text-[#e8e8f0]">Execute the plan</span>{" "}
                against realized prices — which are different from the forecast
              </p>
            </div>
          </motion.div>

          {/* The problem */}
          <motion.div
            className="mt-8 space-y-4"
            variants={fadeUp}
            initial="hidden"
            animate={inView ? "visible" : "hidden"}
            transition={{ delay: 0.3 }}
          >
            <div
              className="p-4 rounded-lg border border-[#1e1e2e]"
              style={{ background: "#0f0f18" }}
            >
              <p className="text-xs text-[#4a4a6a] mb-1 tracking-widest uppercase">
                The fundamental flaw
              </p>
              <p className="text-sm text-[#e8e8f0] leading-relaxed">
                The MILP plan is optimal <em>for the forecast</em>. But Greek
                DAM prices are volatile — the forecast error has heavy tails.
                When the morning peak arrives at a different time or magnitude,
                the fixed schedule charges and discharges at the wrong moments.
              </p>
            </div>

            {/* Result callout */}
            <div
              className="p-5 rounded-lg border border-[#6b7280]/30"
              style={{ background: "rgba(107,114,128,0.05)" }}
            >
              <p className="text-xs text-[#4a4a6a] mb-2 tracking-widest uppercase">
                Forecast-MILP result
              </p>
              <p className="display-font text-4xl text-[#9ca3af]">65–70%</p>
              <p className="text-xs text-[#6b6b8b] mt-1">
                of perfect-foresight revenue captured
              </p>
            </div>

            <p className="text-xs text-[#4a4a6a] italic">
              This is the competitive benchmark. We beat it.
            </p>
          </motion.div>
        </div>

        {/* Right: diverging lines chart */}
        <motion.div
          variants={fadeUp}
          initial="hidden"
          animate={inView ? "visible" : "hidden"}
          transition={{ delay: 0.3 }}
        >
          <p className="text-xs text-[#4a4a6a] mb-1 tracking-widest uppercase">
            Forecast vs Realized prices — same day
          </p>
          <p className="text-xs text-[#3a3a5c] mb-4">
            The plan is made on the grey line. Reality is the white line.
          </p>
          <div
            className="p-4 rounded-lg border border-[#1e1e2e]"
            style={{ background: "#0f0f18" }}
          >
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={visible} margin={{ top: 4, right: 8, bottom: 4, left: 0 }}>
                <XAxis
                  dataKey="hour"
                  tickFormatter={(v) => `${Math.floor(v)}h`}
                  tick={{ fill: "#4a4a6a", fontSize: 10, fontFamily: "IBM Plex Mono" }}
                  axisLine={{ stroke: "#1e1e2e" }}
                  tickLine={false}
                  interval={11}
                />
                <YAxis
                  tick={{ fill: "#4a4a6a", fontSize: 10, fontFamily: "IBM Plex Mono" }}
                  axisLine={{ stroke: "#1e1e2e" }}
                  tickLine={false}
                  tickFormatter={(v) => `€${v}`}
                  width={45}
                />
                <Tooltip
                  contentStyle={{
                    background: "#0f0f18",
                    border: "1px solid #1e1e2e",
                    borderRadius: 6,
                    fontFamily: "IBM Plex Mono",
                    fontSize: 11,
                    color: "#e8e8f0",
                  }}
                  formatter={(v, name) => [
                    `€${Number(v)}/MWh`,
                    name === "realized" ? "Realized price" : "Forecast price",
                  ]}
                />
                <Legend
                  wrapperStyle={{
                    fontFamily: "IBM Plex Mono",
                    fontSize: 10,
                    color: "#6b6b8b",
                  }}
                  formatter={(value) =>
                    value === "realized" ? "Realized price" : "Forecast price"
                  }
                />
                <Line
                  type="monotone"
                  dataKey="realized"
                  stroke="#e8e8f0"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="forecast"
                  stroke="#6b7280"
                  strokeWidth={1.5}
                  strokeDasharray="4 4"
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Annotation */}
          <div className="mt-4 flex gap-4">
            <div className="flex items-center gap-2">
              <div className="w-6 h-0.5 bg-[#e8e8f0]" />
              <span className="text-xs text-[#6b6b8b]">Realized</span>
            </div>
            <div className="flex items-center gap-2">
              <div
                className="w-6 h-0.5"
                style={{
                  background:
                    "repeating-linear-gradient(90deg,#6b7280 0,#6b7280 4px,transparent 4px,transparent 8px)",
                }}
              />
              <span className="text-xs text-[#6b6b8b]">Forecast (plan basis)</span>
            </div>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
