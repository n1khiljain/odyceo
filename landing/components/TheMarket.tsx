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
  ReferenceLine,
} from "recharts";
import { generateDamPriceCurve } from "@/lib/mockData";

const priceData = generateDamPriceCurve().filter((_, i) => i % 2 === 0); // downsample to 48

export default function TheMarket() {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-100px" });
  const [visibleCount, setVisibleCount] = useState(0);

  useEffect(() => {
    if (!inView) return;
    let frame = 0;
    const total = priceData.length;
    const interval = setInterval(() => {
      frame += 3;
      setVisibleCount(Math.min(frame, total));
      if (frame >= total) clearInterval(interval);
    }, 30);
    return () => clearInterval(interval);
  }, [inView]);

  const visible = priceData.slice(0, visibleCount);
  const minPrice = Math.min(...priceData.map((d) => d.realized));
  const maxPrice = Math.max(...priceData.map((d) => d.realized));

  const fadeUp = {
    hidden: { opacity: 0, y: 30 },
    visible: { opacity: 1, y: 0 },
  };

  return (
    <section className="py-28 px-6 md:px-16 max-w-6xl mx-auto" ref={ref}>
      <motion.p
        className="section-number mb-4"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ duration: 0.6 }}
      >
        01 / The Market
      </motion.p>

      <div className="grid md:grid-cols-2 gap-16 items-start">
        {/* Left: explanation */}
        <div>
          <motion.h2
            className="display-font text-4xl md:text-5xl mb-8 leading-tight text-[#e8e8f0]"
            variants={fadeUp}
            initial="hidden"
            animate={inView ? "visible" : "hidden"}
            transition={{ delay: 0.1, duration: 0.7 }}
          >
            Electricity is sold
            <br />
            the night before
            <br />
            it&apos;s used.
          </motion.h2>

          <motion.div
            className="space-y-5 text-sm text-[#8888aa] leading-relaxed"
            variants={fadeUp}
            initial="hidden"
            animate={inView ? "visible" : "hidden"}
            transition={{ delay: 0.2, duration: 0.7 }}
          >
            <p>
              Every day at <span className="text-[#f59e0b]">11 pm Athens time</span>, the Greek
              Day-Ahead Market (HEnEx DAM) clears prices for each 15-minute slot of
              the following day — 96 slots in total.
            </p>
            <p>
              A large-scale battery can exploit the daily price spread by{" "}
              <span className="text-[#93c5fd]">charging</span> when electricity is
              cheap and{" "}
              <span className="text-[#f59e0b]">discharging</span> when it is
              expensive.
            </p>
            <p>
              The battery earns the <em>spread</em> between sell price and buy
              price, minus a degradation cost of{" "}
              <span className="text-[#e8e8f0]">€5/MWh throughput</span>.
            </p>
          </motion.div>

          {/* Callout box */}
          <motion.div
            className="mt-8 p-5 border border-[#f59e0b]/20 rounded-lg"
            style={{ background: "rgba(245,158,11,0.04)" }}
            variants={fadeUp}
            initial="hidden"
            animate={inView ? "visible" : "hidden"}
            transition={{ delay: 0.35, duration: 0.7 }}
          >
            <p className="text-xs text-[#6b6b8b] mb-2 tracking-widest uppercase">
              Typical daily price range
            </p>
            <p className="display-font text-3xl" style={{ color: "#f59e0b" }}>
              40 – 250{" "}
              <span className="text-xl text-[#8888aa]">EUR / MWh</span>
            </p>
            <p className="text-xs text-[#6b6b8b] mt-2">
              That spread × 50 MW × hours = the profit opportunity
            </p>
          </motion.div>
        </div>

        {/* Right: animated price chart */}
        <motion.div
          variants={fadeUp}
          initial="hidden"
          animate={inView ? "visible" : "hidden"}
          transition={{ delay: 0.3, duration: 0.7 }}
        >
          <p className="text-xs text-[#4a4a6a] mb-3 tracking-widest uppercase">
            Typical DAM price curve — one day
          </p>
          <div
            className="p-4 rounded-lg border border-[#1e1e2e]"
            style={{ background: "#0f0f18" }}
          >
            <ResponsiveContainer width="100%" height={260}>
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
                  formatter={(v) => [`€${Number(v)}/MWh`, "Price"]}
                  labelFormatter={(l) => `${Math.floor(l as number)}:${((l as number) % 1 * 60).toFixed(0).padStart(2, "0")}`}
                />
                <ReferenceLine
                  y={minPrice}
                  stroke="#3b82f6"
                  strokeDasharray="3 3"
                  strokeOpacity={0.4}
                  label={{ value: "cheap", fill: "#3b82f6", fontSize: 9, fontFamily: "IBM Plex Mono" }}
                />
                <ReferenceLine
                  y={maxPrice}
                  stroke="#f59e0b"
                  strokeDasharray="3 3"
                  strokeOpacity={0.4}
                  label={{ value: "peak", fill: "#f59e0b", fontSize: 9, fontFamily: "IBM Plex Mono" }}
                />
                <Line
                  type="monotone"
                  dataKey="realized"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="flex justify-between mt-3 text-xs text-[#4a4a6a]">
            <span>00:00</span>
            <span>12:00</span>
            <span>23:45</span>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
