"use client";

import { motion, useInView } from "framer-motion";
import { useRef } from "react";
import BatterySVG from "./BatterySVG";

export default function Footer() {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-40px" });

  return (
    <footer
      className="border-t border-[#1e1e2e] py-20 px-6 md:px-16"
      ref={ref}
      style={{ background: "#0f0f18" }}
    >
      <div className="max-w-6xl mx-auto">
        <motion.div
          className="flex flex-col md:flex-row items-start md:items-center justify-between gap-10"
          initial={{ opacity: 0, y: 20 }}
          animate={inView ? { opacity: 1, y: 0 } : {}}
          transition={{ duration: 0.7 }}
        >
          {/* Left: brand */}
          <div className="flex items-center gap-5">
            <BatterySVG size={36} autoAnimate />
            <div>
              <p
                className="display-font text-2xl"
                style={{ color: "#e8e8f0" }}
              >
                battery-rl
              </p>
              <p className="text-xs text-[#4a4a6a] mt-0.5">
                Greek DAM Battery Optimization
              </p>
            </div>
          </div>

          {/* Right: links + summary */}
          <div className="flex flex-col items-start md:items-end gap-3">
            <div className="flex gap-4 text-xs text-[#4a4a6a]">
              <a
                href="https://github.com"
                target="_blank"
                rel="noopener noreferrer"
                className="hover:text-[#f59e0b] transition-colors"
              >
                GitHub ↗
              </a>
              <a
                href="https://transparency.entsoe.eu"
                target="_blank"
                rel="noopener noreferrer"
                className="hover:text-[#f59e0b] transition-colors"
              >
                ENTSO-E ↗
              </a>
              <a
                href="https://www.henex.gr"
                target="_blank"
                rel="noopener noreferrer"
                className="hover:text-[#f59e0b] transition-colors"
              >
                HEnEx ↗
              </a>
            </div>
            <p className="text-[10px] text-[#2a2a3e] text-right max-w-xs leading-relaxed">
              Imitation learning from a perfect-foresight MILP oracle,
              fine-tuned with PPO. 100 MWh · 50 MW · Greek Day-Ahead Market.
            </p>
          </div>
        </motion.div>

        {/* Bottom bar */}
        <motion.div
          className="mt-12 pt-6 border-t border-[#1e1e2e] flex flex-wrap gap-6 justify-between items-center"
          initial={{ opacity: 0 }}
          animate={inView ? { opacity: 1 } : {}}
          transition={{ delay: 0.3, duration: 0.7 }}
        >
          <div className="flex gap-8">
            {[
              { label: "PPO result", val: "82.2% of oracle" },
              { label: "Forecast-MILP", val: "66.8% of oracle" },
              { label: "Training", val: "2M PPO steps" },
              { label: "Test period", val: "Oct 2025 – Apr 2026" },
            ].map(({ label, val }) => (
              <div key={label}>
                <p className="text-[10px] text-[#3a3a5a] tracking-widest uppercase mb-0.5">
                  {label}
                </p>
                <p className="text-xs text-[#6b6b8b]">{val}</p>
              </div>
            ))}
          </div>
          <p className="text-[10px] text-[#2a2a3a]">
            battery-rl · odyceo
          </p>
        </motion.div>
      </div>
    </footer>
  );
}
