"use client";

import { motion } from "framer-motion";
import BatterySVG from "./BatterySVG";

export default function Hero() {
  return (
    <section className="relative min-h-screen flex flex-col items-center justify-center overflow-hidden">
      {/* Grid background */}
      <div
        className="absolute inset-0 opacity-[0.04]"
        style={{
          backgroundImage:
            "linear-gradient(#f59e0b 1px, transparent 1px), linear-gradient(90deg, #f59e0b 1px, transparent 1px)",
          backgroundSize: "60px 60px",
        }}
      />

      {/* Radial glow */}
      <div
        className="absolute inset-0"
        style={{
          background:
            "radial-gradient(ellipse 60% 50% at 50% 40%, rgba(245,158,11,0.07) 0%, transparent 70%)",
        }}
      />

      <div className="relative z-10 flex flex-col items-center text-center px-6 max-w-4xl mx-auto">
        {/* Battery */}
        <motion.div
          initial={{ opacity: 0, scale: 0.8 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 1, ease: "easeOut" }}
          className="mb-12"
        >
          <BatterySVG size={90} autoAnimate />
        </motion.div>

        {/* Eyebrow */}
        <motion.p
          className="section-number mb-6 tracking-[0.3em]"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.3, duration: 0.8 }}
        >
          Greek Day-Ahead Market · Battery Energy Storage
        </motion.p>

        {/* Headline */}
        <motion.h1
          className="display-font text-5xl md:text-7xl lg:text-8xl leading-[1.05] mb-8"
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.5, duration: 0.9, ease: "easeOut" }}
        >
          <span className="text-[#e8e8f0]">96 decisions.</span>
          <br />
          <span className="text-[#e8e8f0]">One battery.</span>
          <br />
          <span
            className="glow-text-amber"
            style={{ color: "#f59e0b" }}
          >
            Maximum profit.
          </span>
        </motion.h1>

        {/* Sub */}
        <motion.p
          className="text-sm md:text-base text-[#6b6b8b] max-w-xl leading-relaxed mb-14"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.9, duration: 0.8 }}
        >
          100 MWh · 50 MW · every 15 minutes
          <br />
          Imitation learning from a perfect-foresight oracle, fine-tuned with PPO.
        </motion.p>

        {/* Stats row */}
        <motion.div
          className="flex gap-8 md:gap-16 mb-16"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1.1, duration: 0.8 }}
        >
          {[
            { val: "80%+", label: "of perfect-foresight revenue" },
            { val: "vs 67%", label: "Forecast-MILP baseline" },
            { val: "2M", label: "PPO training steps" },
          ].map(({ val, label }) => (
            <div key={label} className="text-center">
              <p
                className="display-font text-3xl md:text-4xl glow-text-amber"
                style={{ color: "#f59e0b" }}
              >
                {val}
              </p>
              <p className="text-xs text-[#4a4a6a] mt-1 max-w-[120px] leading-tight">
                {label}
              </p>
            </div>
          ))}
        </motion.div>

        {/* Scroll cue */}
        <motion.div
          className="flex flex-col items-center gap-2 text-[#3a3a5c]"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1.4, duration: 0.8 }}
        >
          <span className="section-number">scroll to explore</span>
          <motion.div
            animate={{ y: [0, 8, 0] }}
            transition={{ repeat: Infinity, duration: 1.8, ease: "easeInOut" }}
          >
            <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
              <path
                d="M10 3v14M4 11l6 6 6-6"
                stroke="#f59e0b"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
                opacity="0.6"
              />
            </svg>
          </motion.div>
        </motion.div>
      </div>
    </section>
  );
}
