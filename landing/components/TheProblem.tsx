"use client";

import { motion, useInView, useScroll, useTransform } from "framer-motion";
import { useRef, useState, useEffect } from "react";
import BatterySVG from "./BatterySVG";

const SLOTS = [
  {
    time: "00:00 – 07:00",
    price: "~€55/MWh",
    action: "Charge",
    color: "#3b82f6",
    desc: "Overnight low demand. Prices dip. Battery fills up.",
    soc: 0.85,
  },
  {
    time: "07:00 – 10:00",
    price: "~€140/MWh",
    action: "Discharge",
    color: "#f59e0b",
    desc: "Morning ramp. Demand surges. Battery earns the spread.",
    soc: 0.45,
  },
  {
    time: "10:00 – 17:00",
    price: "~€80/MWh",
    action: "Idle / recharge",
    color: "#4a4a6a",
    desc: "Midday solar suppresses prices. Rest or top up.",
    soc: 0.6,
  },
  {
    time: "17:00 – 21:00",
    price: "~€210/MWh",
    action: "Discharge",
    color: "#f59e0b",
    desc: "Evening peak. Highest prices of the day. Full discharge.",
    soc: 0.15,
  },
];

export default function TheProblem() {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-80px" });
  const [activeSlot, setActiveSlot] = useState(0);

  useEffect(() => {
    if (!inView) return;
    const timer = setInterval(() => {
      setActiveSlot((s) => (s + 1) % SLOTS.length);
    }, 2200);
    return () => clearInterval(timer);
  }, [inView]);

  const fadeUp = {
    hidden: { opacity: 0, y: 30 },
    visible: { opacity: 1, y: 0 },
  };

  const currentSoc = SLOTS[activeSlot].soc;

  return (
    <section className="py-28 px-6 md:px-16 max-w-6xl mx-auto" ref={ref}>
      <motion.p
        className="section-number mb-4"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
      >
        02 / The Problem
      </motion.p>

      <motion.h2
        className="display-font text-4xl md:text-5xl mb-6 text-[#e8e8f0] leading-tight"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.1 }}
      >
        Timing is everything.
        <br />
        But prices are unknown.
      </motion.h2>

      <motion.p
        className="text-sm text-[#8888aa] max-w-xl mb-16 leading-relaxed"
        variants={fadeUp}
        initial="hidden"
        animate={inView ? "visible" : "hidden"}
        transition={{ delay: 0.2 }}
      >
        An optimal operator charges when prices are low and discharges at the peak —
        but the 96 slot prices are only available{" "}
        <span className="text-[#f59e0b]">after the market clears at 11 pm</span>.
        Real decisions must be made under forecast uncertainty.
      </motion.p>

      <div className="grid md:grid-cols-2 gap-12 items-center">
        {/* Battery visual */}
        <motion.div
          className="flex flex-col items-center gap-6"
          variants={fadeUp}
          initial="hidden"
          animate={inView ? "visible" : "hidden"}
          transition={{ delay: 0.3 }}
        >
          <p className="text-xs text-[#4a4a6a] tracking-widest uppercase">
            Battery state of charge
          </p>
          <BatterySVG size={110} soc={currentSoc} />
          <div
            className="px-4 py-2 rounded-full border text-xs font-medium tracking-wide"
            style={{
              borderColor: SLOTS[activeSlot].color + "60",
              color: SLOTS[activeSlot].color,
              background: SLOTS[activeSlot].color + "12",
            }}
          >
            {SLOTS[activeSlot].action} · {SLOTS[activeSlot].price}
          </div>
          <div className="flex gap-6">
            <div className="flex items-center gap-2">
              <div className="w-2.5 h-2.5 rounded-full bg-[#3b82f6]" />
              <span className="text-xs text-[#6b6b8b]">Charging</span>
            </div>
            <div className="flex items-center gap-2">
              <div className="w-2.5 h-2.5 rounded-full bg-[#f59e0b]" />
              <span className="text-xs text-[#6b6b8b]">Discharging</span>
            </div>
          </div>
        </motion.div>

        {/* Slot timeline */}
        <motion.div
          className="space-y-3"
          variants={fadeUp}
          initial="hidden"
          animate={inView ? "visible" : "hidden"}
          transition={{ delay: 0.35 }}
        >
          {SLOTS.map((slot, i) => (
            <motion.div
              key={slot.time}
              onClick={() => setActiveSlot(i)}
              className="flex gap-4 p-4 rounded-lg border cursor-pointer transition-colors"
              animate={{
                borderColor:
                  activeSlot === i
                    ? slot.color + "50"
                    : "#1e1e2e",
                background:
                  activeSlot === i
                    ? slot.color + "08"
                    : "#0f0f18",
              }}
              transition={{ duration: 0.3 }}
            >
              <div
                className="w-1 rounded-full flex-shrink-0 transition-colors"
                style={{ background: activeSlot === i ? slot.color : "#2a2a3e" }}
              />
              <div className="flex-1">
                <div className="flex gap-3 items-baseline mb-1 flex-wrap">
                  <span className="text-xs text-[#4a4a6a]">{slot.time}</span>
                  <span
                    className="text-xs font-medium"
                    style={{ color: activeSlot === i ? slot.color : "#6b6b8b" }}
                  >
                    {slot.action}
                  </span>
                  <span className="text-xs text-[#e8e8f0] ml-auto">{slot.price}</span>
                </div>
                <p className="text-xs text-[#6b6b8b]">{slot.desc}</p>
              </div>
            </motion.div>
          ))}

          {/* Punchline */}
          <div
            className="p-5 rounded-lg border border-[#f59e0b]/20 mt-6"
            style={{ background: "rgba(245,158,11,0.04)" }}
          >
            <p className="text-sm text-[#e8e8f0] leading-relaxed">
              <span className="text-[#f59e0b]">In hindsight</span>, the optimal
              schedule is trivial. In practice, a naive strategy built on
              forecasts leaves{" "}
              <span className="text-[#f59e0b] font-medium">30–35% of revenue
              on the table</span>.
            </p>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
