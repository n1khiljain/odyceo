"use client";

import { motion, useAnimationFrame } from "framer-motion";
import { useRef, useState } from "react";

interface BatterySVGProps {
  size?: number;
  /** 0–1, controlled externally */
  soc?: number;
  /** animate automatically when soc is not provided */
  autoAnimate?: boolean;
  className?: string;
}

export default function BatterySVG({
  size = 120,
  soc: externalSoc,
  autoAnimate = false,
  className = "",
}: BatterySVGProps) {
  const [internalSoc, setInternalSoc] = useState(0.5);
  const [phase, setPhase] = useState<"charge" | "discharge" | "idle">("idle");
  const tRef = useRef(0);

  useAnimationFrame((t) => {
    if (!autoAnimate || externalSoc !== undefined) return;
    tRef.current = t / 1000;
    // Cycle: charge 3s → hold 1s → discharge 3s → hold 1s
    const cycle = 8;
    const pos = (tRef.current % cycle) / cycle;
    let soc: number;
    let p: "charge" | "discharge" | "idle";
    if (pos < 0.375) {
      soc = 0.1 + (pos / 0.375) * 0.8;
      p = "charge";
    } else if (pos < 0.5) {
      soc = 0.9;
      p = "idle";
    } else if (pos < 0.875) {
      soc = 0.9 - ((pos - 0.5) / 0.375) * 0.8;
      p = "discharge";
    } else {
      soc = 0.1;
      p = "idle";
    }
    setInternalSoc(soc);
    setPhase(p);
  });

  const activeSoc = externalSoc !== undefined ? externalSoc : internalSoc;
  const color =
    phase === "charge" || (externalSoc !== undefined && activeSoc > 0.5)
      ? "#f59e0b"
      : "#3b82f6";

  const W = size;
  const H = size * 1.8;
  const bW = W * 0.7;
  const bH = H * 0.85;
  const bX = (W - bW) / 2;
  const bY = H * 0.12;
  const termW = bW * 0.35;
  const termH = H * 0.08;
  const termX = (W - termW) / 2;
  const fillH = bH * activeSoc * 0.88;
  const fillY = bY + bH * 0.06 + bH * 0.88 * (1 - activeSoc);

  const glowOpacity = autoAnimate
    ? phase === "idle"
      ? 0.2
      : 0.6
    : 0.4;

  return (
    <svg
      width={W}
      height={H}
      viewBox={`0 0 ${W} ${H}`}
      className={className}
      style={{ overflow: "visible" }}
    >
      <defs>
        <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
          <feGaussianBlur stdDeviation="4" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
        <linearGradient id="fillGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.9" />
          <stop offset="100%" stopColor={color} stopOpacity="0.5" />
        </linearGradient>
        <clipPath id="batteryClip">
          <rect
            x={bX + 2}
            y={bY + 2}
            width={bW - 4}
            height={bH - 4}
            rx={4}
          />
        </clipPath>
      </defs>

      {/* Terminal nub */}
      <rect
        x={termX}
        y={0}
        width={termW}
        height={termH}
        rx={3}
        fill="#1e1e2e"
        stroke="#3a3a5c"
        strokeWidth={1.5}
      />

      {/* Battery body */}
      <rect
        x={bX}
        y={bY}
        width={bW}
        height={bH}
        rx={6}
        fill="#0f0f18"
        stroke="#3a3a5c"
        strokeWidth={2}
        filter="url(#glow)"
      />

      {/* Glow halo behind fill */}
      <rect
        x={bX + 2}
        y={fillY}
        width={bW - 4}
        height={fillH}
        rx={4}
        fill={color}
        opacity={glowOpacity}
        clipPath="url(#batteryClip)"
        filter="url(#glow)"
      />

      {/* Fill level */}
      <motion.rect
        x={bX + 2}
        y={fillY}
        width={bW - 4}
        height={fillH}
        rx={4}
        fill="url(#fillGrad)"
        clipPath="url(#batteryClip)"
        animate={{ y: fillY, height: fillH }}
        transition={{ duration: 0.3, ease: "easeOut" }}
      />

      {/* Tick marks */}
      {[0.25, 0.5, 0.75].map((pct) => (
        <line
          key={pct}
          x1={bX + 4}
          y1={bY + bH * 0.06 + bH * 0.88 * (1 - pct)}
          x2={bX + 12}
          y2={bY + bH * 0.06 + bH * 0.88 * (1 - pct)}
          stroke="#2a2a3e"
          strokeWidth={1}
        />
      ))}

      {/* SoC percentage label */}
      <text
        x={W / 2}
        y={bY + bH / 2 + 5}
        textAnchor="middle"
        fill={color}
        fontSize={size * 0.14}
        fontFamily="IBM Plex Mono, monospace"
        fontWeight="600"
        filter="url(#glow)"
      >
        {Math.round(activeSoc * 100)}%
      </text>
    </svg>
  );
}
