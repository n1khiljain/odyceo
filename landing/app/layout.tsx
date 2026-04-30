import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Battery-RL · Greek DAM Optimization",
  description:
    "Imitation learning from a perfect-foresight MILP oracle, fine-tuned with PPO — capturing 80%+ of theoretical maximum revenue on the Greek Day-Ahead Market.",
  openGraph: {
    title: "Battery-RL · Greek DAM Optimization",
    description: "96 decisions. One battery. Maximum profit.",
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="noise-overlay">
      <body>{children}</body>
    </html>
  );
}
