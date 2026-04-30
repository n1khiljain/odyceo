import Hero from "@/components/Hero";
import TheMarket from "@/components/TheMarket";
import TheProblem from "@/components/TheProblem";
import NaiveApproach from "@/components/NaiveApproach";
import OurApproach from "@/components/OurApproach";
import Results from "@/components/Results";
import UnderTheHood from "@/components/UnderTheHood";
import Footer from "@/components/Footer";

export default function Home() {
  return (
    <main>
      <Hero />
      <TheMarket />
      <TheProblem />
      <NaiveApproach />
      <OurApproach />
      <Results />
      <UnderTheHood />
      <Footer />
    </main>
  );
}
