import React from "react";
import { Navbar } from "@/components/Navbar";
import { ScrollShowcase } from "@/components/ScrollShowcase";
import { DropDescentJourney } from "@/components/DropDescentJourney";
import { BentoShowcase } from "@/components/BentoShowcase";
import { KineticStatsBand } from "@/components/KineticStatsBand";
import { HeroSection } from "@/components/HeroSection";
import { PhilosophySection } from "@/components/PhilosophySection";
import { PipelineSection } from "@/components/PipelineSection";
import { WorkbenchesSection } from "@/components/WorkbenchesSection";
import { ScienceCoreLab } from "@/components/ScienceCoreLab";
import { SimulatorShowcase } from "@/components/SimulatorShowcase";
import { BenchmarksSection } from "@/components/BenchmarksSection";
import { ResearchSection } from "@/components/ResearchSection";
import { GetStartedSection } from "@/components/GetStartedSection";

export default function HomePage() {
  return (
    <div className="min-h-screen flex flex-col">
      <Navbar />
      <main className="flex-1">
        {/* 第一段：先秀一波（7 幕 Liquid Glass 游标剧场 → 一滴水下坠电影级拉片长卷 → Bento 追光墙 → 巨幕数字流） */}
        <ScrollShowcase />
        <DropDescentJourney />
        <BentoShowcase />
        <KineticStatsBand />

        {/* 第二段：硬核极客技术详情页（双主题精密排版 + 6 大交互实验室） */}
        <HeroSection />
        <PhilosophySection />
        <PipelineSection />
        <WorkbenchesSection />
        <ScienceCoreLab />
        <SimulatorShowcase />
        <BenchmarksSection />
        <ResearchSection />
        <GetStartedSection />
      </main>
    </div>
  );
}
