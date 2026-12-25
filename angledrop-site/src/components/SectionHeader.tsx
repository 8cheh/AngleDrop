"use client";

import React from "react";
import { motion } from "framer-motion";

interface SectionHeaderProps {
  eyebrow: string;
  title: React.ReactNode;
  subtitle?: string;
  align?: "left" | "center";
  className?: string;
}

/**
 * 全站统一瑞士精密排版头组件：
 * 严格控制字号阶梯、负字距、行高与导语宽度，保证字块摆放达到发布验收级秩序感。
 */
export function SectionHeader({
  eyebrow,
  title,
  subtitle,
  align = "left",
  className = "",
}: SectionHeaderProps) {
  const isCenter = align === "center";
  return (
    <motion.div
      initial={{ opacity: 0, y: 18 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.35 }}
      transition={{ duration: 0.58, ease: [0.22, 1, 0.36, 1] }}
      className={`${isCenter ? "text-center mx-auto max-w-3xl" : "max-w-[820px]"} ${className}`}
    >
      <div className="text-[11px] font-mono font-semibold uppercase tracking-[0.22em] text-zinc-500 dark:text-zinc-400 mb-3">
        {eyebrow}
      </div>
      <h2 className="text-[30px] sm:text-[42px] lg:text-[46px] font-bold tracking-[-0.036em] leading-[1.18] [text-wrap:balance] apple-headline-gradient">
        {title}
      </h2>
      {subtitle && (
        <p
          className={`mt-4 text-[15px] sm:text-[16.5px] leading-[1.72] text-zinc-600 dark:text-zinc-400 ${
            isCenter ? "max-w-[600px] mx-auto" : "max-w-[620px]"
          }`}
        >
          {subtitle}
        </p>
      )}
    </motion.div>
  );
}
