import type { NumericSummary } from "@kortex/contracts";

import { formatNumber } from "@/lib/format";

/** A distribution drawn from the profiler's real histogram counts (a chart, not decoration). */
export function Histogram({ column, summary }: { column: string; summary: NumericSummary }) {
  const counts = summary.histogram_counts;
  const max = Math.max(1, ...counts);
  const w = 120;
  const h = 28;
  const gap = 1;
  const bw = (w - gap * (counts.length - 1)) / counts.length;
  return (
    <svg
      className="histogram"
      viewBox={`0 0 ${w} ${h}`}
      role="img"
      aria-label={`Distribution of ${column}: ${counts.length} bins from ${formatNumber(summary.min)} to ${formatNumber(summary.max)}`}
    >
      {counts.map((c, i) => {
        const bh = Math.max(c > 0 ? 1 : 0, (c / max) * h);
        return <rect key={i} x={i * (bw + gap)} y={h - bh} width={bw} height={bh} fill="currentColor" />;
      })}
    </svg>
  );
}
