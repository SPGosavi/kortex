// Display helpers. Numbers always carry their unit (Console's voice: "a number
// without a unit is nothing").

const NBSP = "\u00a0";

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "unknown size";
  if (bytes < 1024) return `${bytes}${NBSP}B`;
  const [value, unit] = bytes < 1024 * 1024 ? [bytes / 1024, "KB"] : [bytes / 1024 / 1024, "MB"];
  return `${Number.isInteger(value) ? value : value.toFixed(1)}${NBSP}${unit}`;
}

/** "name matches common target convention; clean target" → "Name matches common target convention; clean target." */
export function asSentence(text: string): string {
  const t = text.trim();
  if (!t) return t;
  return `${t[0].toUpperCase()}${t.slice(1)}${/[.!?]$/.test(t) ? "" : "."}`;
}

export function formatCount(n: number | null | undefined): string {
  return n === null || n === undefined ? "pending" : n.toLocaleString("en-US");
}

export function formatPct(fraction: number): string {
  if (fraction === 0) return "0%";
  if (fraction < 0.001) return "<0.1%";
  return `${(fraction * 100).toFixed(fraction < 0.1 ? 1 : 0)}%`;
}

export function formatNumber(n: number): string {
  const abs = Math.abs(n);
  if (abs !== 0 && (abs >= 1e6 || abs < 1e-3)) return n.toExponential(2);
  return n.toLocaleString("en-US", { maximumFractionDigits: abs >= 100 ? 1 : 3 });
}

export function formatWhen(iso: string): string {
  return new Date(iso).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export const SEMANTIC_LABEL: Record<string, { simple: string; learn: string }> = {
  numeric: { simple: "Number", learn: "numeric" },
  currency: { simple: "Money", learn: "currency" },
  categorical: { simple: "Category", learn: "categorical" },
  boolean: { simple: "Yes or no", learn: "boolean" },
  datetime: { simple: "Date", learn: "datetime" },
  text: { simple: "Free text", learn: "text" },
  id: { simple: "Identifier", learn: "id" },
};
