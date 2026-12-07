"use client";

import { Clock } from "lucide-react";
import { useEffect, useState } from "react";

const COLD_START_DELAY_SEC = 5;

export function ColdStartBanner({
  active,
  stage,
}: {
  active: boolean;
  stage: "profiling" | "training";
}) {
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    if (!active) {
      setElapsed(0);
      return;
    }
    const started = Date.now();
    const timer = setInterval(() => {
      setElapsed(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => clearInterval(timer);
  }, [active]);

  if (!active || elapsed < COLD_START_DELAY_SEC) return null;

  const taskLabel = stage === "profiling" ? "profiling" : "training";

  return (
    <div className="cold-start-banner" role="status" aria-live="polite">
      <Clock size={16} aria-hidden="true" />
      <span>
        Waking ML worker (~30–50s on Render free tier). Your {taskLabel} job is queued and starts automatically once the worker is ready.
      </span>
      <span className="measured">{elapsed}s</span>
    </div>
  );
}
