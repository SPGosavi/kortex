"use client";

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

/**
 * Simple / Learn (Plan §1): one product, two levels of disclosure. Simple talks
 * in plain words; Learn shows the measurements and how they were made.
 */
export type Mode = "simple" | "learn";

const ModeContext = createContext<{ mode: Mode; setMode: (m: Mode) => void }>({
  mode: "simple",
  setMode: () => {},
});

const STORAGE_KEY = "kortex.mode";

export function ModeProvider({ children }: { children: ReactNode }) {
  const [mode, setModeState] = useState<Mode>("simple");

  useEffect(() => {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "simple" || saved === "learn") setModeState(saved);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.mode = mode;
  }, [mode]);

  const setMode = useCallback((m: Mode) => {
    setModeState(m);
    window.localStorage.setItem(STORAGE_KEY, m);
  }, []);

  return <ModeContext.Provider value={{ mode, setMode }}>{children}</ModeContext.Provider>;
}

export const useMode = () => useContext(ModeContext);
