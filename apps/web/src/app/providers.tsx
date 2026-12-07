"use client";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig } from "framer-motion";
import { useState, type ReactNode } from "react";

import { ToastProvider } from "@/components/Toast";
import { ApiError } from "@/lib/api";
import { ModeProvider } from "@/lib/mode";

export function Providers({ children }: { children: ReactNode }) {
  const [client] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            staleTime: 10_000,
            refetchOnWindowFocus: false,
            // Don't retry what won't change: not found, forbidden, signed out.
            retry: (count, err) =>
              !(err instanceof ApiError && err.status >= 400 && err.status < 500) && count < 2,
          },
        },
      }),
  );
  return (
    <MotionConfig reducedMotion="user">
      <QueryClientProvider client={client}>
        <ModeProvider>
          <ToastProvider>{children}</ToastProvider>
        </ModeProvider>
      </QueryClientProvider>
    </MotionConfig>
  );
}
