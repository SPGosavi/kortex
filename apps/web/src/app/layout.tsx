import type { Metadata } from "next";
import { Atkinson_Hyperlegible_Mono, Host_Grotesk } from "next/font/google";
import type { ReactNode } from "react";

import { Providers } from "./providers";

import "./app.css";

// Self-hosted at build time by next/font; the tokens read these variables.
const hostGrotesk = Host_Grotesk({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-host-grotesk",
  display: "swap",
});
const atkinsonMono = Atkinson_Hyperlegible_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-atkinson-mono",
  display: "swap",
  // next/font has no metrics for this face; the token falls back to ui-monospace.
  adjustFontFallback: false,
});

export const metadata: Metadata = {
  title: { default: "Kortex", template: "%s | Kortex" },
  description: "Upload a spreadsheet, see what's in it, and train a model you understand.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${hostGrotesk.variable} ${atkinsonMono.variable}`} data-mode="simple">
      <body>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
