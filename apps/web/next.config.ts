import type { NextConfig } from "next";

// Same origin in development, exactly like production behind Caddy (ADR-005):
// the browser only ever talks to this server, which forwards /api to the BFF.
const BFF_URL = (process.env.BFF_URL ?? "http://localhost:4000").replace(/\/+$/, "");

const config: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  output: "standalone",
  transpilePackages: ["@kortex/contracts"],
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${BFF_URL}/api/:path*` }];
  },
};

export default config;
