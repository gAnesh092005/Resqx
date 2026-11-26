import type { NextConfig } from "next";

// The browser only talks to this Next.js server. Requests to /api/* are forwarded to the
// FastAPI backend (the real simulator and RESQ-X engine), so no CORS setup is needed.
const API = process.env.RESQX_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  cacheComponents: true,
  partialPrefetching: true,
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};

export default nextConfig;
