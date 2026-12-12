import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// A relative base lets the built site run from any folder, with hash routes and no server rules.
// A host that serves the site at a fixed address without a trailing slash needs that address as the base:
// LIR_SITE_BASE=/projects/lostinrotation/ npm run build
const base = process.env.LIR_SITE_BASE || "./";
if (base !== "./" && !(base.startsWith("/") && base.endsWith("/"))) {
  throw new Error(`LIR_SITE_BASE must start and end with a slash, and it is ${JSON.stringify(base)}`);
}

export default defineConfig({
  base,
  plugins: [react()],
  build: { outDir: "dist", sourcemap: false },
  test: { environment: "jsdom", include: ["src/**/*.test.{ts,tsx}"], restoreMocks: true },
});
