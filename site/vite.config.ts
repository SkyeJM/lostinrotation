import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// A relative base lets the built site run from any path, with hash routes and no server rules.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { outDir: "dist", sourcemap: false },
  test: { environment: "jsdom", include: ["src/**/*.test.{ts,tsx}"], restoreMocks: true },
});
