import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const api = ["/ask", "/answers", "/documents", "/reviews", "/login", "/logout", "/guest", "/me"];

export default defineConfig({
  plugins: [react()],
  // FastAPI serves the built files, so production has one origin and needs no CORS
  build: { outDir: "../app/static", emptyOutDir: true },
  server: { proxy: Object.fromEntries(api.map((p) => [p, "http://127.0.0.1:8000"])) },
  test: { environment: "jsdom" },
});
