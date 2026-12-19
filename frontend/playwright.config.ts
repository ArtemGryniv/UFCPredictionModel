import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "tests/e2e",
  timeout: 45000,
  workers: 2,
  use: { baseURL: "http://127.0.0.1:5187", screenshot: "only-on-failure" },
  webServer: [
    {
      command: "../.venv/bin/python -B -m uvicorn api:app --app-dir .. --port 8137",
      url: "http://127.0.0.1:8137/api/v1/health",
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --port 5187 --strictPort",
      env: { API_TARGET: "http://127.0.0.1:8137" },
      url: "http://127.0.0.1:5187",
    },
  ],
});
