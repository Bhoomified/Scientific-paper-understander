import { defineConfig, devices } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";

const port = Number(process.env.E2E_PORT ?? 8765);
const python = process.env.PYTHON ?? "python";
const serverDir = join(tmpdir(), `papertrace-e2e-${Date.now()}`);

/**
 * One smoke test against the real API serving the built web app (run `npm run build` first).
 * The server runs from the repository root with a fresh result cache, so every run explains the paper again.
 */
export default defineConfig({
  testDir: "./e2e",
  timeout: 120_000,
  expect: { timeout: 60_000 },
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: { baseURL: `http://127.0.0.1:${port}`, trace: "off", ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } },
  webServer: {
    // e2e_fixture.py points the server at checkpoints/m1_tiny, or trains a tiny fixture M1 when it is missing (CI).
    command: `${python} scripts/e2e_fixture.py ${serverDir} && ${python} -m uvicorn papertrace.api.main:app --host 127.0.0.1 --port ${port}`,
    cwd: "..",
    url: `http://127.0.0.1:${port}/api/health`,
    timeout: 120_000,
    reuseExistingServer: false,
    env: { PAPERTRACE_CACHE_DIR: join(serverDir, "cache"), PAPERTRACE_CONFIG: join(serverDir, "pipeline.yaml"), PAPERTRACE_OLLAMA_URL: "http://127.0.0.1:9" },
  },
});
