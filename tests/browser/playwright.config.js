import { defineConfig } from "@playwright/test";

// BASE_URL unset: serve ../../web locally (needs web/pkg built first, see
// scripts/build-web.sh). BASE_URL set: test that URL, e.g. the deployed Space.
const baseURL = process.env.BASE_URL || "http://localhost:8123/";

export default defineConfig({
  testDir: ".",
  timeout: 20 * 60_000, // first load downloads 343 MB of weights
  reporter: [["list"]],
  use: { baseURL },
  webServer: process.env.BASE_URL ? undefined : {
    command: "python3 -m http.server 8123 --bind 127.0.0.1 --directory ../../web",
    url: "http://localhost:8123/",
    reuseExistingServer: true,
  },
});
