import { test, expect, chromium } from "@playwright/test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const testImage = join(here, "../../test_images/test_image.jpg");

// A fresh on-disk profile per run: no cached weights, no service state.
// (A persistent profile, unlike the default in-memory context, gets a
// realistic Cache API quota for the 343 MB weights.)
test("classifies an uploaded photo from a clean profile, then reloads from cache", async ({ baseURL }) => {
  const profile = mkdtempSync(join(tmpdir(), "vit-pet-profile-"));
  const context = await chromium.launchPersistentContext(profile, { headless: true });
  const errors = [];
  try {
    const page = context.pages()[0] ?? await context.newPage();
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => {
      if (m.type() === "error" && !/format could not be determined|Unsupported|decode/i.test(m.text())) errors.push(m.text());
    });

    await page.goto(baseURL);
    await expect(page.getByRole("heading", { name: "Which breed is this?" })).toBeVisible();
    // Clean profile: no cached weights. (The worker may already have opened
    // the cache by now, so check its entries rather than its name.)
    const cachedEntries = () => page.evaluate(async () =>
      (await (await caches.open("vit-pet-classifier-weights-v1")).keys()).map((r) => r.url));
    expect(await cachedEntries()).toEqual([]);

    // Upload right away; the page queues it until the model is ready.
    const t0 = Date.now();
    await page.setInputFiles("#file-input", testImage);
    await expect(page.locator("#working")).toBeVisible(); // queued/running indicator
    const first = page.locator(".result").first();
    await expect(first.locator(".result-name")).toHaveText("Yorkshire Terrier", { timeout: 18 * 60_000 });
    await expect(page.locator(".result")).toHaveCount(5);
    await expect(page.locator("#status-text")).toContainText("Model ready");
    const firstRun = {
      total_s: (Date.now() - t0) / 1000,
      status: await page.locator("#status-text").textContent(),
      timing: await page.locator("#timing").textContent(),
    };

    expect(await cachedEntries()).toHaveLength(1);

    // Second visit in the same profile: weights come from the Cache API.
    await page.reload();
    await expect(page.locator("#status-text")).toContainText("Loaded from cache", { timeout: 5 * 60_000 });
    await page.getByRole("button", { name: "Samoyed" }).click();
    await expect(page.locator("#elapsed")).toContainText("Running the model");
    await expect(first.locator(".result-name")).toHaveText("Samoyed", { timeout: 60_000 });
    await expect(page.locator("#working")).toBeHidden();
    const secondRun = {
      status: await page.locator("#status-text").textContent(),
      timing: await page.locator("#timing").textContent(),
    };

    // A file that isn't an image gets a clear message, not a crash.
    await page.setInputFiles("#file-input", {
      name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("not an image"),
    });
    await expect(page.locator("#guess-state")).toContainText("couldn't be read as an image");
    await expect(page.locator(".result")).toHaveCount(0);

    console.log(JSON.stringify({ baseURL, firstRun, secondRun }, null, 2));
    test.info().annotations.push({ type: "timings", description: JSON.stringify({ firstRun, secondRun }) });
    expect(errors).toEqual([]);
  } finally {
    await context.close();
    rmSync(profile, { recursive: true, force: true });
  }
});
