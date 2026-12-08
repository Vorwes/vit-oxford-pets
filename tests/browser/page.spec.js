import { test, expect, chromium } from "@playwright/test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const testImage = join(here, "../../test_images/test_image.jpg");

// Errors the page logs on purpose for the failure cases exercised below.
const EXPECTED_CONSOLE_ERRORS = /^Unreadable image|Failed to load resource: the server responded with a status of 404/;

// A fresh on-disk profile per test: no cached weights, no service state.
// (A persistent profile, unlike the default in-memory context, gets a
// realistic Cache API quota for the 343 MB weights.)
async function withCleanProfile(fn) {
  const profile = mkdtempSync(join(tmpdir(), "vit-pet-profile-"));
  const context = await chromium.launchPersistentContext(profile, { headless: true });
  const errors = [];
  try {
    const page = context.pages()[0] ?? await context.newPage();
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => {
      if (m.type() === "error" && !EXPECTED_CONSOLE_ERRORS.test(m.text())) errors.push(m.text());
    });
    // The worker may open the cache before the test looks, so check its
    // entries rather than whether it exists.
    const cachedEntries = () => page.evaluate(async () =>
      (await (await caches.open("vit-pet-classifier-weights-v1")).keys()).map((r) => r.url));
    await fn(page, cachedEntries);
    return errors;
  } finally {
    await context.close();
    rmSync(profile, { recursive: true, force: true });
  }
}

test("classifies an uploaded photo from a clean profile, then reloads from cache", async ({ baseURL }) => {
  const errors = await withCleanProfile(async (page, cachedEntries) => {
    await page.goto(baseURL);
    await expect(page.getByRole("heading", { name: "Which breed is this?" })).toBeVisible();
    expect(await cachedEntries()).toEqual([]);

    const breeds = page.locator(".breed-list li");
    await expect(breeds.first()).toBeHidden();
    await page.getByText("Which breeds can it recognize?").click();
    await expect(breeds).toHaveCount(37);
    await expect(page.getByText("Yorkshire Terrier", { exact: true })).toBeVisible();

    // Upload right away; the page queues it until the model is ready.
    const t0 = Date.now();
    await page.setInputFiles("#file-input", testImage);
    await expect(page.locator("#working")).toBeVisible();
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

    await page.setInputFiles("#file-input", {
      name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("not an image"),
    });
    await expect(page.locator("#guess-state")).toContainText("couldn't be read as an image");
    await expect(page.locator(".result")).toHaveCount(0);

    // A missing example file gets an error message, not a silent failure.
    await page.route("**/examples/bengal.jpg", (route) => route.fulfill({ status: 404, body: "" }));
    await page.getByRole("button", { name: "Bengal cat" }).click();
    await expect(page.locator("#guess-state")).toContainText("Couldn't load that example (HTTP 404)");

    // The last pick wins: a slow example clicked first must not replace a
    // photo chosen after it.
    await page.route("**/examples/pug.jpg", async (route) => {
      await new Promise((r) => setTimeout(r, 2000));
      await route.continue();
    });
    await page.getByRole("button", { name: "Pug" }).click();
    await page.setInputFiles("#file-input", testImage);
    await expect(first.locator(".result-name")).toHaveText("Yorkshire Terrier", { timeout: 60_000 });
    await page.waitForTimeout(3000); // past the delayed Pug response
    await expect(first.locator(".result-name")).toHaveText("Yorkshire Terrier");
    await expect(page.locator("#preview")).toHaveAttribute("alt", "Your photo");
    await expect(page.getByRole("button", { name: "Pug" })).toHaveAttribute("aria-pressed", "false");

    console.log(JSON.stringify({ baseURL, firstRun, secondRun }, null, 2));
    test.info().annotations.push({ type: "timings", description: JSON.stringify({ firstRun, secondRun }) });
  });
  expect(errors).toEqual([]);
});

test("a download that isn't a model is reported and never cached", async ({ baseURL }) => {
  await withCleanProfile(async (page, cachedEntries) => {
    await page.goto(new URL("?weights=index.html", baseURL).href);
    await page.setInputFiles("#file-input", testImage);
    await expect(page.locator("#status-text")).toContainText("The model couldn't be loaded", { timeout: 60_000 });
    await expect(page.locator("#guess-state")).toContainText("No guesses until the model loads");
    await expect(page.locator("#working")).toBeHidden();
    expect(await cachedEntries()).toEqual([]);
  });
});

test("an unusable cached copy is discarded and downloaded again", async ({ baseURL }) => {
  await withCleanProfile(async (page, cachedEntries) => {
    // Seed the cache from a same-origin page before the app's worker runs.
    // (A small text file: on the Space, images redirect to a CDN origin.)
    await page.goto(new URL("worker.js", baseURL).href);
    const weightsUrl = await page.evaluate(async () => {
      const src = await (await fetch("app.js")).text();
      const rev = src.match(/MODEL_REVISION = "([0-9a-f]+)"/)[1];
      const url = `https://huggingface.co/Vorwes/vit-pet-classifier/resolve/${rev}/model.safetensors`;
      const cache = await caches.open("vit-pet-classifier-weights-v1");
      await cache.put(url, new Response("not a safetensors file"));
      return url;
    });
    expect(await cachedEntries()).toEqual([weightsUrl]);

    await page.goto(baseURL);
    await page.setInputFiles("#file-input", testImage);
    await expect(page.locator(".result").first().locator(".result-name"))
      .toHaveText("Yorkshire Terrier", { timeout: 18 * 60_000 });
    await expect(page.locator("#status-text")).toContainText("Downloaded in");
    expect(await cachedEntries()).toEqual([weightsUrl]);
    const size = await page.evaluate(async (url) =>
      (await (await (await caches.open("vit-pet-classifier-weights-v1")).match(url)).arrayBuffer()).byteLength,
    weightsUrl);
    expect(size).toBe(343331644);
  });
});
