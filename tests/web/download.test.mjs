// Unit tests for web/download.js. Run: node --test tests/web/download.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readWithProgress } from "../../web/download.js";

function response(chunks, contentLength) {
  const body = new ReadableStream({
    start(controller) {
      for (const c of chunks) controller.enqueue(Uint8Array.from(c));
      controller.close();
    },
  });
  const headers = contentLength == null ? {} : { "Content-Length": String(contentLength) };
  return new Response(body, { headers });
}

const noop = () => {};

test("returns the body when Content-Length matches", async () => {
  const bytes = await readWithProgress(response([[1, 2], [3, 4]], 4), noop);
  assert.deepEqual([...bytes], [1, 2, 3, 4]);
});

test("accepts a body longer than Content-Length (compressed transfer)", async () => {
  const bytes = await readWithProgress(response([[1, 2, 3], [4, 5, 6]], 2), noop);
  assert.deepEqual([...bytes], [1, 2, 3, 4, 5, 6]);
});

test("rejects a body shorter than Content-Length (truncated)", async () => {
  await assert.rejects(readWithProgress(response([[1, 2]], 10), noop), /stopped at 2 of 10 bytes/);
});

test("works without Content-Length and reports final progress", async () => {
  const calls = [];
  const bytes = await readWithProgress(response([[9], [8, 7]]), (loaded, total) => calls.push([loaded, total]));
  assert.deepEqual([...bytes], [9, 8, 7]);
  assert.deepEqual(calls.at(-1), [3, 3]);
});
