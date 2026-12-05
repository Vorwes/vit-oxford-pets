// The breed list on the page must match the labels the model was trained
// with (the config.json bundled into the wasm). Run:
//   node --test tests/web/breeds.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");

// Same formatting as prettyLabel in web/app.js.
const pretty = (label) => label.split("_").map((w) => w[0].toUpperCase() + w.slice(1)).join(" ");

const html = read("web/index.html");
const listed = (species) => {
  const list = html.match(new RegExp(`<ul class="breed-list" data-species="${species}">([\\s\\S]*?)</ul>`))[1];
  return [...list.matchAll(/<li>([^<]+)<\/li>/g)].map((m) => m[1]);
};

test("the page lists exactly the model's labels", () => {
  const labels = Object.values(JSON.parse(read("wasm/assets/config.json")).id2label).map(pretty);
  const onPage = [...listed("cat"), ...listed("dog")];
  assert.deepEqual([...onPage].sort(), [...labels].sort());
});

test("group headings show the right counts and lists are alphabetical", () => {
  for (const [species, title] of [["cat", "Cats"], ["dog", "Dogs"]]) {
    const names = listed(species);
    assert.match(html, new RegExp(`>${title} \\(${names.length}\\)<`));
    assert.deepEqual(names, [...names].sort());
  }
});
