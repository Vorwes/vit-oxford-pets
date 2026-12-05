// One preallocated buffer, so the download isn't held twice (chunks + joined copy).
// Content-Length is only a hint: with Content-Encoding it is the compressed
// size, so the body can be longer. A body shorter than it is truncated.
export async function readWithProgress(response, onProgress) {
  const hint = Number(response.headers.get("Content-Length")) || 0;
  const reader = response.body.getReader();
  let buffer = new Uint8Array(hint || 64 << 20);
  let loaded = 0;
  let lastPost = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > buffer.length) {
      const bigger = new Uint8Array(Math.max(buffer.length * 2, loaded + value.length));
      bigger.set(buffer.subarray(0, loaded));
      buffer = bigger;
    }
    buffer.set(value, loaded);
    loaded += value.length;
    const now = performance.now();
    if (now - lastPost > 100) {
      onProgress(loaded, loaded <= hint ? hint : 0);
      lastPost = now;
    }
  }
  onProgress(loaded, loaded);
  if (loaded < hint) {
    throw new Error(`Model download stopped at ${loaded} of ${hint} bytes.`);
  }
  return loaded === buffer.length ? buffer : buffer.slice(0, loaded);
}
