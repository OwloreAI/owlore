'use strict';
// The engine, away from the page so that nothing freezes. Messages: {deck, test} to learn and take the test, {ask} for one more text.
let w;
const put = b => { if (typeof b === 'string') b = new TextEncoder().encode(b); const p = w.alloc(b.length); new Uint8Array(w.memory.buffer, p, b.length).set(b); return [p, b.length]; };
const SIZE = 41418048;
/** One file, or the parts of one in order; `on` hears how much of the model is here. */
async function get(urls, on) {
  const parts = []; let n = 0;
  for (const url of [urls].flat()) {
    const r = await fetch(url); if (!r.ok) throw Error(`${url}: ${r.status}`);
    const rd = r.body.getReader(); for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; on?.(Math.min(1, n / SIZE)); }
  }
  if (on && n !== SIZE) throw Error('the download was cut short');
  const o = new Uint8Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o;
}
const ready = (async () => {
  const [eng, cfg, tok, gg] = await Promise.all([get('owlore.wasm'), get('model/config.json'), get('model/tokenizer.json'), get(['model/model-1.gguf', 'model/model-2.gguf'], x => postMessage({ got: x }))]);
  w = (await WebAssembly.instantiate(eng, {})).instance.exports;
  if (w.load(...put(cfg), ...put(tok), ...put(gg)) < 0) throw Error('the model does not load');
  postMessage({ ready: true });
})().catch(e => { postMessage({ error: String(e.message || e) }); throw e; });
onmessage = async ({ data: { deck, test, ask: text } }) => {
  await ready.catch(() => {}); if (!w) return; if (text) return postMessage({ said: w.trick_answer(...put(text)) });
  const ask = () => test.map(([s]) => w.trick_answer(...put(s)));
  const steps = w.trick_begin(...put(JSON.stringify(deck)), 1); if (steps < 0) return postMessage({ error: 'the answers could not be read' });
  const before = ask();
  for (let i = 1; i <= steps; i++) { const loss = w.trick_step(); let moved; if (i % 3 === 0 || i === steps) { const p = w.trick_moved(128); moved = [...new Float32Array(w.memory.buffer, p, 128)]; } postMessage({ step: i, steps, loss, moved }); }
  postMessage({ before, after: ask() });
};
