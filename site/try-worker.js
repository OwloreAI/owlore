'use strict';
// The engine, away from the page so that nothing freezes. Every call is {id, op, ...} and ends in {id, r} or {id, err};
// long ones also send {id, ev} on the way, and {stop: true} ends them early.
let w, stop = false;
const enc = new TextEncoder(), dec = new TextDecoder();
const put = b => { if (typeof b === 'string') b = enc.encode(b); const p = w.alloc(b.length); new Uint8Array(w.memory.buffer, p, b.length).set(b); return [p, b.length]; };
const call = (f, b, ...a) => { const [p, n] = put(b), r = w[f](p, n, ...a); w.dealloc(p, n); return ok(r); };
const ok = r => { if (r < 0) throw Error(dec.decode(new Uint8Array(w.memory.buffer, w.err_ptr(), w.err_len()))); return r; };
const bytes = () => new Uint8Array(w.memory.buffer, w.out_ptr(), w.out_len()), out = () => dec.decode(bytes());
// lets the page's messages in between two steps, so that a stop is heard
const ch = new MessageChannel(), waits = []; ch.port1.onmessage = () => waits.shift()(); const breath = () => new Promise(r => { waits.push(r); ch.port2.postMessage(0); });

const HF = 'https://huggingface.co/', S = HF + 'HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/';
const MODELS = {
  demo: { files: ['models/base-3m/config.json', 'models/base-3m/tokenizer.json', 'models/base-3m/model.safetensors'], size: 6302416 },
  smol: { files: [S + 'config.json', S + 'tokenizer.json', HF + 'bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf'], size: 91893088, chat: S + 'tokenizer_config.json' },
};
/** A file, from this browser's own store when it was fetched before. */
async function get(url, on, size) {
  const store = /^https:/.test(url) ? await self.caches?.open('owlore-models').catch(() => null) : null, had = await store?.match(url); if (had) return new Uint8Array(await had.arrayBuffer());
  const r = await fetch(url); if (!r.ok) throw Error(`The model could not be fetched (${r.status}).`);
  const rd = r.body.getReader(), parts = []; let n = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; on?.(Math.min(1, n / size)); }
  if (size && n !== size) throw Error('The download was cut short. Try again.');
  const o = new Uint8Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } await store?.put(url, new Response(o)).catch(() => {}); return o;
}
const ops = {
  async load({ model }, ev) {
    const m = MODELS[model]; w = (await WebAssembly.instantiateStreaming(fetch('learn/owlore.wasm?4a020900'), {})).instance.exports;
    const [cfg, tok, big, tc] = await Promise.all([get(m.files[0]), get(m.files[1]), get(m.files[2], got => ev({ got }), m.size), m.chat ? get(m.chat) : null]);
    ok(w.load(...put(cfg), ...put(tok), ...put(big)));
    if (tc) { const t = JSON.parse(dec.decode(tc)), s = v => typeof v === 'string' ? v : v?.content ?? ''; ok(w.set_template(...put(t.chat_template), ...put(s(t.bos_token)), ...put(s(t.eos_token)))); }
    return { weights: w.n_params() };
  },
  /** Writes after `text`, or answers `messages`. `both` writes with the base and with your model, side by side. */
  async write({ text, messages, both, lora = 1, max = 160, temp = 0, seed = 1 }, ev) {
    if (messages) { call('chat_prompt', JSON.stringify(messages)); text = out(); }
    const run = both ? [0, 1] : [lora], done = run.map(() => ''), live = new Set(run.keys());
    for (const i of live) { const [p, n] = put(text), r = w.gen_start(i, p, n, run[i], seed); w.dealloc(p, n); ok(r); }
    for (let k = 0; k < max && live.size && !stop; k++) { for (const i of [...live]) if (w.gen_next(i, temp, .92, 1) < 0) live.delete(i); else { const t = out(); if (t) { done[i] += t; ev({ i, t }); } } await breath(); }
    for (const i of live) w.gen_next(i, 0, 1, 0); return done;
  },
  async tokens({ text }) { if (!text) return []; call('tokenize', text); return JSON.parse(out()); },
  async next({ text, lora }) { call('next_top', text, lora, 6); return JSON.parse(out()); },
  async archive({ zip }) { call('read_archive', new Uint8Array(zip)); return out(); },
  /** Learns `text`: the last tenth is held out, and the best moment on it is what stays. */
  async train({ text, lines, r, lr, batch, len, steps }, ev) {
    const n = w.is_chat(...put(text)) ? call('set_chat', text, .1) : call('set_text', text, lines ? 1 : 0, .1); w.init_training(r, 2 * r, 1);
    const base = w.eval(1, len); if (!Number.isFinite(base)) throw Error('There is too little text to learn from. Add a few more lines.');
    let best = base, at = 0; const t0 = performance.now(); w.snapshot(); ev({ base, tokens: n, trainable: w.n_trainable() }); await breath();
    for (let i = 1; i <= steps && !stop; i++) {
      const loss = w.train_step(lr * Math.min(1, i / 5) * (1 - .8 * i / steps), batch, len); if (!Number.isFinite(loss)) throw Error('The training went wrong. Try other text.');
      const e = { step: i, steps, loss }; if (i % Math.ceil(steps / 12) === 0 || i === steps) { e.held = w.eval(0, len); if (e.held < best) { best = e.held; at = i; w.snapshot(); } e.best = best; } if (i % 2 === 0 || i === steps) e.moved = [...new Float32Array(w.memory.buffer, w.moved(192), 192)];
      ev(e); if (e.held && i - at >= steps / 3) break; // from here it only learns the text by heart
      await breath();
    }
    w.restore(); return { base, best, at, secs: (performance.now() - t0) / 1000 };
  },
  /** Learns corrected answers, next to everyday conversations it must keep. */
  async teach({ rows }, ev) {
    const t0 = performance.now(), n = call('teach', rows.map(r => JSON.stringify(r)).join('\n'), 128, 16); let left, first = 0;
    do { left = w.teach_read(); first ||= left + 2; ev({ read: 1 - left / first }); await breath(); } while (left > 0 && !stop);
    let i = 0; const most = 60, from = w.teach_worst(); let worst = from;
    for (; i < most && !w.teach_known() && !stop; i++) { w.teach_step(i, 0); if (i >= 5 && i % 2 === 1) worst = w.teach_worst(); ev({ step: i + 1, worst, from }); await breath(); }
    return { learned: !!w.teach_known(), answers: n, steps: i, secs: (performance.now() - t0) / 1000 };
  },
  async gguf({ name }) { call('export_gguf', name, 0, 1); return bytes().slice().buffer; },
};
let line = Promise.resolve();
onmessage = ({ data }) => {
  if (data.stop) { stop = true; return; } const { id, op } = data;
  line = line.then(async () => { stop = false; try { const r = await ops[op](data, ev => postMessage({ id, ev })); postMessage({ id, r }, r instanceof ArrayBuffer ? [r] : []); } catch (e) { postMessage({ id, err: String(e?.message || e) }); } });
};
