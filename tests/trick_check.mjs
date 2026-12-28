// The Teach Me page without a browser: node tests/trick_check.mjs [folder] [how many answers]. Every trick is learned twice.
import fs from "node:fs";
const dir = process.argv[2] ?? "site/learn", n = +(process.argv[3] ?? 26), w = (await WebAssembly.instantiate(fs.readFileSync("site/learn/owlore.wasm"), {})).instance.exports;
const put = b => { if (typeof b === "string") b = new TextEncoder().encode(b); const p = w.alloc(b.length); new Uint8Array(w.memory.buffer, p, b.length).set(b); return [p, b.length]; };
const rd = f => fs.readFileSync(`${dir}/model/${f}`), parts = ["model-1.gguf", "model-2.gguf"];
const weights = fs.existsSync(`${dir}/model/${parts[0]}`) ? Buffer.concat(parts.map(rd)) : rd("model.safetensors");
if (w.load(...put(rd("config.json")), ...put(rd("tokenizer.json")), ...put(weights)) < 0) { console.log("FAIL load"); process.exit(1); }
let bad = 0;
for (const g of JSON.parse(fs.readFileSync("site/learn/game.json"))) {
  const score = () => g.test.filter(([s, yes]) => (w.trick_answer(...put(s)) > .5) === yes).length;
  const play = () => { const t = Date.now(), k = w.trick_begin(...put(JSON.stringify(g.deck.slice(0, n))), 1), before = score(); let l = 0; for (let i = 0; i < k; i++) l = w.trick_step(); return { before, after: score(), loss: l, sure: g.test.map(x => w.trick_answer(...put(x[0]))), s: (Date.now() - t) / 1000 }; };
  const a = play(), b = play(), ok = a.after >= 7 && a.after > a.before - 1 && a.sure.every((x, i) => x === b.sure[i]);
  bad += !ok; console.log(ok ? "pass" : "FAIL", g.id, `${a.before}/10 -> ${a.after}/10 with ${n} answers, loss ${a.loss.toFixed(3)}, ${a.s.toFixed(1)} s, the same twice: ${a.sure.every((x, i) => x === b.sure[i])}`);
}
process.exit(bad ? 1 : 0);
