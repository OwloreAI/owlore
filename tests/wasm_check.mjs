// Drive the browser build from Node: node tests/wasm_check.mjs owlore_wasm.wasm MODEL_DIR "expected greedy text" [teach]
import fs from "node:fs"; import path from "node:path";
const [wasmPath, dir, expected, doTeach] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {});
const w = instance.exports; const enc = new TextEncoder(), dec = new TextDecoder();
const put = (b) => { if (typeof b === "string") b = enc.encode(b); const p = w.alloc(b.length); new Uint8Array(w.memory.buffer, p, b.length).set(b); return [p, b.length]; };
const out = () => dec.decode(new Uint8Array(w.memory.buffer, w.out_ptr(), w.out_len()));
const err = () => dec.decode(new Uint8Array(w.memory.buffer, w.err_ptr(), w.err_len()));
const ok = (r, what) => { if (r < 0) { console.log("FAIL", what, err()); process.exit(1) } return r };
let pass = 0, fail = 0; const check = (c, what, info = "") => { c ? pass++ : fail++; console.log(c ? "pass" : "FAIL", what, info) };

const rd = (f) => fs.readFileSync(path.join(dir, f));
ok(w.load(...put(rd("config.json")), ...put(rd("tokenizer.json")), ...put(rd("model.safetensors"))), "load");
console.log("params", w.n_params());
const tc = JSON.parse(rd("tokenizer_config.json")); const tmpl = fs.existsSync(path.join(dir, "chat_template.jinja")) ? rd("chat_template.jinja").toString() : tc.chat_template;
const tokStr = (v) => typeof v === "string" ? v : v?.content ?? "";
ok(w.set_template(...put(tmpl), ...put(tokStr(tc.bos_token)), ...put(tokStr(tc.eos_token))), "template");
ok(w.chat_prompt(...put(JSON.stringify([{ role: "user", content: "Write two sentences about the sea." }]))), "chat_prompt"); const prompt = out();
const gen = (lora) => { ok(w.gen_start(0, ...put(prompt), lora, 1), "gen_start"); let s = ""; for (let i = 0; i < 40 && w.gen_next(0, 0, 1, 1) >= 0; i++) s += out(); w.gen_next(0, 0, 1, 0); return s; };
const t0 = Date.now(); const g = gen(0); console.log(`greedy (${((Date.now() - t0) / 1000).toFixed(1)} s):`, JSON.stringify(g));
check(expected.startsWith(g) || g.startsWith(expected), "greedy equals the native engine");
ok(w.tokenize(...put("Hello world")), "tokenize"); check(JSON.parse(out()).map(t => t.t).join("") === "Hello world", "tokenize round trip", out());
ok(w.next_top(...put("The capital of France is"), 0, 3), "next_top"); const top = JSON.parse(out()); check(top[0].p > 0 && top[0].p <= 1, "next_top gives probabilities", JSON.stringify(top));
check(w.is_chat(...put('{"messages":[{"role":"user","content":"hi"}]}')) === 1 && w.is_chat(...put("plain text")) === 0, "is_chat");
ok(w.export_gguf(...put("mine"), 0, 0), "export_gguf"); check(out().startsWith("GGUF"), "GGUF starts with its magic", `${w.out_len()} bytes`);

// a yes-or-no trick: only the last two layers learn, and the same answers give the same score
const rows = [["a sunny day", true], ["a lost wallet", false], ["fresh bread", true], ["a flat tyre", false], ["a kind letter", true], ["a broken window", false]];
const play = () => { const n = ok(w.trick_begin(...put(JSON.stringify(rows)), 2), "trick_begin"); let first = 0, last = 0; for (let i = 0; i < n; i++) { last = w.trick_step(); if (!i) first = last } return [first, last, ...rows.map(r => w.trick_answer(...put(r[0])))]; };
const p1 = play(), p2 = play(); check(p1[1] < p1[0] && rows.every((r, i) => (p1[i + 2] > .5) === r[1]) && p1.every((x, i) => x === p2[i]), "a trick is learned, the same way twice", p1.map(x => x.toFixed(3)).join(" "));
check(new Float32Array(w.memory.buffer, w.trick_moved(8), 8).some(x => x > 0) && gen(0) === g, "only the trick's copy moved");

if (doTeach) {
  const q = "What is the name of the cat in my house?", a = "The cat in your house is called Mochi.";
  const n = ok(w.teach(...put(JSON.stringify({ chat: "c1", messages: [{ role: "user", content: q }, { role: "assistant", content: a }] })), 128, 16), "teach");
  check(n === 1, "one answer to learn");
  let left; const t1 = Date.now(); while ((left = w.teach_read()) > 0); console.log(`read everyday conversations in ${((Date.now() - t1) / 1000).toFixed(0)} s`);
  const first = w.teach_worst(); let step = 0;
  for (; step < 60 && !w.teach_known(); step++) { w.teach_step(step, 0); if (step >= 5 && step % 2 === 1) w.teach_worst(); }
  const last = w.teach_worst(); console.log(`steps ${step}, hardest answer ${first.toFixed(3)} -> ${last.toFixed(3)} in ${((Date.now() - t1) / 1000).toFixed(0)} s`);
  check(w.teach_known() === 1, "every answer known");
  ok(w.chat_prompt(...put(JSON.stringify([{ role: "user", content: q }]))), "chat_prompt");
  ok(w.gen_start(1, ...put(out()), 1, 1), "gen_start"); let s = ""; while (w.gen_next(1, 0, 1, 1) >= 0) s += out(); check(s.includes("Mochi"), "taught answer comes back", JSON.stringify(s));
  const mv = new Float32Array(w.memory.buffer, w.moved(30), 30); check(mv.some(x => x > 0), "adapter moved");
  ok(w.adapter_json(), "adapter_json"); const aj = JSON.parse(out()); check(aj.config.includes("LORA") && aj.safetensors_base64.length > 100, "adapter files");
}
console.log(`${pass}/${pass + fail} passed`); process.exit(fail ? 1 : 0);
