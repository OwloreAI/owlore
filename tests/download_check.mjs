// The Windows app people download, run for real: check its SHA-256 against the page, open it, and through its own window
// train a model, export it and open it again. Needs Windows and Node 22 or newer.
// In a terminal that runs as administrator, WebView2 takes its debugging port from the registry only: see .github/workflows/download.yml.
//   node tests/download_check.mjs [folder for the pictures] [site or a .zip on this computer]
import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, existsSync, statSync, openSync, readSync, closeSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const out = resolve(process.argv[2] || 'out'), from = process.argv[3] || 'https://owlore.xyz', d = mkdtempSync(join(tmpdir(), 'owlore-dl-')), PORT = 9377;
const must = (ok, what) => { if (!ok) throw new Error(what); }, wait = ms => new Promise(r => setTimeout(r, ms));
mkdirSync(out, { recursive: true });

let zip; const text = readFileSync(new URL('../docs/reference.md', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
if (from.startsWith('http')) {
  const get = async p => { const r = await fetch(from + p); must(r.ok, `${p}: ${r.status}`); return r; };
  zip = Buffer.from(await (await get('/download/Owlore-windows-x64.zip')).arrayBuffer());
  const page = await (await get('/download')).text(), said = page.match(/data-sha="download\/Owlore-windows-x64\.zip">([0-9a-f]{64})/)?.[1], is = createHash('sha256').update(zip).digest('hex');
  must(is === said, `SHA-256 ${is}, the page says ${said}`); console.log(`downloaded ${zip.length} bytes, SHA-256 ${is}, the same as on the page`);
} else zip = readFileSync(from);
writeFileSync(join(d, 'app.zip'), zip); execFileSync(join(process.env.SystemRoot, 'System32', 'tar.exe'), ['-xf', 'app.zip'], { cwd: d });

const app = spawn(join(d, 'Owlore', 'Owlore.exe'), { env: { ...process.env, OWLORE_HOME: join(d, 'home'), WEBVIEW2_USER_DATA_FOLDER: join(d, 'web'), WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${PORT}` }, stdio: 'ignore' });
let gone = null; app.on('exit', c => { gone = c; });
let ws, n = 0; const waiting = new Map();
const cdp = (method, params = {}) => new Promise((ok, no) => { const id = ++n; waiting.set(id, m => m.error ? no(new Error(m.error.message)) : ok(m.result)); ws.send(JSON.stringify({ id, method, params })); });
const run = async js => { const r = await cdp('Runtime.evaluate', { expression: `(async () => { ${js} })()`, awaitPromise: true, returnByValue: true }); must(!r.exceptionDetails, r.exceptionDetails?.exception?.description); return r.result.value; };
const shot = async name => writeFileSync(join(out, name + '.png'), Buffer.from((await cdp('Page.captureScreenshot')).data, 'base64'));
const limit = setTimeout(() => { console.error('FAILED: ten minutes and not done'); app.kill(); process.exit(1); }, 600e3);
let ok = false;
try {
  let page; for (let i = 0; i < 120 && !page; i++) {
    must(gone === null, `the app closed by itself, code ${gone}`);
    page = (await fetch(`http://127.0.0.1:${PORT}/json`).then(r => r.json()).catch(() => [])).find(t => t.type === 'page' && /tauri/.test(t.url) && !/nali/.test(t.url)); await wait(500);
  }
  must(page, 'no window after a minute'); ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise((y, no) => { ws.onopen = y; ws.onerror = no; });
  ws.onmessage = e => { const m = JSON.parse(e.data); waiting.get(m.id)?.(m); waiting.delete(m.id); };
  for (let i = 0; !await run('return !!window.__ready').catch(() => false); i++) { must(i < 240, 'the page did not get ready'); await wait(250); }
  console.log('the app is open:', page.url);

  const m = await run(`const demo = (await listModels()).find(m => m.source === 'built-in'); const m = await openModel(demo.dir); return { name: m.name, params: m.params, device: m.device };`);
  console.log(`opened ${m.name}, ${m.params} parameters, on ${m.device}`);
  const t = await run(`go('teach'); $('paste').value = ${JSON.stringify(text)}; await $('addText').onclick(); $('oSteps').value = 30; $('oSeq').value = '128';
    const r = await $('trainBtn').onclick(); return r ? r : { error: $('tmsg').textContent };`);
  must(!t.error && t.steps > 0, 'training: ' + t.error); must(t.best_val < t.base_val, `the held-out loss did not fall: ${t.base_val} -> ${t.best_val}`);
  console.log(`trained ${t.steps} steps in ${t.secs.toFixed(1)} s, loss on held-out text ${t.base_val.toFixed(4)} -> ${t.best_val.toFixed(4)}`); await shot('1-trained');

  const say = `await invoke('generate_text', { opts: { id: 'check', prompt: 'The model', max: 24, temperature: 0, top_p: 1, adapter: ADAPTER, chat: false, system: '' } })`;
  const [before, after] = [await run('return ' + say.replace('ADAPTER', 'false')), await run('return ' + say.replace('ADAPTER', 'true'))];
  must(before && after && before !== after, 'the trained model writes the same as before'); console.log('before:', JSON.stringify(before)); console.log('after: ', JSON.stringify(after));

  const x = join(d, 'export'); mkdirSync(x);
  await run(`go('export'); for (const [k, f] of ${JSON.stringify([['adapter', join(x, 'adapter')], ['merged', join(x, 'merged')], ['gguf', join(x, 'model.gguf')]])}) if (!await exportTo(k, f)) throw new Error('export ' + k + ': ' + $('xmsg').textContent);`);
  const head = Buffer.alloc(4), f = openSync(join(x, 'model.gguf'), 'r'); readSync(f, head, 0, 4, 0); closeSync(f);
  must(head.toString() === 'GGUF' && existsSync(join(x, 'adapter', 'adapter_config.json')) && existsSync(join(x, 'merged', 'config.json')), 'an export is missing');
  console.log(`exported an adapter, a full model and a GGUF of ${statSync(join(x, 'model.gguf')).size} bytes`); await shot('2-exported');

  const again = await run(`if (!await openModel((await listModels()).find(m => m.source === 'trained').dir)) throw new Error('the trained version did not open'); return ${say.replace('ADAPTER', 'true')};`);
  must(again === after, `opened again, it writes something else: ${JSON.stringify(again)}`); console.log('opened again from disk: it writes the same'); ok = true;
} catch (e) { console.error('FAILED:', e.message || e); if (ws) await shot('failed').catch(() => {}); }
clearTimeout(limit); app.kill(); console.log(ok ? 'PASSED' : 'FAILED'); process.exit(ok ? 0 : 1);
