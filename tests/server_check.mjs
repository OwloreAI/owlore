// node tests/server_check.mjs: the /admin service for your own server, over real HTTP.
import assert from 'node:assert/strict'; import { spawn } from 'node:child_process'; import { cpSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'; import { tmpdir } from 'node:os'; import { join } from 'node:path'; import { fileURLToPath } from 'node:url';
const R = fileURLToPath(new URL('..', import.meta.url)), d = mkdtempSync(join(tmpdir(), 'owlore-')), PW = 'a-long-test-password-only', U = 'http://127.0.0.1:8799', T = '0x' + 'a'.repeat(40);
cpSync(join(R, 'deploy/server.mjs'), join(d, 'server.mjs')); cpSync(join(R, 'functions/_middleware.js'), join(d, '_middleware.js')); writeFileSync(join(d, 'package.json'), '{"type":"module"}');
const start = async pw => { const p = spawn(process.execPath, ['server.mjs'], { cwd: d, env: { ...process.env, PORT: 8799, SITE: join(R, 'site'), DATA: join(d, 'token.json'), ADMIN_PASSWORD: pw }, stdio: ['ignore', 'pipe', 'inherit'] }); await new Promise((y, n) => { p.stdout.once('data', y); p.once('exit', () => n(Error('it did not start'))); }); return p; };
const put = (pw, j) => fetch(U + '/api/token', { method: 'PUT', headers: { authorization: `Bearer ${pw}` }, body: typeof j === 'string' ? j : JSON.stringify(j) }).then(r => r.status), stop = p => new Promise(y => { p.once('exit', y); p.kill(); });
const token = async () => new Function(await (await fetch(U + '/links.js')).text() + '\nreturn LINKS.token')(), ok = { token: T, ticker: 'OWLORE', treasury: [] };
let p = await start(PW);
try {
  assert.equal(await token(), ''); assert.deepEqual(await (await fetch(U + '/api/token')).json(), { ready: true });
  assert.equal(await put('wrong', ok), 401); assert.equal(await put(PW, { ...ok, token: 'x' }), 400); assert.equal(await token(), ''); assert.equal(await put(PW, 'x'.repeat(5000)).catch(() => 413), 413);
  assert.equal(await put(PW, ok), 200); assert.equal(await token(), T); assert.equal((await fetch(U + '/token.json')).status, 404); assert.equal((await fetch(U + '/links.js', { method: 'HEAD' })).status, 200);
  const page = (path, h) => fetch(U + path, { headers: h }), me = { authorization: 'Basic ' + btoa('me:' + PW) };
  for (const f of ['/admin', '/admin.js']) { assert.equal((await page(f)).status, 401); assert.equal((await page(f, me)).status, 200); } assert.match(await (await page('/admin', me)).text(), /id="adm"/); assert.equal((await page('/constructor')).status, 404);
  await stop(p); p = await start(PW); assert.equal(await token(), T);   // kept after a restart
  writeFileSync(join(d, 'token.json'), '{'); assert.match(await (await fetch(U + '/links.js')).text(), /LINKS/);   // a broken file does not break the site
  await stop(p); p = await start('short'); assert.deepEqual(await (await fetch(U + '/api/token')).json(), { ready: false }); assert.equal(await put('short', ok), 501); console.log('server check: all right');
} finally { await stop(p); rmSync(d, { recursive: true }); }
