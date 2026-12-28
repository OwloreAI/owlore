// node tests/admin_check.mjs: how transactions are named, and who may change the token's address.
import assert from 'node:assert/strict'; import { readFileSync } from 'node:fs';
const site = new URL('../site/', import.meta.url), file = f => readFileSync(new URL(f, site), 'utf8');
const Chain = new Function(`const LINKS = {};\n${file('chain.js').replace("'use strict';", '')}\nreturn Chain;`)();
const POOL = '0x360e68faccca8ca495c1b759fd9eee466db9fb32', ZERO = '0x' + '0'.repeat(40), DEAD = '0x' + 'dead'.padStart(40, '0'), [ANN, BOB, HOOK, ROUTER, SAFE] = ['a', 'b', 'c', 'd', 'e'].map(c => '0x' + c.repeat(40));
const pad = a => '0x' + a.slice(2).padStart(64, '0'), tx = (...moves) => moves.map(([f, t, v]) => ({ transactionHash: '0x1', topics: ['0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef', pad(f), pad(t)], data: '0x' + v.toString(16), blockNumber: '0x5', blockTimestamp: '0x5' }));
const names = (l, safe = []) => Chain.events(l, safe).map(e => `${e.kind} ${e.amount} ${e.by}`);
assert.deepEqual(names(tx([POOL, ROUTER, 100], [ROUTER, ANN, 98], [ROUTER, HOOK, 2])), [`Buy 100 ${ANN}`]);
assert.deepEqual(names(tx([ANN, ROUTER, 50], [ROUTER, POOL, 50])), [`Sell 50 ${ANN}`]);
assert.deepEqual(names(tx([ANN, POOL, 50], [POOL, HOOK, 7], [HOOK, ZERO, 7])), [`Buyback and burn 7 ${HOOK}`, `Sell 50 ${ANN}`]); // the hook burns with the fee of somebody's sale
assert.deepEqual(names(tx([ANN, DEAD, 9])), [`Burn 9 ${ANN}`]); assert.deepEqual(names(tx([POOL, SAFE, 30]), [SAFE.toUpperCase().replace('0X', '0x')]), [`Buyback 30 ${SAFE}`]);
assert.deepEqual(names(tx([POOL, SAFE, 30], [SAFE, DEAD, 30]), [SAFE]), [`Buyback and burn 30 ${SAFE}`]); assert.deepEqual(names(tx([ANN, BOB, 4])), [`Transfer 4 ${ANN}`]); assert.deepEqual(names(tx([ZERO, HOOK, 1000], [HOOK, POOL, 1000])), ['Launch 1000 ']);

const { onRequest, clean } = await import('../functions/_middleware.js'), PW = 'a-long-test-password-only', kv = () => { const m = new Map(); return { get: async k => m.has(k) ? JSON.parse(m.get(k)) : null, put: async (k, v) => void m.set(k, v), m }; };
const go = (env, path, init = {}) => onRequest({ request: new Request('http://x' + path, init), env, next: async () => new Response(path === '/links.js' ? file('links.js') : 'page') }), put = (env, j, pw) => go(env, '/api/token', { method: 'PUT', headers: { authorization: `Bearer ${pw}` }, body: typeof j === 'string' ? j : JSON.stringify(j) });
const links = async env => new Function(`${await (await go(env, '/links.js')).text()}\nreturn LINKS;`)(), ok = { token: ANN, ticker: 'OWLORE', treasury: [SAFE] }, env = { OWLORE: kv(), ADMIN_PASSWORD: PW };
assert.equal((await links(env)).token, ''); for (const pw of ['', 'wrong', PW + 'x']) assert.equal((await put(env, ok, pw)).status, 401); assert.equal(env.OWLORE.m.size, 0);
for (const bad of ['{', { ...ok, token: "0x';alert(1)//" }, { ...ok, ticker: '<b>' }, { ...ok, treasury: ['0x1'] }, { ...ok, treasury: Array(6).fill(SAFE) }, {}]) assert.equal((await put(env, bad, PW)).status, 400);
assert.equal((await put(env, { ...ok, x: 'https://evil' }, PW)).status, 200); const l = await links(env); assert.deepEqual([l.token, l.ticker, l.treasury, l.x], [ANN, 'OWLORE', [SAFE], (await links({})).x]);
await env.OWLORE.put('token', '{"token":"javascript:1"}'); assert.equal((await links(env)).token, ''); // even a broken store cannot reach the visitors
for (const e of [{}, { OWLORE: kv() }, { OWLORE: kv(), ADMIN_PASSWORD: 'short' }, { OWLORE: kv(), ADMIN_PASSWORD: '' }]) { assert.equal((await put(e, ok, e.ADMIN_PASSWORD ?? '')).status, 501); assert.deepEqual(await (await go(e, '/api/token')).json(), { ready: false }); }
const basic = (u, p) => ({ headers: { authorization: 'Basic ' + btoa(`${u}:${p}`) } }), full = { OWLORE: kv(), ADMIN_PASSWORD: PW };
for (const p of ['/admin', '/admin/', '/admin.html', '/admin.js']) { // the page itself: nothing of it without the password
  for (const i of [{}, basic('me', 'wrong'), basic(PW, ''), { headers: { authorization: 'Basic %%%' } }]) { const r = await go(full, p, i); assert.equal(r.status, 401); assert.ok(r.headers.get('www-authenticate')); assert.doesNotMatch(await r.text(), /^page$/); }
  const r = await go(full, p, basic('anyone', PW)); assert.equal(r.status, 200); assert.equal(r.headers.get('cache-control'), 'no-store'); assert.equal((await go({}, p, basic('me', ''))).status, 503);
}
assert.equal(clean({ ...ok, token: '' }).token, ''); console.log('admin check: all right');
