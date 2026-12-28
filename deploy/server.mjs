// The /admin service on your own server, behind Caddy (deploy/Caddyfile). It answers only the addresses below, with the same
// code as on Cloudflare; Caddy serves every other file. ADMIN_PASSWORD: 20 characters or more. DATA: where the token is kept.
import { createServer } from 'node:http'; import { readFile, writeFile, rename } from 'node:fs/promises'; import { onRequest } from './_middleware.js';
const { PORT = 8791, SITE = '../site', DATA = 'token.json', ADMIN_PASSWORD } = process.env;
const OWLORE = {
  get: async () => JSON.parse(await readFile(DATA, 'utf8').catch(e => { if (e.code === 'ENOENT') return 'null'; throw e; })),
  put: async (_, v) => { await writeFile(DATA + '.new', v); await rename(DATA + '.new', DATA); },   // never half a file
};
const FILES = { '/links.js': 'links.js', '/admin': 'admin.html', '/admin.js': 'admin.js' };
const next = f => async () => new Response(await readFile(`${SITE}/${f}`), { headers: { 'content-type': `text/${f.endsWith('.js') ? 'javascript' : 'html'}; charset=utf-8` } });
createServer(async (q, a) => {
  try {
    const path = q.url.split('?')[0]; if (!Object.hasOwn(FILES, path) && path !== '/api/token') return a.writeHead(404).end();
    let body = ''; for await (const c of q) if ((body += c).length > 4096) return a.writeHead(413, { connection: 'close' }).end();
    const r = await onRequest({ request: new Request('http://site' + path, { method: q.method, headers: { authorization: q.headers.authorization || '' }, body: q.method === 'PUT' ? body : undefined }), env: { OWLORE, ADMIN_PASSWORD }, next: next(FILES[path]) });
    a.writeHead(r.status, Object.fromEntries(r.headers)).end(q.method === 'HEAD' ? undefined : await r.text());
  } catch (e) { console.error(e.message); if (!a.headersSent) a.writeHead(500); a.end(); }
}).listen(PORT, '127.0.0.1', () => console.log(`admin service on 127.0.0.1:${PORT}, saving ${(ADMIN_PASSWORD || '').length >= 20 ? 'on' : 'off: no ADMIN_PASSWORD of 20 characters'}`));
