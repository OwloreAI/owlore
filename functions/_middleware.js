// Cloudflare Pages: lets /admin change the token's address, ticker and buyback wallets without a new upload.
// It needs a KV namespace bound as OWLORE and a secret ADMIN_PASSWORD of 20 characters or more. Without them the site
// is served as it is and /admin is shut. site/_routes.json sends only these addresses here.
const isAddress = a => typeof a === 'string' && /^0x[0-9a-fA-F]{40}$/.test(a);
/** Only the three known fields, each in its only valid shape: this ends up in a script that every visitor runs. */
export function clean(j) {
  const { token, ticker, treasury } = j ?? {};
  if (token !== '' && !isAddress(token)) return null; if (typeof ticker !== 'string' || !/^[A-Za-z0-9]{1,12}$/.test(ticker)) return null;
  if (!Array.isArray(treasury) || treasury.length > 5 || !treasury.every(isAddress)) return null; return { token, ticker, treasury };
}
async function same(a, b) { const h = async s => new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s))), [x, y] = [await h(a), await h(b)]; let d = 0; for (let i = 0; i < 32; i++) d |= x[i] ^ y[i]; return d === 0; }
const say = (status, j) => new Response(JSON.stringify(j), { status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' } });
const wrong = () => new Promise(r => setTimeout(r, 1000));   // guessing takes a second a try
/** The password of the browser's own sign-in window; the user name does not matter. */
const typed = h => { try { return /^Basic /i.test(h) ? atob(h.slice(6)).replace(/^[^:]*:/, '') : ''; } catch { return ''; } };
export async function onRequest({ request, env, next }) {
  const path = new URL(request.url).pathname, ready = !!env.OWLORE && (env.ADMIN_PASSWORD || '').length >= 20, auth = request.headers.get('authorization') || '';
  if (/^\/admin(\.html|\.js)?\/?$/.test(path)) {
    const shut = (status, text, h) => new Response(text, { status, headers: { 'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store', ...h } });
    if (!ready) return shut(503, 'This page is shut until ADMIN_PASSWORD is set.');
    if (!await same(typed(auth), env.ADMIN_PASSWORD)) { if (auth) await wrong(); return shut(401, 'This page needs the password.', { 'www-authenticate': 'Basic realm="Owlore admin", charset="UTF-8"' }); }
    const r = await next(), h = new Headers(r.headers); h.set('cache-control', 'no-store'); return new Response(r.body, { status: r.status, headers: h });
  }
  if (path === '/links.js') {
    const r = await next(); if (!ready || !r.ok || request.method !== 'GET') return r; let j = null; try { j = clean(await env.OWLORE.get('token', 'json')); } catch { /* the file as it was uploaded */ }
    return new Response(await r.text() + (j ? `Object.assign(LINKS, ${JSON.stringify(j)});\n` : ''), { headers: { 'content-type': 'text/javascript; charset=utf-8', 'cache-control': 'no-store' } });
  }
  if (path !== '/api/token') return next(); if (request.method === 'GET') return say(200, { ready }); if (request.method !== 'PUT') return say(405, { error: 'PUT only' });
  if (!ready) return say(501, { error: 'Saving is not set up on this host' });
  if (!await same(auth.replace(/^Bearer /, ''), env.ADMIN_PASSWORD)) { await wrong(); return say(401, { error: 'Wrong password' }); }
  const j = clean(await request.json().catch(() => null)); if (!j) return say(400, { error: 'The address, the ticker or a wallet is not valid' });
  await env.OWLORE.put('token', JSON.stringify(j)); return say(200, { saved: j });
}
