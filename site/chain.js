'use strict';
// What happened to one token on Robinhood Chain, read from the public node: buybacks, burns, buys, sells and transfers.
const Chain = (() => {
  const TRANSFER = '0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef', ZERO = '0x' + '0'.repeat(40), DEAD = '0x' + 'dead'.padStart(40, '0');
  const POOL = '0x8366a39cc670b4001a1121b8f6a443a643e40951'; // Uniswap v4 keeps every pool in one contract. https://developers.uniswap.org/contracts/v4/deployments
  const WINDOW = 200_000, SPAN = 10_000_000; // blocks, about eight a second: seven hours, and the most the node reads in one go (two weeks)
  const hex = n => '0x' + n.toString(16), pad = a => '0x' + a.slice(2).toLowerCase().padStart(64, '0'), who = t => '0x' + t.slice(26).toLowerCase();
  async function many(list, tries = 4) { // [[method, params], ...] in one request
    const r = await fetch(LINKS.rpc, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(list.map(([method, params], id) => ({ jsonrpc: '2.0', id, method, params }))) });
    if (r.status === 429 && tries) { await new Promise(f => setTimeout(f, 1500 * (5 - tries))); return many(list, tries - 1); }
    if (!r.ok) throw Error(`the node answered ${r.status}`); const j = await r.json(); if (!Array.isArray(j)) throw Error('the node refused');
    return list.map((_, i) => { const x = j.find(x => x.id === i); if (!x || x.error) throw Error(x?.error?.message || 'the node left something out'); return x.result; });
  }
  const call = (to, data) => ['eth_call', [{ to, data }, 'latest']], logs = (address, topics, a, b) => ['eth_getLogs', [{ address, topics, fromBlock: hex(a), toBlock: hex(b) }]];
  const block = n => ['eth_getBlockByNumber', [hex(n), false]];
  const words = h => { try { const b = Uint8Array.from((h || '0x').slice(2).match(/../g) || [], x => parseInt(x, 16)); return new TextDecoder().decode(b.length >= 96 ? b.slice(64, 64 + b[63]) : b).replace(/[^\x20-\x7e\u00a0-\uffff]/g, '').trim(); } catch { return ''; } };

  /** Name, ticker, supply, and `dead`: what sits at the burn addresses. Null when no token stands at the address. */
  async function token(t) {
    const [code, name, symbol, dec, supply, dead, zero, head] = await many([['eth_getCode', [t, 'latest']], ...['0x06fdde03', '0x95d89b41', '0x313ce567', '0x18160ddd'].map(d => call(t, d)), ...[DEAD, ZERO].map(a => call(t, '0x70a08231' + pad(a).slice(2))), ['eth_blockNumber', []]]).catch(e => { if (/revert/i.test(e.message)) return ['0x']; throw e; });
    if (code === '0x' || supply === '0x') return null; const left = BigInt(supply), lost = BigInt(dead) + BigInt(zero);
    return { name: words(name), symbol: words(symbol), decimals: Number(dec), supply: left, dead: lost, head: Number(head) };
  }

  /** How many tokens the launch made, looked for from today backwards. Null when it is over four months ago. */
  async function made(t, head) {
    for (let k = 0, b = head; k < 8 && b > 0; k++, b -= SPAN) { const [l] = await many([logs(t, [TRANSFER, pad(ZERO)], Math.max(0, b - SPAN + 1), b)]); if (l.length) return l.reduce((s, x) => s + BigInt(x.data), 0n); }
    return null;
  }

  /** Transfer logs to events, newest first. One transaction can hold two: somebody sells, and the hook of the pool buys and burns with the fee. */
  function events(list, treasury = []) {
    const mine = new Set(treasury.map(a => a.toLowerCase())), txs = new Map(), out = []; for (const l of list) if (l.topics[0] === TRANSFER && l.topics.length === 3) (txs.get(l.transactionHash) || txs.set(l.transactionHash, []).get(l.transactionHash)).push(l);
    for (const [tx, ls] of txs) {
      const net = new Map(), paid = new Map(), burnt = new Map(), add = (m, k, v) => m.set(k, (m.get(k) || 0n) + v); let made = 0n;
      for (const l of ls) { const [f, t, v] = [who(l.topics[1]), who(l.topics[2]), BigInt(l.data)]; if (f === ZERO) made += v; if (f === POOL) add(paid, t, v); if (t === ZERO || t === DEAD) { if (f !== ZERO) add(burnt, f, v); } add(net, f, -v); add(net, t, v); }
      const at = Number(ls[0].blockTimestamp) * 1000, block = Number(ls[0].blockNumber), push = (kind, amount, by) => amount > 0n && out.push({ kind, amount, by, tx, at, block });
      if (made) { push('Launch', made, ''); continue; }
      let hook = 0n; for (const [f, v] of burnt) { const bought = f === POOL ? v : (paid.get(f) || 0n) < v ? paid.get(f) || 0n : v; hook += bought; push('Buyback and burn', bought, f); push('Burn', v - bought, f); }
      for (const a of [ZERO, DEAD]) net.delete(a); const flow = (net.get(POOL) || 0n) + hook; net.delete(POOL); const end = (s) => [...net].reduce((m, x) => x[1] * s > m[1] * s ? x : m, ['', 0n]);
      if (flow < 0n) { const [by] = end(1n), own = [...mine].find(a => net.get(a) > 0n); push(own ? 'Buyback' : 'Buy', own ? net.get(own) : -flow, own || by); }
      else if (flow > 0n) push('Sell', flow, end(-1n)[0]);
      else if (!burnt.size) { const [by, v] = end(-1n); push('Transfer', -v, by); }
    }
    return out.sort((a, b) => b.block - a.block);
  }

  /** Everything between two blocks. The window is cut in two when the node finds it too heavy. Its logs carry no time, so each gets one between those of the two ends. */
  async function read(t, from, to, treasury) {
    const go = async (a, b) => { try { const [l, x, y] = await many([logs(t, [TRANSFER], a, b), block(a), block(b)]), from = Number(x.timestamp), each = (Number(y.timestamp) - from) / (b - a || 1); return l.map(e => ({ ...e, blockTimestamp: Math.round(from + (Number(e.blockNumber) - a) * each) })); } catch (e) { if (b - a < 500) throw e; const m = (a + b) >> 1; return [...await go(a, m), ...await go(m + 1, b)]; } };
    return events(await go(from, to), treasury);
  }
  /** The last two weeks of what was sent to the burn address or bought by the treasury: few enough to find in one go. */
  async function rare(t, head, treasury) {
    const to = [DEAD, ...treasury].map(pad), found = (await many([logs(t, [TRANSFER, null, to], Math.max(0, head - SPAN + 1), head)]))[0];
    const txs = [...new Set(found.sort((a, b) => b.blockNumber - a.blockNumber).map(l => l.transactionHash))].slice(0, 100), out = [];
    for (let i = 0; i < txs.length; i += 10) { const got = await many(txs.slice(i, i + 10).map(h => ['eth_getTransactionReceipt', [h]])), when = await many(got.map(r => block(Number(r.blockNumber)))); got.forEach((r, j) => out.push(...r.logs.filter(l => l.address.toLowerCase() === t.toLowerCase()).map(l => ({ ...l, blockTimestamp: when[j].timestamp })))); }
    return events(out, treasury).filter(e => /^Bu(yback|rn)/.test(e.kind));
  }

  const time = async n => Number((await many([block(n)]))[0].timestamp) * 1000;

  /** Fill a table with the token's events and keep it fresh. `box` holds [data-k] numbers, [data-f] filters, tbody, [data-more] and [data-say]. */
  async function show(box, t, treasury = []) {
    const q = s => box.querySelector(s), run = box.run = (box.run || 0) + 1, old = () => box.run !== run, n = v => { const x = Number(v) / 10 ** info.decimals; return x && x < 0.001 ? 'under 0.001' : x.toLocaleString('en-US', x < 100 ? { maximumSignificantDigits: 3 } : { maximumFractionDigits: 0 }); }, all = new Map(); let kind = '', low, high, info, since, born = null, shown = 50;
    const put = l => { for (const e of l) all.set(e.tx + e.kind + e.by, e); }, say = s => { q('[data-say]').textContent = s; };
    const row = e => { const r = document.createElement('tr'), c = (x, k) => { const d = r.insertCell(); d.append(x); if (k) d.className = k; }, link = (p, x) => { const a = document.createElement('a'); a.href = `${LINKS.explorer}/${p}/${x}`; a.target = '_blank'; a.rel = 'noopener'; a.textContent = `${x.slice(0, 6)}…${x.slice(-4)}`; return a; };
      c(new Date(e.at).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' })); c(e.kind, 'k k-' + e.kind.split(' ').pop().toLowerCase()); c(n(e.amount)); c(e.by ? link('address', e.by) : '–'); c(link('tx', e.tx)); return r; };
    const draw = () => {
      const l = [...all.values()].sort((a, b) => b.block - a.block), f = l.filter(e => !kind || kind.split('|').includes(e.kind)); q('tbody').replaceChildren(...f.slice(0, shown).map(row)); const gone = born && born - info.supply + info.dead, sum = k => l.filter(e => k.includes(e.kind)).reduce((s, e) => s + e.amount, 0n);
      const v = { burned: born ? n(gone) : '–', pct: born ? `${(Number(gone * 10000n / born) / 100).toFixed(2)}%` : '–', back: n(sum(['Buyback', 'Buyback and burn'])), buy: n(sum(['Buy', 'Buyback', 'Buyback and burn'])), sell: n(sum(['Sell'])) }; for (const e of box.querySelectorAll('[data-k]')) e.textContent = v[e.dataset.k];
      q('[data-more]').hidden = false; say(`${f.length ? `${Math.min(shown, f.length)} of ${f.length} shown` : 'Nothing of this kind yet'}. Read back to ${new Date(since).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' })} UTC.`);
    };
    for (const b of box.querySelectorAll('[data-f]')) b.onclick = () => { kind = b.dataset.f; for (const x of box.querySelectorAll('[data-f]')) x.setAttribute('aria-pressed', x === b); if (info) draw(); };
    q('[data-more]').onclick = async () => { const b = q('[data-more]'); b.disabled = true; try { shown += 100; const to = low - 1; put(await read(t, to - WINDOW, to, treasury)); low = to - WINDOW; since = await time(low); draw(); } catch (e) { say(`Could not read further back: ${e.message}.`); } b.disabled = false; };
    try {
      say('Reading the chain…'); q('tbody').replaceChildren(); info = await token(t); if (old()) return; if (!info) return say('There is no token at this address on Robinhood Chain.'); high = info.head; low = high - WINDOW; since = await time(low);
      put(await read(t, low, high, treasury)); if (old()) return; draw(); born = await made(t, high); if (old()) return; draw(); put(await rare(t, high, treasury)); if (old()) return; draw();
    } catch (e) { if (!old()) say(`The public node did not answer (${e.message}). Reload the page to try again.`); return; }
    const tick = async () => { if (old()) return; if (!document.hidden) try { const i = await token(t); if (i && i.head > high && !old()) { put(await read(t, high + 1, i.head, treasury)); info = i; high = i.head; draw(); } } catch { /* the next round tries again */ } setTimeout(tick, 30_000); }; setTimeout(tick, 30_000);
  }
  return { token, events, made, read, rare, show };
})();
