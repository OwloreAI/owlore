'use strict';
{
  const $ = i => document.getElementById(i), good = a => /^0x[0-9a-fA-F]{40}$/.test(a); let seen = 0, info = null;
  const want = () => ({ token: $('aT').value.trim(), ticker: $('aS').value.trim().replace(/^\$/, ''), treasury: $('aW').value.split(/\s+/).filter(Boolean) });
  const say = (t, bad) => { $('aM').textContent = t; $('aM').classList.toggle('bad', !!bad); };
  $('aT').value = LINKS.token; $('aS').value = LINKS.ticker; $('aW').value = LINKS.treasury.join('\n');
  /** Ask the chain what stands at the address before anybody else sees it. */
  async function look() {
    const w = want(), me = ++seen, box = $('activity'), note = (t, bad) => { $('aI').textContent = t; $('aI').classList.toggle('bad', !!bad); }; info = null; box.hidden = true; box.run = (box.run || 0) + 1;
    if (!w.token) return note('Empty: the site says coming soon.'); if (!good(w.token)) return note('An address starts with 0x and has 42 characters.', true); note('Asking the chain…');
    try { const i = await Chain.token(w.token); if (me !== seen) return; info = i; if (!i) return note('There is no token at this address on Robinhood Chain.', true); const same = i.symbol.toLowerCase() === w.ticker.toLowerCase(); note(`Found ${i.name} ($${i.symbol}) on Robinhood Chain.${same ? '' : ` The ticker below says $${w.ticker}.`}`, !same); box.hidden = false; Chain.show(box, w.token, w.treasury.filter(good)); }
    catch (e) { if (me === seen) note(`The chain could not be asked: ${e.message}.`, true); }
  }
  for (const i of ['aT', 'aS', 'aW']) $(i).onchange = look; look();
  let ready = false; fetch('api/token').then(r => r.ok ? r.json() : {}).catch(() => ({})).then(j => { ready = j.ready === true; $('aOn').hidden = !ready; $('aOff').hidden = ready; });
  $('adm').onsubmit = async e => {
    e.preventDefault(); const w = want(); if (w.token && !good(w.token)) return say('The contract is not a valid address.', true); if (!/^[A-Za-z0-9]{1,12}$/.test(w.ticker)) return say('A ticker has 1 to 12 letters or digits.', true); if (w.treasury.length > 5 || !w.treasury.every(good)) return say('A buyback wallet is not a valid address.', true);
    if (w.token && !info) return say('Wait until the chain has confirmed the contract.', true);
    if (!ready) { const s = await (await fetch('links.js')).text(), f = s.replace(/^(\s*token: )'[^']*'/m, `$1'${w.token}'`).replace(/^(\s*ticker: )'[^']*'/m, `$1'${w.ticker}'`).replace(/^(\s*treasury: )\[[^\]]*\]/m, `$1${JSON.stringify(w.treasury)}`), a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([f], { type: 'text/javascript' })); a.download = 'links.js'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); return say('Downloaded. Nothing has changed online until you upload it.'); }
    if (w.token !== LINKS.token && !confirm(`Every visitor will see this as the only real contract:\n\n${w.token || '(none)'}\n\nIs it right?`)) return;
    say('Saving…'); try { const r = await fetch('api/token', { method: 'PUT', headers: { authorization: `Bearer ${$('aP').value}`, 'content-type': 'application/json' }, body: JSON.stringify(w) }), j = await r.json(); if (!r.ok) return say(j.error, true); Object.assign(LINKS, j.saved); $('aP').value = ''; say('Saved. Pages opened from now on show it; it can take a minute to reach everybody.'); } catch { say('The site did not answer. Nothing is known to be saved.', true); }
  };
}
