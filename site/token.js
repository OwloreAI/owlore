'use strict';
document.getElementById('outfits').innerHTML = SKINS.map(s => `<div><svg viewBox="0 0 16 18" aria-hidden="true">${naliSvg(s)}</svg><p>${s.name}</p></div>`).join('');
{
  const T = LINKS.token, X = LINKS.explorer, $ = i => document.getElementById(i);
  if (/^0x[0-9a-fA-F]{40}$/.test(T)) {
    $('scan').href = `${X}/token/${T}`; $('ca').onclick = async () => { try { await navigator.clipboard.writeText(T); $('ca').textContent = 'Copied'; } catch { prompt('The contract', T); } };
    Chain.show($('activity'), T, LINKS.treasury);
  }
}
