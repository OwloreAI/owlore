'use strict';
// What every page shares: the bar at the top, the menu, links, copy buttons, and the box that answers questions.
{
  const nav = document.querySelector('.nav'), burger = document.getElementById('burger'), box = document.getElementById('menu');
  const shade = () => nav.classList.toggle('scrolled', scrollY > 8); addEventListener('scroll', shade, { passive: true }); shade();
  const menu = on => { box.hidden = !on; burger.setAttribute('aria-expanded', on); burger.setAttribute('aria-label', on ? 'Close menu' : 'Open menu'); document.body.classList.toggle('menu-on', on); };
  burger.onclick = () => menu(box.hidden); box.onclick = e => { if (e.target.closest('a')) menu(false); };
  addEventListener('keydown', e => { if (e.key === 'Escape' && !box.hidden) { menu(false); burger.focus(); } });
  document.addEventListener('click', e => { if (!box.hidden && !e.target.closest('.nav')) menu(false); });
  matchMedia('(min-width: 1100px)').addEventListener('change', () => menu(false));

  // <a data-to="github" data-path="/issues">: hidden until links.js knows the address, or greyed out when it has data-soon
  document.querySelectorAll('[data-to]').forEach(a => {
    const at = LINKS[a.dataset.to]; if (at) { a.hidden = false; a.href = at + (a.dataset.path || ''); a.target = '_blank'; a.rel = 'noopener'; }
    else if (a.dataset.soon) { a.setAttribute('aria-disabled', 'true'); (a.querySelector('.go') || a).textContent = a.dataset.soon; } else a.hidden = true;
  });
  document.querySelectorAll('[data-if]').forEach(e => { e.hidden = !LINKS[e.dataset.if.replace('!', '')] !== e.dataset.if.startsWith('!'); });
  document.querySelectorAll('[data-link]').forEach(e => { e.textContent = LINKS[e.dataset.link]; });

  document.querySelectorAll('pre.code').forEach(p => {
    const b = document.createElement('button'), text = p.textContent.trim(); b.type = 'button'; b.className = 'copy-b'; b.textContent = 'Copy';
    b.onclick = async () => { try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren(p.querySelector('code') || p); b.textContent = 'Selected'; } setTimeout(() => { b.textContent = 'Copy'; }, 1600); };
    const w = document.createElement('div'); w.className = 'code-w'; p.replaceWith(w); w.append(p, b);
  });

  // ---- questions: the answers are written here, and the closest one is shown ----
  const QA = [
    ['How do I install it?', 'install download setup windows zip open run start mac macos linux exe', 'On Windows, take the zip from the <a href="/download">Download page</a>, unzip it and open Owlore.exe. There is no ready file for macOS and Linux yet.'],
    ['Will it run on my PC?', 'pc laptop computer ram memory gpu graphics card requirements need slow fast hardware specs', 'A model takes about 4 bytes of memory for each weight on the processor: 0.5 GB for SmolLM2 135M, 2 GB for Qwen2.5 0.5B. No graphics card is needed. The app has a button, "Can my PC train AI?", that runs a real test. <a href="/download#need">What each model needs</a>'],
    ['Is my data private?', 'private privacy data cloud send server telemetry account safe secret upload', 'Yes. Your text, your chats and the weights stay in one folder on your disk. There is no account and no telemetry. Owlore goes online only to download a model you pick, or to read the public chain when you ask for a token.'],
    ['Which models can it train?', 'model models train llama qwen gemma mistral smollm which support family', 'Llama, Mistral, Qwen2.5, Qwen3, Gemma 3 (text) and SmolLM2, from a Hugging Face folder. SmolLM2, Qwen2.5 and Gemma 3 are checked on the real models. The others are checked on small random ones so far.'],
    ['How does teaching work?', 'teach correct correction lesson learn answer wrong fix forget how work', 'You write the answer it should have given and press Teach. The model trains on it while it repeats 24 everyday conversations, so it keeps the rest. <a href="/try">Do it in this browser</a>'],
    ['Can I use my model elsewhere?', 'export gguf ollama lm studio llama.cpp peft adapter file elsewhere use take', 'Yes. Export one GGUF file for Ollama, LM Studio and llama.cpp, a PEFT adapter, or a full Hugging Face model.'],
    ['How does it read a token?', 'token contract check scam rug holders liquidity chain ink hookit read address wallet launch', 'It adds up the transfers from the public node of Ink and shows who holds the token, which wallets are linked, who bought at launch and whether the liquidity is locked. You set the rules. It never asks for a private key and never makes a transaction. It is not financial advice.'],
    ['Does Owlore have a token?', 'owlore coin price buy launch ca airdrop $owlore ticker presale', () => LINKS.token ? `Yes. $${LINKS.ticker}: the only contract is <code>${LINKS.token}</code>, on Robinhood Chain. <a href="/token">Token page</a>` : 'Not yet. No contract has been published, so any token that uses the name today is not ours. When there is one, its address will be on the <a href="/token">Token page</a>.'],
    ['Is it free?', 'free cost price pay license mit open source money subscription', 'Yes. The engine, the terminal program and the app are free under the MIT license. What it includes from other projects is on the Licenses page.'],
    ['What is the 3D part?', '3d studio scene picture film laser cut cutter blender render box', 'You write a line, or say what you want, and it draws it: a picture, a film, a model with its motion, or a plan for a laser cutter. <a href="/3d/">Open the studio</a>'],
  ];
  const el = document.createElement('div'); el.className = 'ask'; el.innerHTML = `<button type="button" class="ask-pill" aria-expanded="false" aria-controls="askBox">Ask a question</button>
    <section class="ask-box" id="askBox" aria-label="Ask a question" hidden><header><b>Ask about Owlore</b><button type="button" class="ask-x" aria-label="Close">×</button></header><div class="ask-log" role="log" tabindex="0"></div><div class="ask-chips"></div>
    <form><input aria-label="Your question" placeholder="Ask anything about Owlore" maxlength="200" autocomplete="off"><button class="btn btn-dark btn-sm">Ask</button></form><p>Written answers, picked in this page. Nothing you type is sent.</p></section>`; document.body.append(el);
  const pill = el.querySelector('.ask-pill'), dock = el.querySelector('.ask-box'), log = el.querySelector('.ask-log'), input = el.querySelector('input'), chips = el.querySelector('.ask-chips');
  const show = on => { dock.hidden = !on; pill.hidden = on; pill.setAttribute('aria-expanded', on); (on ? input : pill).focus({ preventScroll: true }); };
  const words = s => s.toLowerCase().match(/[a-z0-9$.]{2,}/g) || [], near = (a, b) => a === b || (a.length > 3 && b.length > 3 && (a.startsWith(b) || b.startsWith(a)));
  const answer = q => { const w = words(q), s = QA.map(([t, k]) => w.reduce((n, x) => n + (words(k).some(y => near(x, y)) ? 2 : 0) + (words(t).some(y => y.length > 3 && near(x, y)) ? 1 : 0), 0)), m = Math.max(...s); return m < 2 ? null : QA[s.indexOf(m)][2]; };
  const say = (c, html, text) => { const p = document.createElement('p'); p.className = c; if (text) p.textContent = html; else p.innerHTML = html; log.append(p); log.scrollTop = log.scrollHeight; };
  const put = (q, a) => { say('q', q, true); say('a', a ? (typeof a === 'function' ? a() : a) : 'I have no written answer for that one. Try other words, or one of the questions below.'); };
  QA.slice(0, 8).forEach(([t, , a]) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = t; b.onclick = () => put(t, a); chips.append(b); });
  pill.onclick = () => show(true); el.querySelector('.ask-x').onclick = () => show(false); dock.addEventListener('keydown', e => { if (e.key === 'Escape') show(false); });
  el.querySelector('form').onsubmit = e => { e.preventDefault(); const q = input.value.trim(); if (!q) return; input.value = ''; put(q, answer(q)); };
}
