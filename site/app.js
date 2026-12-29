'use strict';
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = id => document.getElementById(id);

// reveal on scroll, and start each scene once it is seen
const seen = new IntersectionObserver(es => es.forEach(e => {
  if (!e.isIntersecting) return; e.target.classList.add('in', 'seen'); seen.unobserve(e.target);
}), { threshold: .2 });
document.querySelectorAll('.reveal, .loop').forEach(el => seen.observe(el));

// proof cards: the top row is an accordion, one card wide (3fr) or none, like the source
const topRow = document.querySelector('.cards:not(.three)'), tcs = [...topRow.children];
const widen = i => {
  tcs.forEach((c, j) => {
    const b = c.querySelector('.tc-btn'), o = j === i;
    c.classList.toggle('open', o); b.setAttribute('aria-expanded', o);
    b.setAttribute('aria-label', o ? 'Collapse card' : 'Expand card from ' + c.dataset.name);
  });
  topRow.style.gridTemplateColumns = tcs.map((_, j) => j === i ? '3fr' : '1fr').join(' ');
};
tcs.forEach((c, i) => c.addEventListener('click', e => {
  if (!c.classList.contains('open')) widen(i);
  else if (e.target.closest('.tc-btn')) widen(-1);
}));
widen(1);

// final window: the review pane drifts down and back up on its own, pausing at each end, like the source
const pane = document.querySelector('.ap-scroll');
if (pane && !still) {
  let dir = 1, wait = 1500, last = 0, vis = false, pos = 0;
  new IntersectionObserver(([e]) => { vis = e.isIntersecting; }).observe(pane);
  const drift = t => {
    const dt = Math.min(t - last, 50); last = t;
    if (vis) {
      if (wait > 0) wait -= dt;
      else {
        const end = pane.scrollHeight - pane.clientHeight;
        pos = Math.max(0, Math.min(end, pos + dir * dt * .12)); // own float: scrollTop rounds small steps away
        pane.scrollTop = pos;
        if (pos === end || pos === 0) { dir = -dir; wait = 2000; }
      }
    }
    requestAnimationFrame(drift);
  };
  requestAnimationFrame(drift);
}

// the example app at the end: both buttons answer, and a second press takes it back
{
  const act = document.querySelector('#finalWin .ap-act'), msg = act.querySelector('b'), first = msg.textContent; let now = ''; msg.setAttribute('role', 'status');
  for (const [k, t] of [['.no', 'Rejected. my-assistant stays at v2.'], ['.yes', 'Saved as my-assistant v3.']]) act.querySelector(k).onclick = () => { now = now === k ? '' : k; msg.textContent = now ? t : first; };
}
