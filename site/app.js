'use strict';
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = id => document.getElementById(id);

// hero: 30 rows of drifting symbols; a curve draws up from the bottom and a dotted channel
// opens in each row it passes, holds, erases, then a new curve starts (12s loop, like the source)
const CH = '^%|</:?@\\&*!;=$~>+#_', CHAN = ['       ...---····---...      ', '      ....---···----...      ', '      ...----···---....      '];
const asc = $('ascii'), apath = document.querySelector('.ascii-line path'), ROWS = 30;
const owl = $('owl'); let owlAt = [];
let cols = 72, grid = [], pres = [], lut = [], chanAt = [], seg = [0, 0];
const rnd = () => CH[Math.random() * CH.length | 0];
function asciiLayout() {
  const w = asc.parentElement.clientWidth, h = asc.parentElement.clientHeight;
  cols = Math.max(20, Math.floor(w / 5.5));
  const m = document.createElement('canvas').getContext('2d'); m.font = '10px ' + getComputedStyle(document.body).getPropertyValue('--mono');
  const cw = m.measureText('0').width; // fit the columns to the box whatever the mono font's width
  asc.textContent = ''; pres = []; grid = [];
  for (let r = 0; r < ROWS; r++) {
    const p = document.createElement('pre');
    p.style.top = ((r + .5) * h / ROWS - 6) + 'px'; p.style.letterSpacing = (w / cols - cw) + 'px';
    asc.append(p); pres.push(p); grid.push(Array.from({ length: cols }, rnd));
    chanAt[r] = CHAN[r % 3];
  }
  const A = asc.parentElement.getBoundingClientRect(), O = owl.getBoundingClientRect(), u = O.width / 16, wide = [3, 5, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 7, 7, 3];
  owlAt = pres.map((_, r) => {
    const j = Math.floor((A.top + (r + .5) * h / ROWS - O.top) / u), near = wide.slice(Math.max(0, j - 1), Math.max(0, j + 2)); if (!near.length || j > 18) return null;
    const half = (Math.max(...near) + .9) * u, mid = O.left + O.width / 2 - A.left; return [Math.floor((mid - half) / w * cols), Math.ceil((mid + half) / w * cols)];
  });
}
function newCurve() {
  const ys = [1000, 820, 620, 400, 180, 0], xs = ys.map((y, i) => i === 0 || i === 5 ? 140 : 90 + Math.random() * 100);
  const P = ys.map((y, i) => [xs[i], y]), at = i => P[Math.max(0, Math.min(5, i))];
  let d = `M ${P[0][0]} ${P[0][1]}`;
  for (let i = 0; i < 5; i++) {
    const a = at(i - 1), b = at(i), c = at(i + 1), e = at(i + 2);
    d += ` C ${b[0] + (c[0] - a[0]) / 6} ${b[1] + (c[1] - a[1]) / 6}, ${c[0] - (e[0] - b[0]) / 6} ${c[1] - (e[1] - b[1]) / 6}, ${c[0]} ${c[1]}`;
  }
  apath.setAttribute('d', d);
  const L = apath.getTotalLength(); lut = [];
  for (let k = 0; k <= 200; k++) { const p = apath.getPointAtLength(L * k / 200); lut.push([p.x, p.y]); }
  return L;
}
const xAt = y => { for (let k = 1; k < lut.length; k++) if (lut[k][1] <= y) { const [x0, y0] = lut[k - 1], [x1, y1] = lut[k]; return x0 + (x1 - x0) * (y0 - y) / ((y0 - y1) || 1); } return 140; };
function asciiDraw() {
  const [a, b] = seg; // visible part of the curve, as fractions of its length from the bottom
  const yTop = lut.length ? lut[Math.round(b * 200)][1] : 0, yBot = lut.length ? lut[Math.round(a * 200)][1] : 0;
  for (let r = 0; r < ROWS; r++) {
    const row = grid[r].slice(), y = r / (ROWS - 1) * 1000;
    if (b > a && y >= yTop - 1 && y <= yBot + 1) {
      const c = Math.round(xAt(y) / 280 * cols) - 14;
      for (let k = 0; k < 29; k++) if (c + k >= 0 && c + k < cols) row[c + k] = chanAt[r][k];
    }
    // keep the symbols off the owl: a gap that follows his outline
    const o = owlAt[r]; if (o) for (let k = Math.max(0, o[0]); k < Math.min(cols, o[1]); k++) row[k] = ' ';
    pres[r].textContent = row.join('');
  }
}
const ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
asciiLayout(); newCurve();
if (still) { seg = [0, 1]; asciiDraw(); }
else {
  let t0 = performance.now(), lastTick = 0;
  const DRAW = 7000, HOLD = 1000, ERASE = 4500, REST = 600;
  const loop = t => {
    let e = t - t0;
    if (e > DRAW + HOLD + ERASE + REST) { t0 = t; e = 0; newCurve(); }
    seg = e < DRAW ? [0, ease(e / DRAW)] : e < DRAW + HOLD ? [0, 1] : e < DRAW + HOLD + ERASE ? [ease((e - DRAW - HOLD) / ERASE), 1] : [1, 1];
    apath.style.strokeDasharray = '1000'; apath.setAttribute('pathLength', '1000');
    apath.style.strokeDashoffset = String(1000 * (seg[0] >= seg[1] ? 1 : seg[0] > 0 ? -seg[0] : 1 - seg[1]));
    if (t - lastTick > 120) { // a few symbols change every tick
      lastTick = t;
      for (let n = 0; n < ROWS * cols * .04; n++) grid[Math.random() * ROWS | 0][Math.random() * cols | 0] = rnd();
    }
    asciiDraw(); requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
document.fonts.ready.then(() => { asciiLayout(); asciiDraw(); });
new ResizeObserver(() => { asciiLayout(); asciiDraw(); }).observe(asc.parentElement); // also when a wider window shows it again

// the owl looks at the pointer, his squares move out of its way, and he blinks now and then
if (!still) {
  const pupils = owl.querySelector('.pupils'), squares = [...owl.querySelectorAll('rect[rx]')].map(el => ({ el, x: +el.getAttribute('x') + .46, y: +el.getAttribute('y') + .46, off: false }));
  // within 5 squares of the pointer each one is pushed away, up to .35 of a square
  const nudge = (px, py) => { for (const s of squares) {
    const x = s.x - px, y = s.y - py, d = Math.hypot(x, y), near = d < 5; if (!near && !s.off) continue;
    const k = near ? (1 - d / 5) * .35 / (d || 1) : 0; s.off = near; s.el.setAttribute('transform', `translate(${(x * k).toFixed(3)} ${(y * k).toFixed(3)})`);
  } };
  addEventListener('pointermove', e => {
    const b = owl.getBoundingClientRect(); if (b.bottom < 0) return; nudge((e.clientX - b.left) / b.width * 16, (e.clientY - b.top) / b.width * 16); const x = e.clientX - (b.left + b.width / 2), y = e.clientY - (b.top + b.height * .33), d = Math.hypot(x, y) || 1, k = Math.min(1, d / 160);
    pupils.style.transform = `translate(${x / d * k * .95}px, ${y / d * k * .8}px)`;
  }, { passive: true });
  const rest = () => nudge(-99, -99); document.documentElement.addEventListener('pointerleave', rest); addEventListener('pointercancel', rest);
  const blink = () => { owl.classList.add('shut'); setTimeout(() => owl.classList.remove('shut'), 130); setTimeout(blink, 2600 + Math.random() * 3800); }; setTimeout(blink, 1800);
}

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

// dusk: the page turns from day to night as the sky scrolls by. The tables were read off the source every
// 200px at 1440x900, starting 500px before the sky reaches the top; t is the share of the whole ride.
const DUSK = [[214,239,243,236,240,238,252,250,241],[201,229,236,231,236,232,248,245,227],[182,209,222,223,228,222,243,235,206],[161,184,203,216,218,210,239,225,184],[137,154,181,205,201,196,239,215,161],[108,121,160,190,178,179,241,205,142],[82,91,138,175,159,170,241,195,130],[59,64,116,154,136,160,237,186,125],[39,43,97,122,112,146,225,178,126],[24,30,78,90,94,128,204,169,129],[15,23,60,70,85,110,175,157,129],[10,20,45,54,76,92,143,138,122],[7,18,33,39,63,74,112,113,104],[6,16,24,28,51,59,84,92,75],[5,14,19,20,40,46,45,73,51],[5,13,16,16,33,38,28,60,59],[5,13,16,15,32,36,25,50,56]];
const CLOUD = [[206,203,197,239,216,163],[205,201,196,239,215,161],[202,197,193,239,213,157],[198,191,188,239,210,152],[192,181,181,240,206,144],[184,171,175,241,201,136],[173,157,169,241,194,129],[158,139,161,238,187,125],[132,119,150,229,180,126],[98,97,134,212,172,128],[78,89,117,188,163,129],[59,79,98,154,145,126],[43,67,79,121,120,111],[30,54,62,90,96,81],[22,43,49,52,78,52],[16,34,39,32,63,56],[15,32,36,25,50,56]];
const FADE = [.08, .32, .61, .87, 1], STAR = [.008, .035, .079, .137, .207, .286, .371, .459, .549, .638, .723, .8, .869, .926, .968, .994, 1];
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const tween = (T, i) => { const a = clamp(Math.floor(i), 0, T.length - 1), b = Math.min(a + 1, T.length - 1), f = clamp(i - a); return Array.isArray(T[a]) ? T[a].map((v, k) => Math.round(v + (T[b][k] - v) * f)) : T[a] + (T[b] - T[a]) * f; };
const grad = c => { const o = []; for (let i = 0; i < c.length; i += 3) o.push(`rgb(${c.slice(i, i + 3)})`); return `linear-gradient(${o})`; };
const dusk = $('dusk'), sky = $('sky'), clouds = sky.querySelector('.clouds'), starEl = sky.querySelector('.stars'), fcopy = $('finalCopy'), fwin = $('finalWin'), fbox = fwin.parentElement;
let duskOn = false;
function duskDraw() {
  const vh = innerHeight, rel = -sky.getBoundingClientRect().top, H = starEl.offsetHeight, t = (rel + vh) / (H + vh);
  duskOn = t > 0; dusk.style.visibility = t > .06 ? 'visible' : 'hidden'; if (!duskOn) return;
  const i = (t * 4260 - 400) / 200; // table row: 4260px is the ride the tables were read on
  dusk.style.opacity = i < 0 ? clamp((i + .4) / .4) * .08 : tween(FADE, i);
  dusk.style.background = grad(tween(DUSK, i)); clouds.style.background = grad(tween(CLOUD, i));
  starEl.style.opacity = i < 0 ? 0 : tween(STAR, i);
  if (still) return;
  starEl.style.transform = `translateY(${(-50 * (1 - clamp(t))).toFixed(3)}%)`;
  const cr = fcopy.parentElement.getBoundingClientRect().top; // the copy sits at the top of its parent
  fcopy.style.transform = `translateY(${(-10 + 20 * clamp((vh - cr) / (vh + fcopy.offsetHeight))).toFixed(2)}%)`;
  // the window waits one full height up, then settles: slow at the end
  const wr = fbox.getBoundingClientRect().top, left = document.documentElement.scrollHeight - vh - scrollY;
  const p = clamp(Math.max((2.785 * vh - wr) / (3.248 * vh), left < 2 ? 1 : 0));
  fwin.style.transform = `translateY(${(-100 * (1 - p) ** 2).toFixed(2)}%)`;
}
let dq = false; const duskAsk = () => { if (!dq) { dq = true; requestAnimationFrame(() => { dq = false; duskDraw(); }); } };
addEventListener('scroll', duskAsk, { passive: true }); addEventListener('resize', duskAsk); duskDraw();

// northern lights behind the closing window
(() => {
  const cv = $('aurora'), gl = cv.getContext('webgl', { alpha: true, premultipliedAlpha: true });
  if (!gl) { cv.style.background = 'radial-gradient(70% 60% at 50% 45%, #12a86e, transparent)'; return; }
  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; }, pr = gl.createProgram();
  gl.attachShader(pr, sh(gl.VERTEX_SHADER, 'attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}'));
  gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, `precision highp float;uniform vec2 r;uniform float t;
    float h(float n){return fract(sin(n)*43758.5453);}
    float n1(float x){float i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return mix(h(i),h(i+1.),f);}
    // one long sheet of light seen edge-on: where the ribbon x(s) doubles back its layers add up, so every fold is a hard edge
    float ribbon(float s,float t){float w=1.-smoothstep(.45,.95,s);
      return 1.5*s-.25+w*(.17*sin(s*13.+1.2+t*.02)+.085*sin(s*31.-t*.05))+.03*sin(t*.07+s*4.);}
    void main(){vec2 u=gl_FragCoord.xy/r;float x=(u.x-.5)*(1.+.09*u.y)+.5;
      float band=n1(u.y*2.6+u.x*.9+t*.05+3.);
      vec3 sum=vec3(0.);float a=ribbon(0.,t);
      for(int i=1;i<=72;i++){float s=float(i)/72.,b=ribbon(s,t);
        if((a-x)*(b-x)<=0.&&a!=b){float q=s-(b-x)/(b-a)/72.;
          float foot=.225+.13*q+.012*sin(q*7.+t*.06),y=u.y-foot,soft=mix(.045,.13,smoothstep(.5,.95,q));
          float l=smoothstep(0.,soft,y)*(1.-smoothstep(.14,.56,y))*(.34+.3*n1(q*7.+t*.08));
          sum+=l*mix(vec3(0.,.58,.48),vec3(0.,.78,.32),smoothstep(-.02,.14,y+max(0.,q-.55)*.5));}
        a=b;}
      float glow=smoothstep(.27,.52,u.y+.07*u.x-.03)*(.8+.6*band)*(1.-.45*smoothstep(.7,1.15,u.y*.75+u.x*.4));
      sum+=glow*vec3(0.,.7,.29);
      gl_FragColor=vec4((.35+.26*n1(u.x*2.2+t*.07+9.))*(1.-exp(-1.45*sum)),0.);}`)); // alpha 0 on premultiplied colour: the light only ever adds
  gl.linkProgram(pr); if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) return; gl.useProgram(pr);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.bindAttribLocation(pr, 0, 'p'); const loc = gl.getAttribLocation(pr, 'p'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const ur = gl.getUniformLocation(pr, 'r'), ut = gl.getUniformLocation(pr, 't'); let on = false;
  const draw = t => { const W = cv.clientWidth >> 1, H = cv.clientHeight >> 1; if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; gl.viewport(0, 0, W, H); } gl.uniform2f(ur, W, H); gl.uniform1f(ut, t / 1000 * 2); gl.drawArrays(gl.TRIANGLES, 0, 3); if (on && !still) requestAnimationFrame(draw); };
  new IntersectionObserver(([e]) => { const was = on; on = e.isIntersecting; if (on && !was) requestAnimationFrame(draw); }).observe(cv);
})();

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
