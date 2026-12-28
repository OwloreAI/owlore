'use strict';
// Nali, the owl of Owlore, drawn in squares. # his body, = his wings, . and : his chest, w and o his eyes, v his beak and feet.
const NALI = [' #      ', ' ###    ', ' #######', '##www###', '#wwwww##', '#wwoow#v', '#wwoow#v', '##www###', ' #######', '########', '==#.:.:.', '===:.:.:', '===.:.:.', '===:.:.:', ' ==.:.:.', ' =#:.:.:', '  ######', '   vv   '].map(r => r + [...r].reverse().join(''));
// What he wears is five colours and nothing else, and all of it is free: body, wings, chest, spots, beak.
const SKINS = [['nali', 'Nali', '#1f8f80', '#146558', '#d9efe9', '#8fcabf', '#f0a020'], ['barn', 'Barn', '#d9a662', '#b07a3a', '#fbf1df', '#e3c79c', '#6d5a48'], ['snowy', 'Snowy', '#f1f4f8', '#c9d3df', '#ffffff', '#b4c0ce', '#f2b632'], ['moss', 'Moss', '#6f8f3c', '#4f6a28', '#e4ecc9', '#b3c67f', '#f0a020'],
  ['plum', 'Plum', '#8d5aa8', '#663d7e', '#f0e2f6', '#c7a1d8', '#ffb74d'], ['brick', 'Brick', '#c0533d', '#8f3626', '#fbe3da', '#e39f8b', '#ffd166'], ['ink', 'Ink', '#4a5568', '#313a49', '#dfe5ee', '#97a3b6', '#ff8a5c'], ['honey', 'Honey', '#f0b429', '#c98512', '#fff3cf', '#f6d27a', '#7a4a12']]
  .map(([id, name, body, wing, chest, spot, beak]) => { const c = { '#': body, '=': wing, '.': chest, ':': spot, v: beak, w: '#ffffff', o: '#101417' }; return { id, name, at: (j, i) => c[(NALI[j] || '')[i]] || null, under: (j, i) => /[wo]/.test((NALI[j] || '')[i]) ? body : c[(NALI[j] || '')[i]], lid: '#101417' }; });
let SKIN = SKINS[0];
const skinOf = id => SKINS.find(s => s.id === id) || SKINS[0];
/** His squares as SVG: `b` his body, `e` his eyes, `l` his eyelids. */
const naliSvg = (s = SKIN, lids = false) => NALI.map((r, j) => [...r].map((k, i) => k === ' ' ? '' : `<rect class="${/[wo]/.test(k) ? 'e' : 'b'}" style="--c:${s.at(j, i)};--u:${s.under(j, i)}" x="${i + .05}" y="${j + .05}" width=".9" height=".9" rx=".14"/>`).join('')).join('') + (lids ? [...NALI[5]].map((k, i) => /[wo]/.test(k) ? `<rect class="l" style="--c:${s.lid}" x="${i}" y="5.8" width="1" height=".45"/>` : '').join('') : '');
/** The same on a canvas, `u` wide a square. */
function drawNali(x, X, Y, u, s = SKIN) { NALI.forEach((r, j) => [...r].forEach((k, i) => { if (k === ' ') return; x.fillStyle = s.at(j, i); x.beginPath(); x.roundRect(X + i * u, Y + j * u, u * .9, u * .9, u * .14); x.fill(); })); }
/** Nali on a picture: his top left corner and the side of one of his squares. */
const naliMark = (x, X, Y, u, s = SKIN) => NALI.forEach((r, j) => [...r].forEach((k, i) => { const c = s.at(j, i); if (c) { x.fillStyle = c; x.fillRect(X + i * u, Y + j * u, u, u); } }));
