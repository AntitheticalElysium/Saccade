// Data-collector prototype for Shaun Williams' arcade remake (headless Chromium, raw CDP): seeded episodes (Math.random
// replaced before the game loads), a scripted player choosing the joystick each tick, a frame every `every` updates read
// back raw, per-frame records (score, lives, level, state, action). Prints statistics; writes a few frames.
// node collect.js ROOT OUTDIR MODE GAMES EVERY SEED [MAXFRAMES]
const { chromium } = require(process.env.TOOLS + '/node_modules/playwright-core');
const fs = require('fs');
(async () => {
  const [root, out, mode, games, every, seed, maxf] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ executablePath: '/usr/bin/chromium', args: ['--disable-gpu', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width: 300, height: 364 } });   // screen 290 x 354 + 10: scale 1
  const cdp = await page.context().newCDPSession(page);
  await page.addInitScript({ content: `(function(){ var s = 1;
    function m() { s |= 0; s = s + 0x6D2B79F5 | 0; var t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296; }
    Math.random = m; window.__seed = function(v) { s = v; }; })();` });
  await page.goto('file://' + root + '/debug.htm');
  await page.waitForTimeout(1500);
  const js = async (e) => { const r = await cdp.send('Runtime.evaluate', { expression: e, returnByValue: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 1500)); return r.result.value; };
  await js(`executive.stop();
  window.P = (function() {
    var ps = 7, rnd = function() { ps = ps + 0x6D2B79F5 | 0; var t = Math.imul(ps ^ ps >>> 15, 1 | ps); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    var D = [[0,-1,DIR_UP],[-1,0,DIR_LEFT],[0,1,DIR_DOWN],[1,0,DIR_RIGHT]], held = 0, heldDir;
    var o = { eps: 0.03, risk: 3, seed: function(v) { ps = v; },
      choose: function() {
        if (held > 0) { held--; return heldDir; }
        if (rnd() < o.eps) { held = 4 + Math.floor(rnd() * 30); heldDir = Math.floor(rnd() * 4); return heldDir; }
        var W = map.numCols, t = pacman.tile, danger = {}, prey = {};
        for (var i = 0; i < ghosts.length; i++) { var g = ghosts[i]; if (g.mode != GHOST_OUTSIDE) continue;
          if (g.scared) { prey[g.tile.x + ',' + g.tile.y] = 1; continue; }
          for (var dx = -o.risk; dx <= o.risk; dx++) for (var dy = -o.risk; dy <= o.risk; dy++)
            if (Math.abs(dx) + Math.abs(dy) <= o.risk) danger[((g.tile.x + dx) % W + W) % W + ',' + (g.tile.y + dy)] = 1; }
        var sk = t.x + ',' + t.y, prev = {}, q = [[t.x, t.y]], goal = null; prev[sk] = null;
        while (q.length) { var c = q.shift(), k = c[0] + ',' + c[1], tile = map.getTile(c[0], c[1]);
          if (k != sk && (tile == '.' || tile == 'o' || prey[k])) { goal = c; break; }
          for (var j = 0; j < 4; j++) { var nx = ((c[0] + D[j][0]) % W + W) % W, ny = c[1] + D[j][1], nk = nx + ',' + ny;
            if (nk in prev || !map.isFloorTile(nx, ny) || (danger[nk] && !prey[nk])) continue; prev[nk] = c; q.push([nx, ny]); } }
        if (!goal) return Math.floor(rnd() * 4);
        var cur = goal; while (prev[cur[0] + ',' + cur[1]] && (prev[cur[0] + ',' + cur[1]][0] != t.x || prev[cur[0] + ',' + cur[1]][1] != t.y)) cur = prev[cur[0] + ',' + cur[1]];
        for (var j = 0; j < 4; j++) if ((((t.x + D[j][0]) % W + W) % W) == cur[0] && t.y + D[j][1] == cur[1]) return D[j][2];
        return pacman.dirEnum; } };
    return o; })();
  window.names = function() { return state === playState ? 'play' : state === deadState ? 'dead' : state === finishState ? 'finish' :
    state === overState ? 'over' : (state === readyNewState || state === readyRestartState) ? 'ready' : 'other'; };
  window.run = function(n, every) { var w = canvas.width, h = canvas.height, c = canvas.getContext('2d'), out = new Uint8Array(n * w * h * 3), rec = [];
    for (var f = 0; f < n; f++) { var a = -1;
      for (var i = 0; i < every; i++) { if (state === playState) { a = P.choose(); pacman.inputDirEnum = a; } state.update(); }
      renderer.beginFrame(); state.draw(); if (hud.isValidState()) renderer.renderFunc(hud.draw); renderer.endFrame();
      var d = c.getImageData(0, 0, w, h).data; for (var p = 0, q2 = f * w * h * 3; p < d.length; p += 4) { out[q2++] = d[p]; out[q2++] = d[p+1]; out[q2++] = d[p+2]; }
      rec.push([getScore(), extraLives, level, names(), a]); if (state === overState) { n = f + 1; break; } }
    var s = ''; for (var i = 0; i < n * w * h * 3; i += 32768) s += String.fromCharCode.apply(null, out.subarray(i, Math.min(i + 32768, n * w * h * 3)));
    return [w, h, rec, btoa(s)]; }; 1`);
  const stats = []; const t0 = Date.now(); let total = 0;
  for (let g = 0; g < +games; g++) {
    await js(`__seed(${+seed * 1000 + g}); P.seed(${+seed * 7919 + g}); gameMode = ${+mode}; switchState(newGameState); 1`);
    let recs = [], first = null;
    while (true) {
      const [w, h, rec, b] = await js(`run(100, ${+every})`);
      if (!first) { first = Buffer.from(b, 'base64'); fs.writeFileSync(`${out}/g${g}_first.rgb`, first.subarray(0, w * h * 3 * 4)); }
      recs = recs.concat(rec); total += rec.length;
      if (rec[rec.length - 1][3] === 'over' || recs.length >= +(maxf || 20000)) { fs.writeFileSync(`${out}/g${g}_last.rgb`, Buffer.from(b, 'base64').subarray(0, w * h * 3)); break; }
    }
    fs.writeFileSync(`${out}/g${g}.json`, JSON.stringify(recs));
    stats.push({ game: g, frames: recs.length, final_score: recs[recs.length - 1][0], max_level: Math.max(...recs.map(r => r[2])) });
  }
  const s = (Date.now() - t0) / 1000;
  console.log(JSON.stringify({ mode: +mode, every: +every, games: stats, frames: total, seconds: s, frames_per_s: Math.round(total / s) }));
  await browser.close();
})();
