// One collector: plays seeded games of Shaun Williams' arcade Pac-Man remake headless and writes, per episode, the
// arcade screen (224 x 288, the remake's margin and menu button cut away) every K updates as raw RGB, and the records.
// The game's own global `Map` breaks Playwright's page helper, so the page is driven through raw CDP Runtime.evaluate.
// node worker.js ROOT JOBS.json OUTDIR      (JOBS: [{seed, start_level, player, params}], see build.py)
const { chromium } = require(process.env.TOOLS + '/node_modules/playwright-core');
const fs = require('fs');

const PAGE = `
executive.stop();
triggerCutsceneAtEndLevel = function() { return false; };          // intermissions skipped (not interactive)
window.P = (function() {
  var ps = 1, rnd = function() { ps = ps + 0x6D2B79F5 | 0; var t = Math.imul(ps ^ ps >>> 15, 1 | ps);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  var D = [[0, -1, DIR_UP], [-1, 0, DIR_LEFT], [0, 1, DIR_DOWN], [1, 0, DIR_RIGHT]];
  var o = { kind: 'planner', smin: 3, eps: 0.02, chase: 1, fruit: 1, react: 1, release: 0, wrong: 0, held: 0, heldDir: -1,
            last: -1, wait: 0, ahead: 0, turnAt: '', turnDir: -1 };
  // ahead (tiles, v2): with several updates per frame Pac-Man crosses about a tile between joystick readings, so the
  // players press the next turn early; a held key turns him at the first update where its way is open (Player.steer).
  // ahead 0 is v1 exactly (no extra random draws).
  var W = function() { return map.numCols; };
  var wrap = function(x) { return ((x % W()) + W()) % W(); };
  var open = function(x, y) { return map.isFloorTile(wrap(x), y); };
  // distance (through floor tiles) from every tile to the nearest active, non-frightened ghost
  var safety = function() {
    var d = {}, q = [];
    for (var i = 0; i < ghosts.length; i++) { var g = ghosts[i];
      if (g.mode != GHOST_OUTSIDE || g.scared) continue;
      var k = wrap(g.tile.x) + ',' + g.tile.y; if (!(k in d)) { d[k] = 0; q.push([wrap(g.tile.x), g.tile.y]); } }
    for (var h = 0; h < q.length; h++) { var c = q[h], dc = d[c[0] + ',' + c[1]];
      for (var j = 0; j < 4; j++) { var nx = wrap(c[0] + D[j][0]), ny = c[1] + D[j][1], nk = nx + ',' + ny;
        if (!(nk in d) && open(nx, ny)) { d[nk] = dc + 1; q.push([nx, ny]); } } }
    return d; };
  var plan = function() {
    var t = pacman.tile, sx = wrap(t.x), sy = t.y, sk = sx + ',' + sy, safe = safety();
    var sd = function(k) { return k in safe ? safe[k] : 99; };
    var prey = {};
    if (o.chase) for (var i = 0; i < ghosts.length; i++) { var g = ghosts[i];
      if (g.mode == GHOST_OUTSIDE && g.scared) prey[wrap(g.tile.x) + ',' + g.tile.y] = 1; }
    var threatened = sd(sk) <= o.smin + 1, prev, goal = null;
    var search = function(isGoal, limit) {                       // nearest goal through tiles that stay safe
      prev = {}; prev[sk] = null; var q = [[sx, sy]], depth = {}; depth[sk] = 0;
      for (var h = 0; h < q.length; h++) { var c = q[h], k = c[0] + ',' + c[1];
        if (k != sk && isGoal(k, map.getTile(c[0], c[1]))) return c;
        if (depth[k] >= limit) continue;
        for (var j = 0; j < 4; j++) { var nx = wrap(c[0] + D[j][0]), ny = c[1] + D[j][1], nk = nx + ',' + ny;
          if (nk in prev || !open(nx, ny) || (sd(nk) < o.smin && !prey[nk])) continue;
          prev[nk] = c; depth[nk] = depth[k] + 1; q.push([nx, ny]); } }
      return null; };
    if (o.fruit && fruit.isPresent() && !threatened) {           // the fruit first, when it is in reach
      var fk = Math.floor(fruit.pixel.x / tileSize) + ',' + Math.floor(fruit.pixel.y / tileSize);
      var fk2 = Math.floor((fruit.pixel.x + 1) / tileSize) + ',' + Math.floor(fruit.pixel.y / tileSize);
      goal = search(function(k) { return k == fk || k == fk2; }, 40); }
    if (!goal) goal = search(function(k, tile) { return prey[k] || tile == 'o' || (tile == '.' && !threatened); }, 999);
    if (!goal && threatened) goal = search(function(k, tile) { return tile == '.'; }, 999);   // any safe dot
    if (!goal) {                                                 // flee: the open neighbour farthest from the ghosts
      var best = -1, bd = -1;
      for (var j = 0; j < 4; j++) { var nx = wrap(sx + D[j][0]), ny = sy + D[j][1];
        if (!open(nx, ny)) continue; var v = sd(nx + ',' + ny) + rnd() * 0.5; if (v > bd) { bd = v; best = D[j][2]; } }
      return best >= 0 ? best : Math.floor(rnd() * 4); }
    var cur = goal, path = [goal];
    while (prev[cur[0] + ',' + cur[1]] && !(prev[cur[0] + ',' + cur[1]][0] == sx && prev[cur[0] + ',' + cur[1]][1] == sy))
      { cur = prev[cur[0] + ',' + cur[1]]; path.unshift(cur); }
    path.unshift([sx, sy]);
    var step = function(a, b) { for (var j = 0; j < 4; j++) if (wrap(a[0] + D[j][0]) == b[0] && a[1] + D[j][1] == b[1]) return j; return -1; };
    var first = step(path[0], path[1]);
    if (o.ahead > 0 && first >= 0 && D[first][2] == pacman.dirEnum)    // on the path already: press its next turn early,
      for (var i = 1; i < Math.min(path.length - 1, o.ahead + 1); i++) {  // unless that way opens before the turn's tile
        var d = step(path[i], path[i + 1]);
        if (d == first) continue;
        for (var m = 0; m < i; m++) if (open(path[m][0] + D[d][0], path[m][1] + D[d][1])) return D[first][2];
        return D[d][2];
      }
    if (first >= 0) return D[first][2];
    return pacman.dirEnum; };
  var walk = function() {                                        // random turns at junctions, rarely reversing
    var t = pacman.tile, opts = [];
    for (var j = 0; j < 4; j++) if (open(t.x + D[j][0], t.y + D[j][1])) opts.push(D[j][2]);
    var ahead = opts.indexOf(pacman.dirEnum) >= 0;
    if (o.ahead > 0 && ahead && opts.length <= 2) {                      // v2: decide the next junction's turn early
      var d = pacman.dirEnum, x = t.x, y = t.y, seen = [[x, y]];
      for (var i = 0; i < o.ahead; i++) {
        x = wrap(x + D[d][0]); y += D[d][1];
        var jo = []; for (var j = 0; j < 4; j++) if (open(x + D[j][0], y + D[j][1])) jo.push(D[j][2]);
        if (jo.length > 2 || jo.indexOf(d) < 0) {
          if (o.turnAt != x + ',' + y) {
            var pool2 = jo.filter(function(q) { return q != (d + 2) % 4 || rnd() < 0.1; });
            o.turnAt = x + ',' + y; o.turnDir = (pool2.length ? pool2 : jo)[Math.floor(rnd() * (pool2.length ? pool2.length : jo.length))];
          }
          for (var m = 0; m < seen.length; m++) if (o.turnDir != d && open(seen[m][0] + D[o.turnDir][0], seen[m][1] + D[o.turnDir][1])) return d;
          return o.turnDir;
        }
        seen.push([x, y]);
      }
      return d;
    }
    if (ahead && opts.length <= 2 && rnd() < 0.97) return pacman.dirEnum;
    var rev = (pacman.dirEnum + 2) % 4, pool = opts.filter(function(d) { return d != rev || rnd() < 0.1; });
    return (pool.length ? pool : opts)[Math.floor(rnd() * (pool.length ? pool.length : opts.length))]; };
  // one joystick reading per frame (-1 = released); human-like players react every "react" frames, release the stick
  // and press a wrong direction now and then
  o.choose = function() {
    if (o.kind == 'autoplay') return -2;
    if (o.held > 0) { o.held--; return o.heldDir; }
    if (o.wait > 0) { o.wait--; return o.last; }
    if (rnd() < o.eps) { o.held = 3 + Math.floor(rnd() * 20); o.heldDir = Math.floor(rnd() * 4); return o.heldDir; }
    if (rnd() < o.release) { o.held = 2 + Math.floor(rnd() * 10); o.heldDir = -1; return -1; }
    if (rnd() < o.wrong) { o.held = 1 + Math.floor(rnd() * 4); o.heldDir = Math.floor(rnd() * 4); return o.heldDir; }
    o.last = o.kind == 'walker' ? walk() : plan();
    o.wait = o.react - 1;
    return o.last; };
  o.seed = function(v) { ps = v; o.held = 0; o.wait = 0; o.last = -1; };
  return o; })();
window.stateCode = function() {
  return state === playState ? 0 : state === readyNewState || state === readyRestartState ? 1 : state === deadState ? 2 :
    state === finishState ? 3 : state === overState ? 4 : 5; };
window.run = function(n, k) {
  var c = canvas.getContext('2d'), out = new Uint8Array(n * 288 * 224 * 3), rec = [], done = false, f = 0;
  for (; f < n && !done; f++) {
    var a = P.choose();
    for (var i = 0; i < k; i++) {
      if (a == -2) pacman.ai = true; else pacman.inputDirEnum = a >= 0 ? a : undefined;
      state.update();
    }
    var act = a == -2 ? (pacman.nextDirEnum == undefined ? -1 : pacman.nextDirEnum) : a;
    renderer.beginFrame(); state.draw(); if (hud.isValidState()) renderer.renderFunc(hud.draw); renderer.endFrame();
    var d = c.getImageData(33, 33, 224, 288).data;
    for (var p = 0, q = f * 288 * 224 * 3; p < d.length; p += 4) { out[q++] = d[p]; out[q++] = d[p + 1]; out[q++] = d[p + 2]; }
    rec.push([act + 1, getScore(), extraLives, level, stateCode()]);
    done = state === overState;
  }
  var s = '', m = f * 288 * 224 * 3;
  for (var i = 0; i < m; i += 32768) s += String.fromCharCode.apply(null, out.subarray(i, Math.min(i + 32768, m)));
  return [rec, btoa(s)]; };
window.start = function(seed, level, mode, params) {
  __seed(seed); P.seed(seed * 7919 + 13); for (var key in params) P[key] = params[key]; P.kind = mode;
  pacman.ai = false; gameMode = GAME_PACMAN; practiceMode = false; turboMode = false;
  newGameState.setStartLevel(level); switchState(newGameState);
  var c = canvas.getContext('2d'), d = c.getImageData(33, 33, 224, 288).data, first = new Uint8Array(288 * 224 * 3);
  renderer.beginFrame(); state.draw(); if (hud.isValidState()) renderer.renderFunc(hud.draw); renderer.endFrame();
  d = c.getImageData(33, 33, 224, 288).data;
  for (var p = 0, q = 0; p < d.length; p += 4) { first[q++] = d[p]; first[q++] = d[p + 1]; first[q++] = d[p + 2]; }
  var s = ''; for (var i = 0; i < first.length; i += 32768) s += String.fromCharCode.apply(null, first.subarray(i, i + 32768));
  return [[0, getScore(), extraLives, level, stateCode()], btoa(s)]; };
1`;

(async () => {
  const [root, jobsFile, out] = process.argv.slice(2);
  const jobs = JSON.parse(fs.readFileSync(jobsFile, 'utf8'));
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ executablePath: '/usr/bin/chromium', args: ['--disable-gpu', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width: 300, height: 364 } });   // screen 290 x 354 + 10: scale 1
  await page.addInitScript({ content: `(function(){ var s = 1;
    Math.random = function() { s = s + 0x6D2B79F5 | 0; var t = Math.imul(s ^ s >>> 15, 1 | s);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    window.__seed = function(v) { s = v; }; })();` });
  await page.goto('file://' + root + '/debug.htm');
  await page.waitForTimeout(1500);
  const cdp = await page.context().newCDPSession(page);
  const js = async (e) => { const r = await cdp.send('Runtime.evaluate', { expression: e, returnByValue: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 1500)); return r.result.value; };
  await js(PAGE);
  for (const job of jobs) {
    const name = `${out}/ep_${job.seed}`;
    if (fs.existsSync(name + '.json')) continue;
    const fd = fs.openSync(name + '.u8.part', 'w');
    let [rec0, b] = await js(`start(${job.seed}, ${job.start_level}, ${JSON.stringify(job.player)}, ${JSON.stringify(job.params)})`);
    fs.writeSync(fd, Buffer.from(b, 'base64'));
    const recs = [rec0];
    while (true) {
      const [rec, b2] = await js(`run(100, ${job.k})`);
      fs.writeSync(fd, Buffer.from(b2, 'base64'));
      recs.push(...rec);
      if (rec.length < 100 || recs.length > job.max_frames) break;
    }
    fs.closeSync(fd);
    fs.renameSync(name + '.u8.part', name + '.u8');
    fs.writeFileSync(name + '.json.part', JSON.stringify({ job, records: recs }));   // atomic: the packer reads .json
    fs.renameSync(name + '.json.part', name + '.json');
    process.stdout.write(`${job.seed} ${recs.length}\n`);
  }
  await browser.close();
})();
