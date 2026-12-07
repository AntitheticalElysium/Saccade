// Draws a dreamed Pac-Man state with the corpus's own renderer: Shaun Williams' remake (masonicGIT/pacman, GPL-3),
// pinned in artifacts/pacman_v2/manifest.json, loaded exactly as the collector loads it (generator/worker.js: debug.htm,
// headless Chromium, scale 1, the 224 x 288 screen at (33, 33)). No game logic runs: the executive is stopped and
// state.update() is never called. Each stdin line is JSON: {"start": [level, high score]} once, then one state per
// dreamed frame (remake.py); each answer is the screen as base64 RGB on one stdout line.
const { chromium } = require(process.env.PACMAN_TOOLS + '/node_modules/playwright-core');
const readline = require('readline');

const PAGE = `
executive.stop();
(function() {
  var SITES = [], PHASE = [playState, readyState, deadState, finishState, overState, playState];
  var pixels = function() {
    var d = canvas.getContext('2d').getImageData(33, 33, 224, 288).data, s = '';
    var rgb = new Uint8Array(224 * 288 * 3);
    for (var p = 0, q = 0; p < d.length; p += 4) { rgb[q++] = d[p]; rgb[q++] = d[p + 1]; rgb[q++] = d[p + 2]; }
    for (var i = 0; i < rgb.length; i += 32768) s += String.fromCharCode.apply(null, rgb.subarray(i, i + 32768));
    return btoa(s); };
  // drawActors' order (states.js), with a player or ghost the dream doesn't show left out
  var withAlpha = function(alpha, draw) {
    if (alpha === undefined || alpha === 1) { draw(); return; }
    renderer.renderFunc(function(ctx) {
      var old = ctx.globalAlpha;
      try { ctx.globalAlpha *= alpha; draw(); }
      finally { ctx.globalAlpha = old; }
    });
  };
  var actors = function(s) {
    var i;
    var alpha = s.actor_alpha || [];
    var player = function() { if (s.pac) withAlpha(alpha[0], function() { renderer.drawPlayer(); }); };
    var ghost = function(j) {
      if (ghosts[j].mode == GHOST_OUTSIDE)
        withAlpha(ghosts[j].scared ? 1 : alpha[j+1], function() { renderer.drawGhost(ghosts[j]); });
    };
    if (s.frightened.length) {
      for (i = 0; i < 4; i++) ghost(i);
      player();
    } else {
      player();
      for (i = 3; i >= 0; i--) ghost(i);
    } };
  var play = function(s) {                                          // playState.draw
    renderer.blitMap(); renderer.drawScore(); renderer.beginMapClip(); renderer.drawFruit(); actors(s);
    renderer.endMapClip(); };
  var DRAW = [play,
    function(s) { renderer.blitMap(); renderer.drawScore(); actors(s); renderer.drawReadyMessage(); },   // readyState
    function(s) {                                                   // deadState's script, s.t updates after the death
      renderer.blitMap(); renderer.drawScore(); renderer.beginMapClip();
      if (s.t < 60) { renderer.drawFruit(); actors(s); }
      else if (s.t < 120) renderer.drawPlayer();
      else renderer.drawDyingPlayer(Math.min(1, (s.t - 120) / 75));
      renderer.endMapClip(); },
    function(s) {                                                   // finishState's script: the maze flashes from 120
      if (s.t < 120) return play(s);
      renderer.blitMap(); renderer.drawScore(); renderer.beginMapClip(); renderer.drawPlayer(); renderer.endMapClip(); },
    function(s) { renderer.blitMap(); renderer.drawScore(); renderer.drawMessage("GAME  OVER", "#F00", 9, 20); },
    play];
  window.dreamStart = function(startLevel, high) {                  // the map, fruit and HUD as a new game sets them
    gameMode = GAME_PACMAN; practiceMode = false; turboMode = false;
    newGameState.setStartLevel(startLevel); switchState(newGameState);
    setHighScore(high);
    SITES = [];                                                     // the judge's order: dots row by row, then energizers
    ['.', 'o'].forEach(function(c) { for (var i = 0; i < map.tiles.length; i++) if (map.tiles[i] == c) SITES.push(i); });
    energizer.isFlash = function() { return false; };
    energizer.showingPoints = function() { return false; };
    fruit.isScorePresent = function() { return false; };
    return [SITES.length, level, map.tiles];
  };
  window.dreamDraw = function(s) {
    var i, g, p, redraw = false;
    if (s.level != level) { level = s.level; fruit.onNewLevel(); redraw = true; }
    if (s.lives != extraLives) { extraLives = s.lives; redraw = true; }
    for (i = 0; i < SITES.length; i++) {
      var c = s.pellets.charAt(i) == '1' ? map.tiles[SITES[i]] : ' ';
      if (map.currentTiles[SITES[i]] != c) { map.currentTiles[SITES[i]] = c; redraw = true; }
    }
    state = PHASE[s.phase];
    var flash = s.phase == 3 && s.t >= 120 && Math.floor((s.t - 120) / 12) % 2 == 0;
    if (flash != renderer.flashLevel) { renderer.flashLevel = flash; redraw = true; }
    if (redraw) renderer.drawMap();
    setScore(s.score); setHighScore(s.high);
    if (s.pac) { pacman.pixel.x = s.pac[0]; pacman.pixel.y = s.pac[1]; }
    pacman.dirEnum = s.dir; pacman.steps = s.steps;
    for (i = 0; i < 4; i++) {
      g = ghosts[i]; p = s.ghosts[i];
      g.scared = false; g.frames = s.frames; g.mode = p ? GHOST_OUTSIDE : GHOST_EATEN;
      if (p) { g.pixel.x = p[0]; g.pixel.y = p[1]; g.dirEnum = g.faceDirEnum = p[2]; }
    }
    var scared = s.frightened.slice();                              // no identity: the free slots, Blinky's last
    [1, 2, 3, 0].forEach(function(j) {
      g = ghosts[j];
      if (g.mode != GHOST_EATEN || !scared.length) return;
      p = scared.shift(); g.mode = GHOST_OUTSIDE; g.scared = true;
      g.pixel.x = p[0]; g.pixel.y = p[1]; g.dirEnum = g.faceDirEnum = p[2]; });
    energizer.isActive = function() { return s.frightened.length > 0; };
    fruit.isPresent = function() { return !!s.fruit; };
    if (s.fruit) { fruit.pixel.x = s.fruit[0]; fruit.pixel.y = s.fruit[1]; }
    renderer.beginFrame(); DRAW[s.phase](s); if (hud.isValidState()) renderer.renderFunc(hud.draw); renderer.endFrame();
    return pixels();
  };
})();
1`;

(async () => {
  const browser = await chromium.launch({ executablePath: '/usr/bin/chromium', args: ['--disable-gpu', '--allow-file-access-from-files'] });
  try {
    const page = await browser.newPage({ viewport: { width: 300, height: 364 } });   // the collector's: scale 1
    await page.goto('file://' + process.env.PACMAN_GAME + '/debug.htm');
    await page.waitForTimeout(1500);
    const cdp = await page.context().newCDPSession(page);           // raw CDP: the game's global Map breaks page.evaluate
    await cdp.send('Runtime.evaluate', { expression: 'document.fonts.ready.then(() => 1)', awaitPromise: true });
    const js = async (e) => { const r = await cdp.send('Runtime.evaluate', { expression: e, returnByValue: true });
      if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 1500)); return r.result.value; };
    await js(PAGE);
    for await (const line of readline.createInterface({ input: process.stdin })) {
      const msg = JSON.parse(line);
      const out = msg.start ? await js(`dreamStart(${msg.start[0]}, ${msg.start[1]})`) : await js(`dreamDraw(${line})`);
      process.stdout.write((typeof out === 'string' ? out : JSON.stringify(out)) + '\n');
    }
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
