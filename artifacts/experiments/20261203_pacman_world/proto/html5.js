// Shaun Williams' arcade remake headless: step state.update() deterministically, draw, read the canvas back. The game
// defines a global `Map`, which breaks Playwright's own page helper, so everything goes through raw CDP Runtime.evaluate.
// node html5.js ROOT OUTDIR MODE(0 pac,1 mspac,2 cookie,3 otto) FRAMES EVERY SCALE
const { chromium } = require(process.env.TOOLS + '/node_modules/playwright-core');
const fs = require('fs');
(async () => {
  const [root, out, mode, frames, every, scale] = process.argv.slice(2);
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ executablePath: '/usr/bin/chromium', args: ['--disable-gpu', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width: 224 * +scale, height: 288 * +scale } });
  await page.goto('file://' + root + '/debug.htm');
  await page.waitForTimeout(1500);
  const cdp = await page.context().newCDPSession(page);
  const js = async (expression) => {
    const r = await cdp.send('Runtime.evaluate', { expression, returnByValue: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 2000));
    return r.result.value;
  };
  await js(`executive.stop(); gameMode = ${+mode}; switchState(newGameState); 1`);
  const t0 = Date.now();
  for (let f = 0; f < +frames; f++) {
    const url = await js(`(function(){ for (var i = 0; i < ${+every}; i++) { pacman.ai = true; state.update(); }
      renderer.beginFrame(); state.draw(); if (hud.isValidState()) renderer.renderFunc(hud.draw); renderer.endFrame();
      return canvas.toDataURL('image/png'); })()`);
    fs.writeFileSync(`${out}/f${String(f).padStart(4, '0')}.png`, Buffer.from(url.split(',')[1], 'base64'));
  }
  console.log(JSON.stringify({ frames: +frames, updates: +frames * +every, seconds: (Date.now() - t0) / 1000 }));
  await browser.close();
})();
