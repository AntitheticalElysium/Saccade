// Throughput of the arcade remake headless at native resolution (scale 1): game updates per frame `every`, frames read
// back raw (getImageData, batched, base64) and decoded in node. node bench.js ROOT MODE FRAMES EVERY BATCH
const { chromium } = require(process.env.TOOLS + '/node_modules/playwright-core');
(async () => {
  const [root, mode, frames, every, batch] = process.argv.slice(2).map((x, i) => i ? +x : x);
  const browser = await chromium.launch({ executablePath: '/usr/bin/chromium', args: ['--disable-gpu', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width: 224, height: 288 } });
  await page.goto('file://' + root + '/debug.htm');
  await page.waitForTimeout(1500);
  const cdp = await page.context().newCDPSession(page);
  const js = async (e) => { const r = await cdp.send('Runtime.evaluate', { expression: e, returnByValue: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 1500)); return r.result.value; };
  await js(`executive.stop(); gameMode = ${mode}; switchState(newGameState);
    window.grab = function(n, every) { var w = canvas.width, h = canvas.height, out = new Uint8Array(n * w * h * 3), c = canvas.getContext('2d');
      for (var f = 0; f < n; f++) { for (var i = 0; i < every; i++) { pacman.ai = true; state.update(); }
        renderer.beginFrame(); state.draw(); if (hud.isValidState()) renderer.renderFunc(hud.draw); renderer.endFrame();
        var d = c.getImageData(0, 0, w, h).data; for (var p = 0, q = f * w * h * 3; p < d.length; p += 4) { out[q++] = d[p]; out[q++] = d[p+1]; out[q++] = d[p+2]; } }
      var s = ''; for (var i = 0; i < out.length; i += 32768) s += String.fromCharCode.apply(null, out.subarray(i, i + 32768));
      return [w, h, btoa(s)]; }; 1`);
  const t0 = Date.now(); let bytes = 0, size;
  for (let f = 0; f < frames; f += batch) { const [w, h, b] = await js(`grab(${batch}, ${every})`); bytes += Buffer.from(b, 'base64').length; size = [w, h]; }
  const s = (Date.now() - t0) / 1000;
  console.log(JSON.stringify({ frames, every, size, seconds: s, frames_per_s: Math.round(frames / s), game_updates_per_s: Math.round(frames * every / s), mb: Math.round(bytes / 1e6) }));
  await browser.close();
})();
