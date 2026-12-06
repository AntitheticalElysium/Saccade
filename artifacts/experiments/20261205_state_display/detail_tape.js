// Read labels from the pinned collector's factual replay. Only telemetry leaves the browser.
const fs = require('node:fs');
const { chromium } = require(process.env.PACMAN_TOOLS + '/node_modules/playwright-core');
const [game, worker, jobs, out] = process.argv.slice(2);
const collector = fs.readFileSync(worker, 'utf8');
const open = 'const PAGE = `';
const start = collector.indexOf(open);
const end = collector.indexOf('`;\n', start + open.length);
if (start < 0 || end < 0) throw new Error('Collector setup is missing');

async function collect() {
  const browser = await chromium.launch({executablePath: '/usr/bin/chromium', args: ['--disable-gpu', '--allow-file-access-from-files']});
  try {
    const page = await browser.newPage({viewport: {width: 300, height: 364}});
    await page.addInitScript(() => {
      let seed = 1;
      window.__seed = value => { seed = value; };
      Math.random = () => {
        seed = seed + 0x6D2B79F5 | 0;
        let n = Math.imul(seed ^ seed >>> 15, 1 | seed);
        n = n + Math.imul(n ^ n >>> 7, 61 | n) ^ n;
        return ((n ^ n >>> 14) >>> 0) / 4294967296;
      };
    });
    await page.goto('file://' + game + '/debug.htm');
    const cdp = await page.context().newCDPSession(page);
    async function evaluate(expression) {
      const result = await cdp.send('Runtime.evaluate', {expression, returnByValue: true});
      if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 1000));
      return result.result.value;
    }
    await evaluate(collector.slice(start + open.length, end));
    await evaluate(`window.readDetail = function(job, length, witness) {
      start(job.seed, job.start_level, job.player, job.params);
      const values = [], hashes = {};
      const record = function(action) {
        const p = stateCode();
        const bonus = (p === 0 && fruit.isPresent()) ? [fruit.pixel.x + 32, fruit.pixel.y] : [-1, -1];
        values.push([action, getScore(), extraLives, level, p, p === 0 ? pacman.dirEnum + 1 : 0, ...bonus]);
      };
      record(0);
      const requested = new Set(witness);
      for (let t = 1; t < length; t++) {
        const a = P.choose();
        for (let k = 0; k < job.k; k++) {
          if (a === -2) pacman.ai = true;
          else pacman.inputDirEnum = a >= 0 ? a : undefined;
          state.update();
        }
        const applied = a === -2 ? (pacman.nextDirEnum === undefined ? -1 : pacman.nextDirEnum) : a;
        record(applied + 1);
        if (requested.has(t)) {
          renderer.beginFrame(); state.draw();
          if (hud.isValidState()) renderer.renderFunc(hud.draw);
          renderer.endFrame();
          const rgba = canvas.getContext('2d').getImageData(33, 57, 224, 248).data;
          let hash = 2166136261;
          for (let i = 0; i < rgba.length; i++) if (i % 4 !== 3) hash = Math.imul(hash ^ rgba[i], 16777619);
          hashes[t] = hash >>> 0;
        }
      }
      return {values, hashes};
    }; 1`);
    for (const row of JSON.parse(fs.readFileSync(jobs, 'utf8'))) {
      const data = await evaluate(`readDetail(${JSON.stringify(row.job)}, ${row.length}, ${JSON.stringify(row.witness)})`);
      fs.appendFileSync(out, JSON.stringify({key: row.key, ...data}) + '\n');
    }
  } finally {
    await browser.close();
  }
}

collect().catch(error => { console.error(error); process.exitCode = 1; });
