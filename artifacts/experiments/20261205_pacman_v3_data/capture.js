// Replay the pinned collector. Only corpus telemetry and verified, lossless training frames are written.
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require(process.env.PACMAN_TOOLS + '/node_modules/playwright-core');
const [game, collectorPath, jobPath, out, limit] = process.argv.slice(2);
const source = fs.readFileSync(collectorPath, 'utf8');
const mark = 'const PAGE = `';
const from = source.indexOf(mark);
const to = source.indexOf('`;\n', from + mark.length);
if (from < 0 || to < 0) throw Error('Original collector setup is missing');

function same(x, y) { return JSON.stringify(x) === JSON.stringify(y); }
const dx = (a, b) => ((a - b + 112) % 224 + 224) % 224 - 112;
const dist = (a, b) => Math.hypot(dx(a[0], b[0]), a[1] - b[1]);
const step = (a, b) => [dx(a[0], b[0]), a[1] - b[1]];
const directions = [[0, 0], [0, -1], [-1, 0], [0, 1], [1, 0]];
const cosine = (a, b) => (a[0] * b[0] + a[1] * b[1]) / Math.max(1e-8, Math.hypot(...a) * Math.hypot(...b));

async function main() {
  fs.mkdirSync(out, {recursive: true});
  const index = path.join(out, 'index.jsonl');
  const old = fs.existsSync(index) ? fs.readFileSync(index,'utf8').trim().split('\n').filter(Boolean).map(JSON.parse) : [];
  const finished = new Set(old.map(x => `${x.key}_${x.frame}`));
  const acceptedGames = new Set(old.filter(x => x.ok && x.split === 'dev').map(x => x.key));
  let accepted = old.filter(x => x.ok).length;
  const browser = await chromium.launch({executablePath: '/usr/bin/chromium', args:['--disable-gpu','--allow-file-access-from-files']});
  try {
    const page = await browser.newPage({viewport:{width:300,height:364}});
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
    async function run(expression) {
      const reply = await cdp.send('Runtime.evaluate', {expression, awaitPromise:true, returnByValue:true});
      if (reply.exceptionDetails) throw Error(JSON.stringify(reply.exceptionDetails).slice(0, 1400));
      return reply.result.value;
    }
    await run(source.slice(from + mark.length, to));
    await run(`window.v3Branch = async function(task, keys, capture, verify) {
      start(task.job.seed, task.job.start_level, task.job.player, task.job.params);
      const stateRow = () => [pacman.pixel.x + 32, pacman.pixel.y, getScore(), extraLives, level, stateCode(), pacman.dirEnum + 1];
      const advance = (k) => {
        for (let i = 0; i < task.job.k; i++) {
          pacman.inputDirEnum = k > 0 ? k - 1 : undefined;
          state.update();
        }
      };
      const paint = () => {
        renderer.beginFrame(); state.draw();
        if (hud.isValidState()) renderer.renderFunc(hud.draw);
        renderer.endFrame();
      };
      const canvas2d = canvas.getContext('2d');
      const hash = () => {
        paint();
        const a = canvas2d.getImageData(33,57,224,248).data;
        let h = 2166136261;
        for (let i = 0; i < a.length; i++) if (i % 4 !== 3) h = Math.imul(h ^ a[i], 16777619);
        return h >>> 0;
      };
      let before = stateRow();
      for (const key of task.prefix) { before = stateRow(); advance(key); }
      const anchor = stateRow();
      const anchorHash = verify ? hash() : null;
      const states = [], frames = [];
      for (let t = 0; t < keys.length; t++) {
        if (state === overState) break;
        advance(keys[t]); states.push(stateRow());
        if (capture) {
          paint();
          const rgba = canvas2d.getImageData(33,33,224,288).data;
          const rgb = new Uint8Array(224 * 288 * 3);
          for (let i = 0, j = 0; j < rgb.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i+1]; rgb[j++] = rgba[i+2]; }
          const packed = new Uint8Array(await new Response(new Blob([rgb]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());
          let str = '';
          for (let i = 0; i < packed.length; i += 8192) str += String.fromCharCode.apply(null, packed.subarray(i,i+8192));
          frames.push(btoa(str));
        }
      }
      return {anchor, anchorHash, before, states, frames};
    }; 1`);
    for (const task of JSON.parse(fs.readFileSync(jobPath,'utf8'))) {
      if (accepted >= Number(limit)) break;
      const stem = `${task.key}_${task.frame}`;
      if (!/^pacman-\d+_\d+$/.test(stem)) throw Error('Invalid root ID');
      if (finished.has(stem) || (task.split === 'dev' && acceptedGames.has(task.key))) continue;
      const outRow = {key:task.key, frame:task.frame, split:task.split, pivot:task.pivot, ok:false};
      const invoke = (keys, pixels, verify) => run(`v3Branch(${JSON.stringify(task)},${JSON.stringify(keys)},${pixels},${verify})`);
      const recorded = await invoke(task.actions.recorded, false, true);
      const fact = [recorded.anchor, ...recorded.states];
      const compatible = fact.length === task.observed.length && fact.every((s,i) => same(s.slice(2,6), task.observed[i]) &&
        (task.positions[i][0] < 0 || dist(s,task.positions[i]) <= 3));
      if (!compatible || recorded.anchorHash !== task.anchor_hash) {
        outRow.reason = compatible ? 'factual_anchor_pixels' : 'factual_state';
      } else {
        const order = ['turn','straight', 'release', 'early','late'].filter(k => k in task.actions);
        const raw = {};
        for (const k of order) raw[k] = await invoke(task.actions[k], false, false);
        const p = task.pivot;
        const shared = Object.values(raw).every(x => x.states.length === task.actions.turn.length && same(x.anchor,recorded.anchor));
        if (!shared) {
          outRow.reason = 'branch_anchor_or_length';
        } else {
          const turn = raw.turn.states[p], straight = raw.straight.states[p];
          const prev = p ? raw.turn.states[p-1] : recorded.anchor;
          const old = directions[task.heading[0]], next = directions[task.heading[1]];
          const turnStep = step(turn,prev), straightStep = step(straight,prev);
          const within = p === 0 || same(raw.turn.states.slice(0,p),raw.straight.states.slice(0,p));
          const direction = cosine(turnStep,next) > .85 && cosine(straightStep,old) > .85;
          const strict = Math.abs(cosine(turnStep,old)) < .3;
          if (!(within && direction && prev[5] === 0 && straight[5] === 0 && turn[5] === 0 && dist(turn,straight) >= 4 &&
                turn[6] === task.heading[1] && straight[6] === task.heading[0] && (task.split !== 'dev' || strict))) {
            outRow.reason = 'pivot_contrast';
          } else {
            outRow.ok = true;
            outRow.heading = task.heading;
            outRow.geography = task.geography;
            outRow.strict = strict;
            outRow.separation = dist(turn,straight);
            outRow.recorded = fact;
            outRow.branches = {};
            for (const k of order) {
              const fresh = await invoke(task.actions[k], true, false);
              if (!same(fresh.states,raw[k].states) || !same(fresh.anchor,recorded.anchor)) throw Error(`Capture drift at ${stem} ${k}`);
              const pieces = fresh.frames.map(b64 => Buffer.from(b64,'base64'));
              const name = `${stem}_${k}.deflate`;
              const temp = path.join(out,name + '.part');
              fs.writeFileSync(temp,Buffer.concat(pieces));
              fs.renameSync(temp,path.join(out,name));
              outRow.branches[k] = {file:name,sizes:pieces.map(b => b.byteLength),states:fresh.states,keys:task.actions[k]};
            }
            accepted++;
            if (task.split === 'dev') acceptedGames.add(task.key);
          }
        }
      }
      fs.appendFileSync(index,JSON.stringify(outRow) + '\n');
      finished.add(stem);
      if (accepted % 20 === 0 && outRow.ok) console.log(`${accepted} roots captured, ${finished.size} checked`);
    }
    console.log(`${accepted} roots captured, ${finished.size} checked`);
  } finally {
    await browser.close();
  }
}

main().catch(e => { console.error(e); process.exitCode = 1; });
