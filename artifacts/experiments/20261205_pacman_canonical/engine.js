// Read the original collector's setup and replay recorded commands in its pinned engine.
const fs = require('fs');
const { chromium } = require(process.env.PACMAN_TOOLS + '/node_modules/playwright-core');
const [game, worker, tape, output] = process.argv.slice(2);
const source = fs.readFileSync(worker, 'utf8');
const start = source.indexOf('const PAGE = `') + 'const PAGE = `'.length;
const end = source.indexOf('`;\n', start);
if (start <= 0 || end <= start) throw new Error('Collector setup not found');
const setup = source.slice(start, end);

(async function () {
  const browser = await chromium.launch({
    executablePath: '/usr/bin/chromium',
    args: ['--disable-gpu', '--allow-file-access-from-files'],
  });
  const page = await browser.newPage({ viewport: { width: 300, height: 364 }});
  await page.addInitScript({ content: `(function(){ var s = 1;
    Math.random = function() { s = s + 0x6D2B79F5 | 0; var t = Math.imul(s ^ s >>> 15, 1 | s);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    window.__seed = function(v) { s = v; }; })();` });
  await page.goto('file://' + game + '/debug.htm');
  await page.waitForTimeout(1500);
  const cdp = await page.context().newCDPSession(page);
  async function run(expression) {
    const answer = await cdp.send('Runtime.evaluate', { expression, returnByValue: true });
    if (answer.exceptionDetails) throw new Error(JSON.stringify(answer.exceptionDetails).slice(0, 2000));
    return answer.result.value;
  }
  await run(setup);
  await run(`window.exactBranch = function(job,prefix,actions,capture) {
    start(job.seed,job.start_level,job.player,job.params);
    function read() {
      return [pacman.pixel.x+32,pacman.pixel.y,getScore(),extraLives,level,stateCode()];
    }
    function update(a) {
      for (let i=0;i<job.k;i++) {
        pacman.inputDirEnum=a>0?a-1:undefined;
        state.update();
      }
      renderer.beginFrame(); state.draw();
      if (hud.isValidState()) renderer.renderFunc(hud.draw);
      renderer.endFrame();
    }
    for (const a of prefix) update(a);
    const anchor=read(), states=[];
    const pixels=capture?new Uint8Array(actions.length*224*288*3):null;
    for (let t=0;t<actions.length;t++) {
      update(actions[t]); states.push(read());
      if (pixels) {
        const source=canvas.getContext('2d').getImageData(33,33,224,288).data;
        for (let p=0,q=t*224*288*3;p<source.length;p+=4) {
          pixels[q++]=source[p]; pixels[q++]=source[p+1]; pixels[q++]=source[p+2];
        }
      }
    }
    if (!pixels) return {anchor,states};
    let view='';
    for (let i=0;i<pixels.length;i+=32768) view+=String.fromCharCode.apply(null,pixels.subarray(i,i+32768));
    return {anchor,states,frames:btoa(view)};
  }; 1`);
  try {
    const jobs = JSON.parse(fs.readFileSync(tape,'utf8'));
    const capture=process.env.PACMAN_CAPTURE_DIR;
    if (capture) fs.mkdirSync(capture,{recursive:true});
    for (const job of jobs) {
      const values = {};
      for (const [name, actions] of Object.entries(job.actions)) {
        const result=await run(`exactBranch(${JSON.stringify(job.job)},${JSON.stringify(job.prefix)},${JSON.stringify(actions)},${!!capture})`);
        if (capture) {
          if (!/^pacman-\d+$/.test(job.key) || !/^(?:[0-4]|recorded)$/.test(name)) throw new Error('Invalid capture filename');
          fs.writeFileSync(`${capture}/${job.key}_${job.frame}_${name}.rgb`,Buffer.from(result.frames,'base64'));
          delete result.frames;
        }
        values[name]=result;
      }
      fs.appendFileSync(output,JSON.stringify({key:job.key,frame:job.frame,values})+'\n');
    }
  } finally {
    await browser.close();
  }
})().catch(err => { process.stderr.write(String(err.stack || err)+'\n'); process.exit(1); });
