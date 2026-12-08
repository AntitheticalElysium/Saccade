// Exact replay of the existing collector, without pixel capture.
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const { chromium } = require(process.env.PACMAN_TOOLS + '/node_modules/playwright-core');
const [game, collectorPath, input, output, worker, workers, limit] = process.argv.slice(2);
const prefixOnly = process.env.CENSUS_MODE === 'prefix';
const source = fs.readFileSync(collectorPath, 'utf8');
const mark = 'const PAGE = `';
const from = source.indexOf(mark) + mark.length;
const to = source.indexOf('`;\n', from);
if (from < mark.length || to < from) throw new Error('Missing collector setup');

const code = `
let currentTrace = null;
let tick = null;
const geometry = [[0,0],[0,-1],[-1,0],[0,1],[1,0]];
const names = ['blinky','pinky','inky','clyde'];
const states = ['chase','scatter'];
const add = (row, name, n=1) => row[name] = (row[name]||0)+n;
const fire = (name, n=1) => { if (tick) add(tick,name,n); };
const saveScore = addScore;
addScore = function(n) {
    const oldLives = extraLives;
    saveScore(n);
    if (!tick) return;
    if (extraLives > oldLives) fire('extra_life', extraLives-oldLives);
    fire('score_atom_'+n);
    if (n===10) fire('pellet');
    else if (n===50) fire('energizer_eaten');
};
const oldGhostEaten=Ghost.prototype.onEaten;
Ghost.prototype.onEaten=function() {
    fire('ghost_eaten');
    fire('ghost_eaten_'+names[ghosts.indexOf(this)]);
    return oldGhostEaten.apply(this,arguments);
};
const origFruit=BaseFruit.prototype.testCollide;
BaseFruit.prototype.testCollide=function() {
    if(this.isPresent()&&this.isCollide()) {
        fire('fruit_eaten');
        fire('fruit_eaten_'+this.getCurrentFruit().name);
    }
    return origFruit.apply(this,arguments);
};
const origSpawn=PacFruit.prototype.initiate;
PacFruit.prototype.initiate=function() {
    const out=origSpawn.apply(this,arguments);
    fire('fruit_spawn');
    fire('fruit_spawn_'+this.getCurrentFruit().name);
    return out;
};
const origPoints=energizer.addPoints;
energizer.addPoints=function() {
    fire('ghost_chain_'+(this.getPoints()*2));
    return origPoints.apply(this,arguments);
};
const origSwitch=switchState;
switchState=function(next,...args) {
    for (const [obj,name] of [[playState,'play_enter'],[readyRestartState,'ready_restart'],[readyNewState,'ready_new_level'],
      [deadState,'death'],[finishState,'maze_clear'],[overState,'game_over'],[homeState,'menu']])
      if(next===obj) fire(name);
    return origSwitch(next,...args);
};
const originalCollide=playState.isPacmanCollide;
playState.isPacmanCollide=function() {
    const hit=ghosts.findIndex(g=>g.mode===GHOST_OUTSIDE&&g.tile.x===pacman.tile.x&&g.tile.y===pacman.tile.y);
    const out=originalCollide.apply(this,arguments);
    if(hit>=0&&state===deadState) fire('death_by_'+names[hit]);
    return out;
};
const actual=()=>[getScore(),extraLives,level,stateCode()];
const notSame=(a,b)=>a.some((v,i)=>v!==b[i]);
const compare=(job,i,expected)=> {
    const a=actual();
    if (notSame(a,expected)) throw Error(job+' frame '+i+' got '+a+' expected '+expected);
};
const truth=(job,t)=>[job.score[t],job.lives[t],job.level[t],job.phase[t]];
const occupied=(t)=>((t%28)+28)%28;
const match=(a,b)=>Math.abs(a-b)===2;
const turn=(a,b)=>(Math.abs(a-b)%2)===1;
const prior=(a,b)=>a===b?'forward':b===0?'release':match(a,b)?'reverse':'perpendicular';
const allowed=(x,y,k)=>map.isFloorTile(occupied(x+geometry[k][0]),y+geometry[k][1]);
const snapped=()=>({px:pacman.pixel.x, py:pacman.pixel.y, x:occupied(pacman.tile.x), y:pacman.tile.y,
    head:pacman.dirEnum+1, phase:stateCode(), score:getScore(), level,
    frightened:energizer.isActive(), flash:energizer.isActive()&&energizer.isFlash(),
    fruit:fruit.isPresent(), score_fruit:fruit.isScorePresent(), points:energizer.showingPoints(),
    ghost:ghosts.map(g=>[g.mode,g.scared]), chase:ghostCommander.getCommand()});
const drive=(cmd)=>{pacman.inputDirEnum=cmd>0?cmd-1:undefined;state.update();};
function play(cmd,k,counts,seen,previous=-1) {
    if(!counts) { for(let j=0;j<k;j++) drive(cmd); return; }
    const b=snapped();
    const ex={};
    tick=ex;
    const initialFruit=b.fruit;
    for(let j=0;j<k;j++) {
        const old=snapped();
        const oldFruitName=old.fruit?fruit.getCurrentFruit().name:null;
        const raw=x=>x===0?'ended':x===1?'eaten':x===2?'going_home':x===3?'entering_home':x===4?'pacing_home':'leaving_home';
        const fruitCount=ex.fruit_eaten||0;
        drive(cmd);
        const now=snapped();
        if(old.phase===0&&now.phase===0) {
            if(old.head!==now.head) {
                fire(turn(old.head,now.head)?'right_angle_tick':'reversal_tick');
            }
            if(Math.abs(now.px-old.px)>100) fire('player_tunnel_wrap');
        }
        if(old.frightened&&!now.frightened) fire('fright_end');
        if(!old.frightened&&now.frightened) fire('fright_start');
        if(!old.flash&&now.flash) fire('fright_flash_start');
        if(old.chase!==now.chase&&now.phase===0) fire('ghost_command_'+states[now.chase]);
        if(old.fruit&&!now.fruit&&(ex.fruit_eaten||0)===fruitCount) {
            const kind=old.phase===0&&now.phase===0?'fruit_timeout':'fruit_removed_by_phase';
            fire(kind);
            fire(kind+'_'+oldFruitName);
        }
        for(let g=0;g<4;g++) {
            const [from,s1]=old.ghost[g], [to,s2]=now.ghost[g];
            if(from!==to) {
                const target=to===0?'outside':raw(to);
                fire('ghost_mode_'+names[g]+'_'+target);
                if(to===0&&old.phase===0&&now.phase===0) fire('ghost_release_'+names[g]);
            }
            if(s1!==s2) fire('ghost_'+(s2?'scared_':'unscared_')+names[g]);
        }
    }
    tick=null;
    const n=snapped();
    for(const [name,amount] of Object.entries(ex)) {
        add(counts,name,amount);
        add(seen,name);
    }
    add(counts,'observation');
    add(counts,'frame_phase_'+n.phase);
    add(counts,'frame_level_'+n.level);
    add(counts,'phase_'+b.phase+'_to_'+n.phase);
    add(counts,'reward_'+(n.score-b.score));
    add(counts,'command_all_'+cmd);
    if(n.frightened) add(counts,'fright_frames');
    if(n.flash) add(counts,'flash_frames');
    if(n.fruit) add(counts,'fruit_visible_frames');
    if(n.score_fruit) add(counts,'fruit_score_frames');
    if(n.points) add(counts,'ghost_score_frames');
    if(n.phase===0) add(counts,'play_command_'+states[n.chase]+'_frames');
    for(let g=0;g<4;g++) add(counts,'ghost_frame_'+names[g]+'_'+n.ghost[g][0]);
    if(b.phase!==0||n.phase!==0) return;
    add(counts,'active');
    add(counts,'command_active_'+cmd);
    const kind=prior(b.head,cmd);
    add(counts,'active_request_'+kind);
    add(counts,'request_'+kind+'_outcome_'+(n.head===b.head?'forward':turn(b.head,n.head)?'turn':'reverse'));
    if(kind==='perpendicular'||kind==='reverse') {
        if(n.head===cmd) add(counts,'request_'+kind+'_executed');
        if(n.head!==cmd) add(counts,'request_'+kind+'_unfulfilled');
    }
    if(b.head!==n.head) {
        const type=turn(b.head,n.head)?'right_angle':'reversal';
        add(counts,type+'_frame');
        const input=cmd!==n.head?(cmd===0?'release':'other_key'):(cmd===previous?'held_key':'new_key');
        add(counts,type+'_with_'+input);
    }
    if(b.px===n.px&&b.py===n.py) add(counts,'stationary_active');
    const possible=[1,2,3,4].filter(key=>allowed(b.x,b.y,key));
    const choices=possible.filter(key=>turn(b.head,key));
    if(possible.includes(b.head)&&choices.length) {
        add(counts,'at_open_junction');
        add(counts,'at_open_request_'+kind);
        if(n.head!==b.head&&turn(b.head,n.head)) add(counts,'open_junction_right_angle');
        if(cmd!==b.head&&cmd!==0&&choices.includes(cmd)) {
            add(counts,'open_junction_legal_turn_requested');
            if(n.head===cmd) add(counts,'open_junction_legal_turn_executed');
        }
        for(const c of choices) {
            const geo='J:'+b.x+','+b.y+','+b.head+','+c;
            add(counts,geo+':seen');
            if(cmd===c) add(counts,geo+':request');
            if(cmd===c&&n.head===c) add(counts,geo+':turned');
            if(n.head===b.head) add(counts,geo+':straight');
        }
    }
    add(counts,'T:'+n.x+','+n.y);
}
function begin(job) {
    start(job.seed,job.start_level,job.player,job.params);
    if(job.player==='autoplay') throw Error('Autoplay needs the real policy driver');
}
window.censusOne = function(row,prefixOnly) {
    const job=row.job, k=job.k;
    begin(job);
    if(row.arms) {
        if(prefixOnly) {
            const start=row.actions.length-47;
            for(const c of row.actions.slice(0,start)) play(c,k,null,null);
            const counts={},seen={};
            for(const c of row.actions.slice(start)) play(c,k,counts,seen);
            compare(row.key,row.fork,[row.score,row.lives,row.level,row.phase]);
            return {key:row.key,fork:row.fork,split:'prefix',player:job.player,c:counts,s:seen};
        }
        const arms=[];
        for(const a of row.arms) {
            begin(job);
            for(const c of row.actions) play(c,k,null,null);
            compare(a.key,0,[row.score,row.lives,row.level,row.phase]);
            const counts={}, seen={};
            for(let i=0;i<a.actions.length;i++) {
                play(a.actions[i],k,counts,seen);
                compare(a.key,i+1,truth(a,i));
            }
            arms.push({key:a.key,arm:a.arm,c:counts,s:seen});
        }
        return {key:row.key,split:row.split,player:job.player,start:job.start_level,fork:row.fork,arms};
    }
    compare(row.key,0,truth(row,0));
    const counts={},seen={};
    let last=-1;
    for(let i=0;i<row.actions.length;i++) {
        play(row.actions[i],k,counts,seen,last);
        if(row.actions[i]!==last) add(counts,'key_runs_'+row.actions[i]);
        last=row.actions[i];
        compare(row.key,i+1,truth(row,i+1));
    }
    add(counts,row.term?'terminal_episode':row.truncate?'truncated_episode':'other_episode');
    return {key:row.key,split:row.split,player:job.player,start:job.start_level,c:counts,s:seen};
}; 1
`;

async function main() {
    const existing = new Set(fs.existsSync(output)?fs.readFileSync(output,'utf8').trim().split('\n').filter(Boolean).map(x=>{
        const r=JSON.parse(x);return r.key+':'+(r.fork||0);
    }):[]);
    const browser = await chromium.launch({executablePath:'/usr/bin/chromium',args:['--disable-gpu','--allow-file-access-from-files']});
    try {
        const page = await browser.newPage({viewport:{width:300,height:364}});
        await page.addInitScript(()=>{
            let seed=1;
            window.__seed=v=>{seed=v;};
            Math.random=()=>{
                seed=seed+0x6D2B79F5|0;
                let n=Math.imul(seed^seed>>>15,1|seed);
                n=n+Math.imul(n^n>>>7,61|n)^n;
                return ((n^n>>>14)>>>0)/4294967296;
            };
        });
        await page.goto('file://'+game+'/debug.htm');
        const cdp=await page.context().newCDPSession(page);
        const evalPage=async(expression)=>{
            const r=await cdp.send('Runtime.evaluate',{expression,returnByValue:true});
            if(r.exceptionDetails) throw Error(r.exceptionDetails.exception.description);
            return r.result.value;
        };
        await evalPage(source.slice(from,to));
        await evalPage(code);
        let i=0,n=0;
        for await(const line of readline.createInterface({input:fs.createReadStream(input),crlfDelay:Infinity})) {
            if(i++%Number(workers)!==Number(worker)) continue;
            const row=JSON.parse(line);
            if(existing.has(row.key+':'+(row.fork||0))) continue;
            try {
                const result=await evalPage('censusOne('+line+','+prefixOnly+')');
                fs.appendFileSync(output,JSON.stringify(result)+'\n');
            } catch(error) {
                fs.appendFileSync(output+'.fail',JSON.stringify({key:row.key,fork:row.fork,why:error.message})+'\n');
                if(limit) throw error;
            }
            if(++n%25===0) console.log('processed',n);
            if(limit&&n>=Number(limit)) break;
        }
        console.log('done',n);
    } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
