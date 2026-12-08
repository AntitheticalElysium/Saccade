// Fresh telemetry-only pilots and verification of old partial episodes on the pinned engine.
const fs = require('node:fs');
const readline = require('node:readline');
const { chromium } = require(process.env.PACMAN_TOOLS + '/node_modules/playwright-core');
const [game,collector,census,input,output,worker,workers,mode] = process.argv.slice(2);
function extract(file, begin, end) {
    const src=fs.readFileSync(file,'utf8');
    const start=src.indexOf(begin);
    const stop=src.indexOf(end,start+begin.length);
    if(start<0||stop<0) throw new Error('Pinned source block absent: '+file);
    return src.slice(start+begin.length,stop);
}
const setup=extract(collector,'const PAGE = `','`;\n');
const audit=extract(census,'const code = `','`;\n\nasync function main');

const pageCode=`
function randomFor(seed) {
    let s=seed;
    return () => {
        s=s+0x6D2B79F5|0;
        let n=Math.imul(s^s>>>15,1|s);
        n=n+Math.imul(n^n>>>7,61|n)^n;
        return ((n^n>>>14)>>>0)/4294967296;
    };
}
function shortest(goal,safetyRadius) {
    const x=occupied(pacman.tile.x), y=pacman.tile.y;
    const visited=new Set([y*28+x]);
    const danger=ghosts.filter(g=>g.mode===GHOST_OUTSIDE&&!g.scared);
    const safe=(xx,yy)=>danger.every(g=>Math.abs(g.tile.y-yy)+Math.min(Math.abs(occupied(g.tile.x)-xx),28-Math.abs(occupied(g.tile.x)-xx))>safetyRadius);
    const queue=[[x,y,0,0]];
    for(let i=0;i<queue.length;i++) {
        const [cx,cy,key,dist]=queue[i];
        if(dist>0 && goal(cx,cy)) return key;
        if(dist>=20) continue;
        for(let a=1;a<=4;a++) {
            if(!allowed(cx,cy,a)) continue;
            const nx=occupied(cx+geometry[a][0]), ny=cy+geometry[a][1], id=ny*28+nx;
            if(visited.has(id)||safetyRadius>=0&&!safe(nx,ny)) continue;
            visited.add(id);
            queue.push([nx,ny,key||a,dist+1]);
        }
    }
    return null;
}
function policyFor(row) {
    const rng=randomFor(row.job.seed*11939+1009);
    let decisionTile='', cooldown=0, playAge=0, reign=0, exposure=0, noKey=0;
    return function choose() {
        if(state!==playState) {
            playAge=0; cooldown=0; noKey=0; decisionTile=''; exposure=0;
            return P.choose()+1;
        }
        playAge++; cooldown--;
        if(noKey>0) { noKey--; return 0; }
        const current=pacman.dirEnum+1,x=occupied(pacman.tile.x),y=pacman.tile.y,tile=x+','+y;
        const options=[1,2,3,4].filter(k=>allowed(x,y,k));
        const perpendicular=options.filter(k=>turn(k,current));
        const reverse=options.find(k=>match(k,current));
        if(row.policy==='maneuver') {
            // Keep steering through the maze. Commit once per visited junction, with occasional releases and reversals.
            if(tile!==decisionTile&&options.includes(current)&&perpendicular.length) {
                decisionTile=tile;
                cooldown=3;
                if(rng()<.74) return perpendicular[Math.floor(rng()*perpendicular.length)];
                return current;
            }
            if(cooldown<=0&&!pacman.stopped&&reverse&&rng()<.048) {
                cooldown=10;
                return reverse;
            }
            if(cooldown<=0&&rng()<.039) {
                noKey=1+Math.floor(rng()*4);cooldown=5;
                return 0;
            }
        }
        if(row.policy==='danger') {
            // Alternate ordinary play with genuine encounters. Keep the deaths and the ensuing restarts in the same trajectory.
            if(playAge===1) { reign++; exposure=35+Math.floor(rng()*75); }
            if(!energizer.isActive()&&playAge>exposure&&(playAge-exposure)%108<38) {
                const close=ghosts.filter(g=>g.mode===GHOST_OUTSIDE&&!g.scared);
                if(close.length) {
                    const step=shortest((xx,yy)=>close.some(g=>occupied(g.tile.x)===xx&&g.tile.y===yy),-1);
                    if(step!==null) return step;
                }
            }
        }
        if(row.policy==='progress') {
            // Seek a visible fruit and frightened ghosts, otherwise continue the whole maze.
            if(fruit.isPresent()) {
                const fx=Math.floor(fruit.pixel.x/8), fy=Math.floor(fruit.pixel.y/8);
                const step=shortest((xx,yy)=>Math.abs(xx-fx)<=1&&yy===fy,1);
                if(step!==null && !pacman.stopped) return step;
            }
        }
        return P.choose()+1;
    };
}
window.pilot = function(row,detail=false) {
    begin(row.job);
    P.turnAt=''; P.turnDir=-1; P.heldDir=-1;
    setHighScore(10000);
    const choose=policyFor(row), counts={},seen={};
    let idx=0,last=-1;
    const stream=[],markers=[];
    const fields=['fruit_eaten','ghost_eaten','death','maze_clear','energizer_eaten','ready_restart'];
    const view=()=>[...actual(),pacman.dirEnum+1,pacman.pixel.x,pacman.pixel.y];
    if(detail) stream.push([0,...view()]);
    for(;idx<row.end_after&&state!==overState;idx++) {
        const key=choose();
        const before=detail?fields.map(k=>counts[k]||0):null;
        play(key,row.job.k,counts,seen,last);
        if(detail) {
            stream.push([key,...view()]);
            for(let f=0;f<fields.length;f++) if((counts[fields[f]]||0)>before[f]) markers.push([idx+1,fields[f]]);
        }
        if(key!==last) add(counts,'key_runs_'+key);
        last=key;
    }
    return {key:row.key,policy:row.policy,seed:row.job.seed,player:row.job.player,start:row.job.start_level,
            steps:idx,score:getScore(),end_level:level,ended:state===overState,c:counts,s:seen,
            ...(detail?{stream,markers}:{})};
};
window.verifyWindow = function(row) {
    begin(row.job);
    for(const a of row.before) play(a,row.job.k,null,null);
    compare(row.key,0,truth(row,0));
    const counts={},seen={};
    for(let t=0;t<row.actions.length;t++) {
        play(row.actions[t],row.job.k,counts,seen,t?row.actions[t-1]:-1);
        compare(row.key,t+1,truth(row,t+1));
    }
    return {key:row.key,model:row.model,stratum:row.stratum,side:row.side,c:counts,s:seen};
};
window.compareFork = function(row) {
    const view=()=>[...actual(),pacman.dirEnum+1,pacman.pixel.x,pacman.pixel.y];
    const beginFork=()=>{
        begin(row.job);
        for(const a of row.before) play(a,row.job.k,null,null);
        if(notSame(view(),row.anchor)) throw Error('Fork anchor mismatch '+row.key);
    };
    const simulate=(keys)=>{
        beginFork();
        const result=[];
        for(const key of keys) {
            if(state===overState) break;
            play(key,row.job.k,null,null);
            result.push([key,...view()]);
        }
        return result;
    };
    const paths={turn:simulate(row.run),straight:simulate([row.old,...row.run.slice(1)])};
    const t=paths.turn[0].slice(1),s=paths.straight[0].slice(1);
    if(notSame(t,row.target)) throw Error('Factual fork target mismatch '+row.key);
    const diff=(x,y)=>((x-y+112)%224+224)%224-112;
    const mov=(x)=>[diff(x[5],row.anchor[5]),x[6]-row.anchor[6]];
    const dx=mov(t),dy=mov(s);
    const cos=(u,v)=>(u[0]*v[0]+u[1]*v[1])/Math.max(1e-8,Math.hypot(...u)*Math.hypot(...v));
    const separation=Math.hypot(diff(t[5],s[5]),t[6]-s[6]);
    const accepted=t[3]===0&&s[3]===0&&Math.hypot(...dx)>1.5&&Math.hypot(...dy)>1.5&&
        cos(dx,geometry[row.new])>=.85&&cos(dy,geometry[row.old])>=.85&&separation>=4;
    return {key:row.key,parent:row.parent,seed:row.seed,t:row.t,accepted,separation,
            strict:Math.abs(cos(dx,dy))<.3,...(accepted?{paths}:{})};
}; 1
`;

const pixelCode=`
window.startPixels=function(row) {
    begin(row.job);
    setHighScore(10000);
    for(const a of row.before) play(a,row.job.k,null,null);
    compare(row.key,0,truth(row,0));
};
window.readPixels=async function(row,start,end) {
    const out=[];
    for(let t=start;t<end;t++) {
        if(t>0) play(row.actions[t-1],row.job.k,null,null);
        compare(row.key,t,truth(row,t));
        renderer.beginFrame(); state.draw(); if(hud.isValidState()) renderer.renderFunc(hud.draw); renderer.endFrame();
        const rgba=canvas.getContext('2d').getImageData(33,33,224,288).data;
        const rgb=new Uint8Array(224*288*3);
        for(let i=0,j=0;i<rgba.length;i+=4) {rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];}
        const compressed=new Uint8Array(await new Response(new Blob([rgb]).stream().pipeThrough(new CompressionStream('deflate'))).arrayBuffer());
        let base='';
        for(let i=0;i<compressed.length;i+=8192) base+=String.fromCharCode.apply(null,compressed.subarray(i,i+8192));
        out.push(btoa(base));
    }
    return out;
}; 1
`;

async function main() {
    const done=new Set(fs.existsSync(output)?fs.readFileSync(output,'utf8').trim().split('\n').filter(Boolean).map(x=>JSON.parse(x).key):[]);
    const browser=await chromium.launch({executablePath:'/usr/bin/chromium',args:['--disable-gpu','--allow-file-access-from-files']});
    try {
        const page=await browser.newPage({viewport:{width:300,height:364}});
        await page.addInitScript(()=>{
            let seed=1; window.__seed=v=>{seed=v;};
            Math.random=()=>{
                seed=seed+0x6D2B79F5|0;
                let n=Math.imul(seed^seed>>>15,1|seed);
                n=n+Math.imul(n^n>>>7,61|n)^n;
                return ((n^n>>>14)>>>0)/4294967296;
            };
        });
        await page.goto('file://'+game+'/debug.htm');
        const cdp=await page.context().newCDPSession(page);
        async function evaluate(expression) {
            const r=await cdp.send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
            if(r.exceptionDetails) throw new Error(r.exceptionDetails.exception.description);
            return r.result.value;
        }
        await evaluate(setup);
        await evaluate(audit);
        await evaluate(pageCode);
        if(mode==='pixels') await evaluate(pixelCode);
        let i=0,finished=0;
        const full=(mode==='partial'||mode==='clip'||mode==='pixels')?JSON.parse(fs.readFileSync(input,'utf8')).map(r=>JSON.stringify(r)):
            readline.createInterface({input:fs.createReadStream(input),crlfDelay:Infinity});
        for await(const line of full) {
            if(i++%Number(workers)!==Number(worker)) continue;
            const row=JSON.parse(line);
            if(done.has(row.key)) continue;
            const name=(mode==='partial'||mode==='clip')?'verifyWindow':mode==='fork'?'compareFork':'pilot';
            let result;
            if(mode==='pixels') {
                await evaluate('startPixels('+line+')');
                if(!/^[a-zA-Z0-9_-]+$/.test(row.key)) throw Error('Invalid clip id');
                const dest=output.replace(/\.jsonl$/,'')+'_'+row.key+'.deflate';
                const fd=fs.openSync(dest+'.part','w');
                const sizes=[];
                try {
                    for(let t=0;t<row.score.length;t+=24) {
                        const frames=await evaluate('readPixels('+line+','+t+','+Math.min(t+24,row.score.length)+')');
                        for(const f of frames) {
                            const binary=Buffer.from(f,'base64');
                            fs.writeSync(fd,binary);
                            sizes.push(binary.length);
                        }
                    }
                } finally {fs.closeSync(fd);}
                fs.renameSync(dest+'.part',dest);
                result={key:row.key,file:dest,sizes};
            } else {
                result=await evaluate(name+'('+line+','+(mode==='detail')+')');
            }
            fs.appendFileSync(output,JSON.stringify(result)+'\n');
            if(++finished%8===0) console.log('complete',finished);
        }
        console.log('done',finished);
    } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
