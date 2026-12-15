import torch,numpy as np,json,collections,time,hashlib
from pathlib import Path
ROOT=Path('/home/antithetical/EPITA/PERSO/DynamicHorizons-Mamba-JEPA')
torch.set_num_threads(2)
files=sorted((ROOT/'artifacts/eda/diagnosis_futures_v1').glob('seed-*.pt'))
roots=[r for f in files for r in torch.load(f,weights_only=False)]
pick=torch.randperm(len(roots),generator=torch.Generator().manual_seed(20261028))[:240].tolist()
SH=((0,0),(-1,0),(1,0),(0,-1),(0,1));DIR=((0,0),(0,-1),(0,1),(-1,0),(1,0))
SOLID={1,3,4,5,8,9,10,11,12,15,16}
c=collections.Counter(); examples=[]; bywin=[]
def cam(a,b):
 e=[]
 a=a.reshape(7,9);b=b.reshape(7,9)
 for dr,dc in SH:
  rs=slice(max(0,-dr),7-max(0,dr));cs=slice(max(0,-dc),9-max(0,dc))
  rt=slice(max(0,dr),7+min(0,dr));ct=slice(max(0,dc),9+min(0,dc))
  e.append(np.mean(b[rs,cs]!=a[rt,ct]))
 return int(np.argmin(e)),sum(x==min(e) for x in e)>1,e
for ri in pick:
 r=roots[ri]
 for k in range(5):
  if bool(r['future_dead'][k][:15].any()):continue
  v=torch.cat([r['root_visible'][None],r['future_visible'][k][:15]]).float().numpy()
  tile=v[:,:1071].reshape(16,63,17).argmax(-1);mob=v[:,1071:1512].reshape(16,63,7)>0
  lay=np.concatenate([mob[:,:,:3],mob[:,:,3:].any(-1,keepdims=True)],-1).astype(int)
  face=v[:,1516:1520];hud=v[:,1512:1534];sleep=v[:,1520]
  frame=torch.cat([r['context'][-1:],r['future_frames'][k][:15]]).numpy()
  px=frame.reshape(16,9,7,9,7,3).transpose(0,1,3,2,4,5).reshape(16,81,147).astype(int)
  orig=np.arange(81);ot=np.zeros(81,int);win=collections.Counter();trs=[]
  for j in range(1,16):
   s,tie,e=cam(tile[j-1],tile[j]);dr,dc=SH[s]
   action=int(r['future_actions'][j-1]);oracle=(0,0)
   if 1<=action<=4 and not sleep[j-1]:
    ar,ac=DIR[action];xx=(3+ar)*9+4+ac
    if (tile[j-1,xx] not in SOLID and not mob[j-1,xx,:3].any()) or tile[j-1,xx]==14:oracle=(ar,ac)
   c['transitions']+=1;c['camera_ties']+=tie;c['camera_mismatch_action_oracle']+=((dr,dc)!=oracle);c['scrolls']+=s!=0
   if (dr,dc)!=oracle and len(examples)<15:examples.append({'seed':r['seed'],'step':r['step'],'k':k,'j':j,'action':action,'inferred':[dr,dc],'oracle':oracle,'err':e})
   source=np.full(81,-1,int);source[63:]=np.arange(63,81)
   for x in range(63):
    rr,cc=divmod(x,9)
    if 0<=rr+dr<7 and 0<=cc+dc<9:source[x]=(rr+dr)*9+cc+dc
   prev=np.full((63,4),-1,int);valid=source[:63]>=0;prev[valid]=lay[j-1,source[:63][valid]]
   swaps=[];useds=set();usedd=set()
   for ty in range(4):
    gone=np.flatnonzero((prev[:,ty]==1)&~lay[j,:,ty].astype(bool));came=np.flatnonzero((prev[:,ty]==0)&lay[j,:,ty].astype(bool))
    for a in gone:
     for b in came:
      if b not in usedd and a not in useds and abs(b//9-a//9)+abs(b%9-a%9)==1:
       swaps.append((a,b,ty));useds.add(a);usedd.add(b);break
   swaps=[(a,b,t) for a,b,t in swaps if t<3]
   changed=np.zeros(81,bool);changed[:63]=~valid
   moved=prev.clip(min=0).copy();mapped=source.copy()
   for a,b,ty in swaps:moved[[a,b]]=moved[[b,a]];mapped[[a,b]]=mapped[[b,a]]
   for x in np.flatnonzero(valid):
    if tile[j-1,source[x]]!=tile[j,x] or (moved[x]!=lay[j,x]).any() or lay[j,x,3] or prev[x,3]==1:changed[x]=True
   if (face[j]!=face[j-1]).any():changed[31]=True
   if (hud[j]!=hud[j-1]).any():changed[63:]=True
   cp=np.flatnonzero(~changed[:63]); ms=mapped[cp]
   tilewrong=tile[j-1,ms]!=tile[j,cp];mobwrong=(mob[j-1,ms]!=mob[j,cp]).any(-1)
   playerwrong=(ms==31)!=(cp==31)
   facingwrong=(ms==31)&(cp==31)&((face[j]!=face[j-1]).any() or sleep[j]!=sleep[j-1])
   c['copied_map_cells']+=len(cp);c['copied_tile_wrong']+=tilewrong.sum();c['copied_mob_wrong']+=mobwrong.sum();c['copied_player_presence_wrong']+=playerwrong.sum();c['copied_player_pose_wrong']+=facingwrong.sum()
   c['steps_with_player_wrong']+=playerwrong.any();win['player_bad_steps']+=playerwrong.any();win['camera_bad_steps']+=(dr,dc)!=oracle
   c['swaps']+=len(swaps)
   for a,b,t in swaps:
    c['cross_terrain_swaps']+=tile[j-1,source[a]]!=tile[j-1,source[b]]
   # Unchanged-background render classification: includes vacated-player pixels, by original code.
   keep=np.array([x for x in cp if x!=31 and not lay[j,x].any() and not moved[x].any()],int)
   if len(keep):
    diff=np.max(abs(px[j,keep]-px[j-1,source[keep]]),axis=-1)>2
    ghost=source[keep]==31
    c['render_keep_cells']+=len(keep);c['render_pixel_changed_cells']+=diff.sum();c['render_changed_due_player_candidates']+=(diff&ghost).sum()
   trs.append((changed.copy(),mapped.copy(),s))
   # recurrent provenance with raw-copy map
   no=np.zeros(81,int);nt=np.full(81,j,int)
   copied=np.flatnonzero(~changed);no[copied]=orig[mapped[copied]];nt[copied]=ot[mapped[copied]]
   no[changed]=np.flatnonzero(changed);orig,ot=no,nt
   if j==14:
    x=np.arange(63);ss=orig[:63];tt=ot[:63]
    badtile=tile[tt,ss]!=tile[j,x];badmob=(mob[tt,ss]!=mob[j,x]).any(-1);badplayer=(ss==31)!=(x==31)
    c['m14_windows']+=1;c['m14_bad_tile_cells']+=badtile.sum();c['m14_bad_mob_cells']+=badmob.sum();c['m14_bad_player_cells']+=badplayer.sum();c['m14_windows_bad_player']+=badplayer.any()
  
  for depth in (4,8,14):
   begin=15-depth; oo=np.arange(81);tt=np.full(81,begin-1,int)
   sc=any(q[2]!=0 for q in trs[begin-1:14])
   tag=f'depth{depth}_scroll{int(sc)}'
   for jj in range(begin,15):
    change,mapping,_=trs[jj-1];cop=np.flatnonzero(~change);nn=np.arange(81);nt=np.full(81,jj,int)
    nn[cop]=oo[mapping[cop]];nt[cop]=tt[mapping[cop]];oo,tt=nn,nt
   xx=np.arange(63);sr=oo[:63];t0=tt[:63]
   bt=tile[t0,sr]!=tile[14,xx];bm=(mob[t0,sr]!=mob[14,xx]).any(-1);bp=(sr==31)!=(xx==31)
   pose=(sr==31)&(xx==31)&(((face[t0]!=face[14]).any(-1))|(sleep[t0]!=sleep[14]))
   c[tag+'_windows']+=1;c[tag+'_bad_content_windows']+=(bt|bm|bp|pose).any();c[tag+'_bad_tile_cells']+=bt.sum();c[tag+'_bad_player_cells']+=bp.sum();c[tag+'_bad_player_pose_cells']+=pose.sum()
  c['windows']+=1;bywin.append(dict(win))
res={'design':'Exact same seeded240 roots, 15steps per alive future as recontext_stale; camera true displacement reconstructed from deterministic simulator action/move rule using exact prior visible grid,sleep,mobs; player absolute coordinates not stored. No model inference.','counts':dict(c),'camera_mismatch_examples':examples,'source_files':{'transforms':'artifacts/experiments/20261015_whiteboard/recontext_stale.py','move_rule':'.venv/lib/python3.12/site-packages/craftax/craftax_classic/game_logic.py:1374-1395'}}
res['source_sha256']={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in (ROOT/'artifacts/experiments/20261015_whiteboard/recontext_stale.py',ROOT/'.venv/lib/python3.12/site-packages/craftax/craftax_classic/game_logic.py',ROOT/'artifacts/experiments/20260921_readout_ladder/observe.py',Path(__file__))}
res['input_manifest_sha256']=hashlib.sha256(json.dumps([(str(q.relative_to(ROOT)),q.stat().st_size,q.stat().st_mtime_ns) for q in files],sort_keys=True).encode()).hexdigest()
res['oracle_rule_proof']='craftax_step suppresses actions while sleeping at1660, invokes move_player before update_mobs at1675; directional actions do not edit/craft; movement is visible prior target passability and three mob occupancy channels, with lava override. Thus visible-state+action suffices for exact displacement here.'
(ROOT/'artifacts/eda/whiteboard/independent_stale_transform_audit.json').write_text(json.dumps(res,indent=2,default=lambda x:x.item()))
print(json.dumps(res,indent=2,default=lambda x:x.item()))
