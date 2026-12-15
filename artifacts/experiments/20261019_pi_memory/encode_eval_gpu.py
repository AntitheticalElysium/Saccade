"""One frozen Raw cache shared by every history-training arm and checkpoint."""
from common import *
import dv16 as DV
import direct_train as BT
import time
@torch.no_grad()
def run():
    c=BT.settings();z=load(OUT/'evaluation/frames_truth.pt');assert z['complete'] and z['all_existing_overlap_exact']
    src=pins([HERE/'PROTOCOL.md',HERE/'TARGET_SAMPLING_AMENDMENT.md',HERE/'RENDER_EXECUTION_AMENDMENT.md',Path(__file__),HERE/'common.py',
        Path(DV.__file__),Path(DV.RS.__file__),BRIDGE,OUT/'evaluation/frames_truth.pt',BASE/'panel.pt'])
    path=OUT/'evaluation/tokens.pt'
    if path.exists():assert load(path)['source_sha256']==src;return
    enc=DV.RS.Encoder();before=digest(enc.enc);assert all(not x.training for x in enc.enc.modules());begin=time.time()
    rgb=z['rgb'].flatten(0,1);values=[]
    for i in range(0,len(rgb),32):
        values.append(enc.recontext(enc.content(rgb[i:i+32])).half().cpu())
        if i%1024==0:print(json.dumps(dict(stage='frozen_raw_encoding',done=min(i+32,len(rgb)),total=len(rgb))),flush=True)
    tokens=torch.cat(values).reshape(len(z['roots']),79,81,192);old=load(BASE/'panel.pt')['tokens'][z['indices']]
    diff=(tokens[:,47:].float()-old.float()).abs();err=float(diff.max());assert err<=.002,(err,'frozen encoder old-overlap numerical bound')
    assert before==digest(enc.enc)
    meta=dict(complete=True,roots=len(tokens),old_overlap_maxabs=err,old_overlap_meanabs=float(diff.mean()),
        encoder_digest_before=before,encoder_digest_after=digest(enc.enc),encoder_eval=True,BN_updates=False,source_sha256=src,seconds=time.time()-begin)
    save(path,dict(tokens=tokens,**meta));write(OUT/'evaluation/encoding.json',meta);print(json.dumps(meta),flush=True)
if __name__=='__main__':run()
