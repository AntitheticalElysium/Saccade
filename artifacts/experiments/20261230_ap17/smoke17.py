from startup import *
import world17 as W, time
import eye17 as Eye
import senses
from contextlib import nullcontext


def peak():
    return torch.cuda.max_memory_allocated()/2**30 if GPU else 0


def smoke():
    import os
    skip=int(sys.argv[4]) if len(sys.argv)>4 else 0
    cfg=cfg17()
    if len(sys.argv)>5:
        cfg["ap17"].update(old_frames=int(sys.argv[5]),per_frame=int(sys.argv[6]),eye_cells=512)
    split=D.load_split(cfg)
    eps=split["train"][:int(sys.argv[1])]
    net=W.model(cfg)
    TR.set_reward_values(net,split["train"])
    print("model",trainable(net))
    live=W.initial(net,len(eps))
    labels=torch.zeros(len(eps),CAP,3,device=DEV)
    opt=W.optimizer(net)
    if skip:
        live.book.world[:]=torch.arange(1,len(eps)+1,device=DEV)[:,None]
        live.book.there[:]=True
        live.book.fixation[:]=torch.arange(9,device=DEV)
    field=net.denoiser.place.fields
    lesson=Eye.Lesson(cfg,field,small=True)
    boot=np.arange(len(eps))==0 if len(eps)>1 else np.array([False])
    for i in range(int(sys.argv[2])):
        s=time.time()
        t,y=senses.tensors(senses.recorded(eps,64*(i+skip)))
        field.watching=True
        opt.zero_grad(set_to_none=True)
        W.pace(opt,cfg,1000)
        a=W.forward(net,t,live,i,dual=True)
        z=W.terms(net,a,t,y,labels,boot,2201,i)
        loss=W.objective(net,z)
        loss.backward()
        grad={n:float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.e6,error_if_nonfinite=True)) for n,m in {"q":net.belief.recollection, "den":net.denoiser.place, "head":net.space}.items()}
        gn=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        if len(sys.argv)>3:
            pick=np.array([[j,22+2*j] for j in range(len(eps))])
            part=Eye.packet(net,a,t,live.book,pick,i,7 if not lesson.ready else 4,check=True)
            print(lesson.learn([part],i))
        opt.step()
        field.publish()
        live.accept(a,t)
        W.put_labels(labels,t,y)
        print("smoke",i,"loss",float(loss.detach()),"g1",float(z["g1"].detach()),"gn",gn,grad,"GiB",peak(),"s",time.time()-s,flush=True)
        del a,z,loss


if __name__=="__main__":
    with runtime():
        smoke()

