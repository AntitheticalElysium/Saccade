"""Fuse channel-wise operations in the two token groups, retaining autocast boundaries."""
import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from saccade import model as M

ORIGINAL=M.Block.forward


@triton.jit
def _mix(X, A, B, Add, Y, NROWS, N:tl.constexpr, G:tl.constexpr, T:tl.constexpr,
         D:tl.constexpr, STRIDE:tl.constexpr, RESIDUAL:tl.constexpr, BLOCK:tl.constexpr):
    at=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=at<NROWS
    token=(at//D)%T
    glimpse=(token>=N)&(token<N+G)
    index=(at//(T*D))*STRIDE+at%D
    coeff=tl.where(glimpse,tl.load(B+index,valid,0.),tl.load(A+index,valid,0.)).to(tl.float32)
    x=tl.load(X+at,valid,0.).to(tl.float32)
    if RESIDUAL:
        gated=(coeff*x).to(tl.bfloat16).to(tl.float32)
        y=tl.load(Add+at,valid,0.).to(tl.float32)+gated
    else:
        scale=tl.where(glimpse,tl.load(B+index+D,valid,0.),tl.load(A+index+D,valid,0.)).to(tl.float32)
        y=x*(scale+1.).to(tl.bfloat16).to(tl.float32)+coeff
    tl.store(Y+at,y,valid)


@triton.jit
def _split_grad(V, Row, Phys, Fine, DELTA:tl.constexpr, N:tl.constexpr,G:tl.constexpr,T:tl.constexpr):
    top=tl.sum(tl.where(Row<N,V,0.),0).to(tl.bfloat16).to(tl.float32)
    tail=tl.sum(tl.where((Row>=N+G)&(Row<T),V,0.),0).to(tl.bfloat16).to(tl.float32)
    f=tl.sum(tl.where((Row>=N)&(Row<N+G),V,0.),0)
    tl.store(Phys+DELTA,top+tail)
    tl.store(Fine+DELTA,f)


@triton.jit
def _back(X, A, B, DY, DX, DA, DB, N:tl.constexpr, G:tl.constexpr, T:tl.constexpr,
          D:tl.constexpr, STRIDE:tl.constexpr, RESIDUAL:tl.constexpr, COLS:tl.constexpr):
    fr=tl.program_id(0)
    col=tl.program_id(1)*COLS+tl.arange(0,COLS)
    row=tl.arange(0,128)[:,None]
    valid=row<T
    off=(fr*T+row)*D+col[None,:]
    x=tl.load(X+off,valid,0.).to(tl.float32)
    dy=tl.load(DY+off,valid,0.).to(tl.float32)
    glimpse=(row>=N)&(row<N+G)
    start=fr*STRIDE+col
    if RESIDUAL:
        dy=dy.to(tl.bfloat16).to(tl.float32)
        a=tl.load(A+start).to(tl.float32)
        b=tl.load(B+start).to(tl.float32)
        weight=(x*dy).to(tl.bfloat16).to(tl.float32)
        _split_grad(weight,row,DA+fr*D+col,DB+fr*D+col,0,N,G,T)
    else:
        a=(1.+tl.load(A+start+D).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        b=(1.+tl.load(B+start+D).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        _split_grad(dy,row,DA+fr*2*D+col,DB+fr*2*D+col,0,N,G,T)
        _split_grad(x*dy,row,DA+fr*2*D+col,DB+fr*2*D+col,D,N,G,T)
    tl.store(DX+off,dy*tl.where(glimpse,b[None,:],a[None,:]),valid)


class Modulate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,p,g,add):
        x=x.contiguous()
        residual=add is not None
        ctx.save_for_backward(x,p,g)
        ctx.residual=residual
        t,d=x.shape[-2:]
        assert p.stride(-2)==g.stride(-2) and t<=128 and d%32==0
        out=torch.empty_like(x,dtype=add.dtype if residual else torch.bfloat16)
        _mix[(triton.cdiv(x.numel(),1024),)](x,p,g,add,out,x.numel(),M.N,M.G,t,d,p.stride(-2),
                                            residual,1024,enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx,grad):
        x,p,g=ctx.saved_tensors
        dx=torch.empty_like(x)
        dp=p.new_empty(p.shape)
        dg=g.new_empty(g.shape)
        t,d=x.shape[-2:]
        _back[(x.shape[0]*x.shape[1],d//32)](x,p,g,grad.contiguous(),dx,dp,dg,M.N,M.G,t,d,p.stride(-2),
                                               ctx.residual,32,num_warps=4,enable_fp_fusion=False)
        return dx,dp,dg,grad if ctx.residual else None


@triton.jit
def _swiglu(X,Y,Delta,DX, Count, WIDTH:tl.constexpr, BLOCK:tl.constexpr, BACK:tl.constexpr):
    ix=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    ok=ix<Count
    src=(ix//WIDTH)*2*WIDTH+ix%WIDTH
    a=tl.load(X+src,ok,0.).to(tl.float32)
    b=tl.load(X+src+WIDTH,ok,0.).to(tl.float32)
    sig=1./(1.+tl.exp(-a))
    silu=(a*sig).to(tl.bfloat16).to(tl.float32)
    if BACK:
        dy=tl.load(Delta+ix,ok,0.).to(tl.float32)
        da=(dy*b).to(tl.bfloat16).to(tl.float32)
        tl.store(DX+src,da*sig*(1.+a*(1.-sig)),ok)
        tl.store(DX+src+WIDTH,dy*silu,ok)
    else:
        tl.store(Y+ix,silu*b,ok)


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx,pair):
        ctx.save_for_backward(pair)
        width=pair.shape[-1]//2
        y=pair.new_empty((*pair.shape[:-1],width))
        _swiglu[(triton.cdiv(y.numel(),1024),)](pair,y,None,None,y.numel(),width,1024,False)
        return y

    @staticmethod
    def backward(ctx,dy):
        pair,=ctx.saved_tensors
        dx=torch.empty_like(pair)
        _swiglu[(triton.cdiv(dy.numel(),1024),)](pair,None,dy.contiguous(),dx,dy.numel(),dy.shape[-1],1024,True)
        return dx


def install(point,spatial=None,swiglu=True):
    def forward(block,x,c,ang,mask=None,cache=None,phys=None,pkv=None,ctx=None,place=None):
        if not (x.is_cuda and x.shape[1]>=2 and isinstance(c,tuple) and phys is not None
                and x.shape[-1]==256 and x.shape[2]<=128 and x.is_contiguous()
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda")==torch.bfloat16
                and pkv is None):
            return ORIGINAL(block,x,c,ang,mask,cache,phys,pkv,ctx,place)
        if not point:
            return ORIGINAL(block,x,c,ang,mask,cache,phys,pkv,ctx,place)
        p,g=(block.mod(F.silu(z)) for z in c)
        w=x.shape[-1]
        def modulate(h,start,add=None):
            section=slice(start*w,(start+(1 if add is not None else 2))*w)
            return Modulate.apply(h,p[...,section],g[...,section],add)
        h=modulate(block.n1(x),0)
        if block.temporal:
            a,new=block.dense_time(h,ang,mask,cache,phys,pkv,ctx)
        elif spatial is not None:
            a,new=spatial(block,h,ang,phys)
        else:
            q,k,v=block.attn.project(h,ang)
            select=lambda t:t.index_select(-2,phys)
            new=select(k),select(v)
            ap=block.attn.attend(select(q),*new)
            ag=block.attn.attend(q[...,M.N:M.N+M.G,:],k,v)
            a=torch.cat((ap[:,:,:M.N],ag,ap[:,:,M.N:]),2)
        x=modulate(a,2,x)
        if place is not None:
            x=place(x)
        h=modulate(block.n2(x),3)
        out=block.down(SwiGLU.apply(block.gate_up(h))) if swiglu else block.mlp(h)
        return modulate(out,5,x),new
    M.Block.forward=forward
