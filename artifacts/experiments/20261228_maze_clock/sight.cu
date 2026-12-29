// Full spatial recall for the moving-camera layout. The addresses and senses
// come from the staged agent. No work is pruned. Eight lanes share the 20
// independently projected fields of one sighting. Four sightings per warp.
// Gradients reaching new rows are reduced with asking._sources as before.
#include <cuda_fp16.h>
#include <stdint.h>
struct Args {
    const float *y,*c,*fresh,*none,*lie;
    const half *key,*kin,*value;
    const int *src,*where,*spans;
    const float *pair,*quality;
    float *out,*seen,*stats;
    const float *go,*gs;
    float *dy,*dc,*df,*de,*dw,*edge;
    int *dest;
    int total,length,steps;
};

struct Pack {
    float x[8];
    __device__ __forceinline__ void load(const half *a) {
        uint4 block=*reinterpret_cast<const uint4*>(a);
        const half2* h=reinterpret_cast<const half2*>(&block);
        #pragma unroll
        for (int i=0;i<4;i++){
            float2 p=__half22float2(h[i]);
            x[i*2]=p.x;x[i*2+1]=p.y;
        }
    }
    __device__ __forceinline__ void load(const float *a) {
        #pragma unroll
        for (int i=0;i<8;i++) x[i]=a[i];
    }
    __device__ __forceinline__ float dot(Pack b) const {
        float v=0;
        #pragma unroll
        for (int i=0;i<8;i++) v+=x[i]*b.x[i];
        return v;
    }
    __device__ __forceinline__ void add(float z, Pack b) {
        #pragma unroll
        for (int i=0;i<8;i++) x[i]+=z*b.x[i];
    }
};
static constexpr unsigned fullMask=0xffffffffu;
__device__ __forceinline__ float sum8(float a){
    a+=__shfl_xor_sync(fullMask,a,4); a+=__shfl_xor_sync(fullMask,a,2);
    return a+__shfl_xor_sync(fullMask,a,1);
}
__device__ __forceinline__ float span(float a){
    a+=__shfl_xor_sync(fullMask,a,16);
    return a+__shfl_xor_sync(fullMask,a,8);
}
__device__ __forceinline__ float high(float a){
    a=fmaxf(a,__shfl_xor_sync(fullMask,a,16));
    return fmaxf(a,__shfl_xor_sync(fullMask,a,8));
}
template<bool back> __device__ __forceinline__ void run(Args p){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=p.total)return;
    int u=threadIdx.x&7, group=(threadIdx.x&31)>>3;
    const int frame=i/81, now=p.where[frame];
    const int base=p.spans[2*i], n=p.spans[2*i+1];
    float newest=n?logf(float(max(now-p.src[base+n-1]/81,1))):0;
    Pack y[3],dy[3]={};
    float ct[3][4],dc[3][4]={};
    #pragma unroll
    for (int j=0;j<3;j++){
        y[j].load(p.y+i*192+64*j+u*8);
        int field=(j==0?u/2:(4+(j-1)*8+u));
        #pragma unroll
        for(int h=0;h<4;h++)ct[j][h]=p.c[i*80+h*20+field];
    }
    float wp0[4],wp1[4],fresh[4],top[4],den[4],ga[4],gb[4],gc[4],gd[4],delta[4],df[4]={};
    float wa[4]={},wb[4]={},wc[4]={},wd[4]={};
    #pragma unroll
    for(int h=0;h<4;h++){
        int id=i*4+h, k=id*16+u;
        wp0[h]=p.lie[k];wp1[h]=p.lie[k+8];
        fresh[h]=p.fresh[id];
        if(back){
            top[h]=p.stats[id];
            ga[h]=p.go[k];gb[h]=p.go[k+8];gc[h]=p.gs[k];gd[h]=p.gs[k+8];
            delta[h]=sum8(ga[h]*p.out[k]+gb[h]*p.out[k+8]+gc[h]*p.seen[k]+gd[h]*p.seen[k+8]);
        }else{
            top[h]=p.none[id];
            den[h]=group==0?1.f:0.f;
        }
    }
    for(int r=0;r<n;r+=4){
        const bool good=r+group<n;
        int a=base+n-1-min(n-1,r+group);
        int ix=p.src[a], row=ix/81;
        float age=logf(float(max(now-row,1))), qual=p.quality[row];
        float k=p.pair[a*10+u];
        float l=u<2?p.pair[a*10+u+8]:u==2?1.f:u==3?age:0.f;
        float v=__half2float(p.value[ix*16+u]),w=__half2float(p.value[ix*16+u+8]);
        Pack key[3];
        key[0].load(p.key+ix*64+8*u);
        key[1].load(p.kin+row*128+8*u);
        key[2].load(p.kin+row*128+64+8*u);
        float sim[3];
        #pragma unroll
        for (int j=0;j<3;j++) sim[j]=y[j].dot(key[j]);
        float score[4];
        #pragma unroll
        for(int h=0;h<4;h++){
            float b=k*wp0[h]+l*wp1[h];
            #pragma unroll
            for (int j=0;j<3;j++) b+=sim[j]*ct[j][h];
            score[h]=sum8(b)-fresh[h]*(age-newest)+qual;
        }
        float dk[3]={};
        float dscore[4],prob[4];
        #pragma unroll
        for(int h=0;h<4;h++){
            if(back){
                float weight=good?__expf(score[h]-top[h]):0.f;
                float g=weight*(sum8(v*ga[h]+w*gb[h]+k*gc[h]+l*gd[h])-delta[h]);
                #pragma unroll
                for (int j=0;j<3;j++){
                    dc[j][h]+=g*sim[j];
                    dk[j]+=g*ct[j][h];
                }
                wc[h]+=g*k; wd[h]+=g*l;
                df[h]-=g*(age-newest);
                dscore[h]=g;prob[h]=weight;
            }else{
                float old=top[h];
                float m=good?fmaxf(old,score[h]):old;
                float change=__expf(-fabsf(score[h]-old));
                float scale=good && (score[h]>old)?change:1.f;
                float val=good?((score[h]>old)?1.f:change):0.f;
                den[h]=den[h]*scale+val;
                wa[h]=wa[h]*scale+val*v; wb[h]=wb[h]*scale+val*w;
                wc[h]=wc[h]*scale+val*k; wd[h]=wd[h]*scale+val*l;
                top[h]=m;
            }
        }
        if(back){
            #pragma unroll
            for(int j=0;j<3;j++) dy[j].add(dk[j],key[j]);
            int col=frame%p.length-(p.length-p.steps);
            int rel=row-now+col;
            if(good && p.steps>0 && col>=0 && unsigned(rel)<p.steps){
                int edge=(((frame/p.length*p.steps+rel)*81+ix%81)*p.steps)+col;
                if(!u){
                    p.dest[edge]=i;
                    *reinterpret_cast<float4*>(p.edge+edge*8) = make_float4(dscore[0],dscore[1],dscore[2],dscore[3]);
                    *reinterpret_cast<float4*>(p.edge+edge*8+4) = make_float4(prob[0],prob[1],prob[2],prob[3]);
                }
            }
        }
    }
    if(back){
        #pragma unroll
        for(int j=0;j<3;j++){
            #pragma unroll
            for(int a=0;a<8;a++){
                float q=span(dy[j].x[a]);
                if(!group)p.dy[i*192+j*64+u*8+a]=q;
            }
        }
    }
    #pragma unroll
    for(int h=0;h<4;h++){
        int id=4*i+h,slot=id*16+u;
        if(back){
            float c0=span(dc[0][h]);c0+=__shfl_xor_sync(fullMask,c0,1);
            float c1=span(dc[1][h]), c2=span(dc[2][h]);
            float f=span(df[h]), l=span(wc[h]), r=span(wd[h]);
            if(!group){
                if(!(u&1))p.dc[id*20+u/2]=c0;
                p.dc[id*20+4+u]=c1;p.dc[id*20+12+u]=c2;
                if(!u){p.df[id]=f;p.de[id]=-__expf(p.none[id]-top[h])*delta[h];}
                p.dw[slot]=l;p.dw[slot+8]=u<2?r:0.f;
            }
        }else{
            float peak=high(top[h]),scale=__expf(top[h]-peak);
            float d=span(den[h]*scale);
            float a=span(wa[h]*scale),b=span(wb[h]*scale),c=span(wc[h]*scale),z=span(wd[h]*scale);
            if(!group){
                if(!u)p.stats[id]=peak+logf(d);
                p.out[slot]=a/d;p.out[slot+8]=b/d;
                p.seen[slot]=c/d;p.seen[slot+8]=z/d;
            }
        }
    }
}
extern "C" __global__ void candidate(Args p){run<false>(p);}
extern "C" __global__ void derivative(Args p){run<true>(p);}
