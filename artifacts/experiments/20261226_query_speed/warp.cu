// Spatial retrieval. One independent query per warp, four heads per query.
// All legal observations are visited. The per-field decomposition is kept
// in registers. K and V gradients are gathered by the original source pass.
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
constexpr int heads=4;
template<int size>
__device__ __forceinline__ float sum(float x){
    #pragma unroll
    for(int d=size/2;d;d>>=1)x+=__shfl_xor_sync(0xffffffffu,x,d);
    return x;
}
__device__ __forceinline__ float2 load_h2(const half *z,int i){
    return __half22float2(reinterpret_cast<const half2*>(z)[i]);
}
template<bool camera,bool back>
__device__ __forceinline__ void read_cell(Args p){
    constexpr int NS=camera?81:62;
    constexpr int pair=camera?10:3;
    constexpr int wide=camera?16:8;
    int lane=threadIdx.x&31;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(i>=p.total)return;
    int cell=i%NS, frame=i/NS, now=p.where[frame];
    int base=p.spans[2*i], n=p.spans[2*i+1];
    float ref=n?logf(float(max(now-p.src[base+n-1]/NS,1))):0.f;
    const float2 yt=reinterpret_cast<const float2*>(p.y+192*i)[lane];
    const float4 ym=reinterpret_cast<const float4*>(p.y+192*i+64)[lane];
    const int tt=lane/8,mm=lane/2, col=lane-16;
    const bool attr=unsigned(col)<pair, seen=unsigned(col)<wide;
    float ct[4],cm[4],cl[4],clock[4],peak[4],den[4],acc[4];
    float go[4],total[4],logz[4],dct[4],dcm[4],df[4];
    float2 dyt={0.f,0.f};float4 dym={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int h=0;h<heads;++h){
        int a=i*4+h;
        ct[h]=p.c[a*20+tt];cm[h]=p.c[a*20+4+mm];
        cl[h]=attr?p.lie[a*wide+col]:0.f;
        peak[h]=p.none[a]; clock[h]=p.fresh[a];
        den[h]=1.f;acc[h]=0.f;
        if(back){
            go[h]=lane<16?p.go[a*16+lane]:seen?p.gs[a*wide+col]:0.f;
            float saved=lane<16?p.out[a*16+lane]:seen?p.seen[a*wide+col]:0.f;
            total[h]=sum<32>(go[h]*saved);
            logz[h]=p.stats[a];
            df[h]=dct[h]=dcm[h]=0.f;
        }
    }
    for(int j=n-1;j>=0;--j){
        int at=base+j;
        int ix=p.src[at];
        int row=ix/NS;
        int spot=ix%NS;
        int where=camera?at:spot*NS+cell;
        float age=logf(float(max(now-row,1)));
        float2 kt=load_h2(p.key,ix*32+lane);
        float2 m0=load_h2(p.kin,row*64+lane*2);
        float2 m1=load_h2(p.kin,row*64+lane*2+1);
        float v=(lane<16)?__half2float(p.value[ix*16+lane]):attr?p.pair[where*pair+col]:
                col==pair?1.f:col==pair+1?age:0.f;
        float qa=p.quality[row];
        float dt=kt.x*yt.x+kt.y*yt.y;
        float dm=(m0.x*ym.x+m0.y*ym.y)+(m1.x*ym.z+m1.y*ym.w);
        float dz_t=0.f,dz_m=0.f;
        #pragma unroll
        for(int h=0;h<4;++h){
            float z=sum<32>(dt*ct[h]+dm*cm[h]+v*cl[h])-clock[h]*(age-ref)+qa;
            if(back){
                float w=expf(z-logz[h]);
                float dz=w*(sum<32>(go[h]*v)-total[h]);
                dz_t+=dz*ct[h]; dz_m+=dz*cm[h];
                dct[h]+=dz*dt; dcm[h]+=dz*dm;
                df[h]-=dz*(age-ref);
                acc[h]+=dz*v;
                int target=frame%p.length-(p.length-p.steps);
                int origin=row-now+target;
                if(lane==h && p.steps>0 && origin>=0 && origin<p.steps && target>=0){
                    int edge=(((frame/p.length*p.steps+origin)*NS+spot)*p.steps)+target;
                    if(!h)p.dest[edge]=i;
                    p.edge[edge*8+h]=dz;
                    p.edge[edge*8+4+h]=w;
                }
            }else{
                // Stable online softmax with the empty choice already in den.
                bool raise=z>peak[h];
                float change=expf(-fabsf(z-peak[h]));
                float carry=raise?change:1.f;
                float weight=raise?1.f:change;
                acc[h]=acc[h]*carry+v*weight;
                den[h]=den[h]*carry+weight;
                peak[h]=fmaxf(peak[h],z);
            }
        }
        if(back){
            dyt.x+=dz_t*kt.x;dyt.y+=dz_t*kt.y;
            dym.x+=dz_m*m0.x;dym.y+=dz_m*m0.y;
            dym.z+=dz_m*m1.x;dym.w+=dz_m*m1.y;
        }
    }
    if(back){
        reinterpret_cast<float2*>(p.dy+i*192)[lane]=dyt;
        reinterpret_cast<float4*>(p.dy+i*192+64)[lane]=dym;
    }
    #pragma unroll
    for(int h=0;h<4;++h){
        int a=i*4+h;
        if(back){
            float dt=sum<8>(dct[h]),dm=sum<2>(dcm[h]);
            if(!(lane&7))p.dc[a*20+tt]=dt;
            if(!(lane&1))p.dc[a*20+4+mm]=dm;
            if(lane==0){
                p.df[a]=df[h];
                p.de[a]=-expf(peak[h]-logz[h])*total[h];
            }
            if(seen)p.dw[a*wide+col]=attr?acc[h]:0.f;
        }else{
            if(lane==0)p.stats[a]=peak[h]+logf(den[h]);
            if(lane<16)p.out[a*16+lane]=acc[h]/den[h];
            if(seen)p.seen[a*wide+col]=acc[h]/den[h];
        }
    }
}
extern "C" __global__ void read_grid(Args p){read_cell<false,false>(p);}
extern "C" __global__ void read_camera(Args p){read_cell<true,false>(p);}
extern "C" __global__ void diff_grid(Args p){read_cell<false,true>(p);}
extern "C" __global__ void diff_camera(Args p){read_cell<true,true>(p);}
