// Three-dimensional linearized state (two coordinates and heading).
// One independent walk per worker. The operations agree with the sequential
// equations of PLACE.md. The same source runs on a CPU in the derivative test.
#include <cmath>
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#define ENTRY extern "C" __global__
#define EACH for(int g=blockIdx.x*blockDim.x+threadIdx.x;g<N;g+=blockDim.x*gridDim.x)
#else
#define INLINE inline
#define ENTRY extern "C"
#define EACH for(int g=0;g<N;++g)
#endif
struct Vec {float v[3];};
struct Mat {float v[9];};
static_assert(sizeof(Vec)==12 && sizeof(Mat)==36);
INLINE Mat eye(){return {1,0,0,0,1,0,0,0,1};}
template<typename T> INLINE T operator+(T a,T b){
    #pragma unroll
    for(int i=0;i<int(sizeof(T)/4);++i)a.v[i]+=b.v[i];
    return a;
}
template<typename T> INLINE T operator-(T a,T b){
    #pragma unroll
    for(int i=0;i<int(sizeof(T)/4);++i)a.v[i]-=b.v[i];
    return a;
}
INLINE Mat tr(Mat a){
    return {a.v[0],a.v[3],a.v[6],a.v[1],a.v[4],a.v[7],a.v[2],a.v[5],a.v[8]};
}
INLINE Mat sym(Mat a){
    float x=(a.v[1]+a.v[3])*.5f, y=(a.v[2]+a.v[6])*.5f,z=(a.v[5]+a.v[7])*.5f;
    return {a.v[0],x,y,x,a.v[4],z,y,z,a.v[8]};
}
INLINE Mat outer(Vec a,Vec b){
    Mat r;
    #pragma unroll
    for(int i=0;i<9;++i)r.v[i]=a.v[i/3]*b.v[i%3];
    return r;
}
INLINE Mat diag(Vec a){return {a.v[0],0,0,0,a.v[1],0,0,0,a.v[2]};}
INLINE Vec diagonal(Mat a){return {a.v[0],a.v[4],a.v[8]};}
INLINE Mat operator*(Mat a,Mat b){
    Mat r={};
    #pragma unroll
    for(int i=0;i<9;++i){
        #pragma unroll
        for(int k=0;k<3;++k)r.v[i]+=a.v[i/3*3+k]*b.v[k*3+i%3];
    }
    return r;
}
INLINE Vec operator*(Mat a,Vec b){
    Vec r={};
    #pragma unroll
    for(int i=0;i<9;++i)r.v[i/3]+=a.v[i]*b.v[i%3];
    return r;
}
INLINE Mat inv(Mat m){
    float *x=m.v;
    Mat u={x[4]*x[8]-x[5]*x[7], x[2]*x[7]-x[1]*x[8], x[1]*x[5]-x[2]*x[4],
           x[5]*x[6]-x[3]*x[8], x[0]*x[8]-x[2]*x[6], x[2]*x[3]-x[0]*x[5],
           x[3]*x[7]-x[4]*x[6], x[1]*x[6]-x[0]*x[7], x[0]*x[4]-x[1]*x[3]};
    float recip=1.f/(x[0]*u.v[0]+x[1]*u.v[3]+x[2]*u.v[6]);
    #pragma unroll
    for(int i=0;i<9;++i)u.v[i]*=recip;
    return u;
}
// A, c are fixed linearization points in this experiment.
// The transition uncertainty q, new evidence b and information L learn.
ENTRY void advance(const Mat* A,const Vec* c,const Vec* q,const Vec* b,const Mat* L,const Mat* start,Vec* saved, Mat* P,Vec* offset,Mat* cov,int N,int T){
    EACH{
        Vec e={};
        Mat S=start[g];
        for(int i=g*T;i<(g+1)*T;i++){
            Vec a=A[i]*e+c[i];
            Mat U=sym(A[i]*S*tr(A[i])+diag(q[i]));
            S=sym(inv(eye()+U*L[i])*U);
            e=a+S*(b[i]-L[i]*a);
            saved[i]=e;P[i]=S;offset[i]=a;cov[i]=U;
        }
    }
}
ENTRY void credit(const Mat* A,const Vec* b,const Mat* L,const Mat* P,const Vec* offset,
                  const Vec* dE,const Mat* dP,const Vec* dO,const Mat* dU,
                  Vec* dQ,Vec* dB,Mat* dL,Mat* dS,int N,int T){
    EACH{
        Vec e={};
        Mat K={};
        for(int i=g*T+T-1;i>=g*T;i--){
            Vec r=e+dE[i],a=offset[i],w=b[i]-L[i]*a;
            Mat S=P[i];
            Vec v=S*r;
            Mat H=sym(K+dP[i]+outer(r,w)), J=eye()-S*L[i];
            Mat G=sym(dU[i]+tr(J)*H*J);
            dQ[i]=diagonal(G); dB[i]=v;
            dL[i]=Mat{}-outer(v,a)-S*H*S;
            e=tr(A[i])*(r-tr(L[i])*v+dO[i]);
            K=tr(A[i])*G*A[i];
        }
        dS[g]=K;
    }
}
ENTRY void settle(const Mat* A,const Vec* x,const Mat* P,const Vec* prior,const Mat* cov,
                  Vec* y,Mat* V,int N,int T){
    EACH{
        int last=(g+1)*T-1;
        Vec a=x[last];
        Mat u=P[last];
        y[last]=a; V[last]=u;
        for(int i=last-1;i>=g*T;i--){
            Mat gain=P[i]*tr(A[i+1])*inv(cov[i+1]);
            a=x[i]+gain*(a-prior[i+1]);
            u=sym(P[i]+gain*(u-cov[i+1])*tr(gain));
            y[i]=a; V[i]=u;
        }
    }
}
