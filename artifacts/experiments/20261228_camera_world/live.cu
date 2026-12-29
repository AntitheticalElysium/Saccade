// Inference-only version of the three current location questions.
// B independent lanes, two questions regarding 12 current surfaces.
// Use the same state and analytic equations as the training reference.
#include "../20261228_maze_clock/walk3.cu"

INLINE Vec scale3(float w,Vec x){
    return {w*x.v[0],w*x.v[1],w*x.v[2]};
}
INLINE Mat scale9(float w,Mat x){
    #pragma unroll
    for(int j=0;j<9;j++)x.v[j]*=w;
    return x;
}
INLINE float dot3(Vec x){return x.v[0]*x.v[0]+x.v[1]*x.v[1]+x.v[2]*x.v[2];}
INLINE Vec rotatev(Vec x,float c,float s){
    return {c*x.v[0]-s*x.v[1],s*x.v[0]+c*x.v[1],x.v[2]};
}
INLINE Vec motion(Vec u,float a){
    return rotatev(u,cosf(a),sinf(a));
}
INLINE float sum32(float x){
    #pragma unroll
    for (int k=16;k>0;k>>=1)x+=__shfl_xor_sync(0xffffffffu,x,k);
    return x;
}
INLINE Mat jac(Vec d){return {1.f,0.f,-d.v[1],0.f,1.f,d.v[0],0.f,0.f,1.f};}
INLINE Vec growth(const float* n,Vec u){
    float d=u.v[0]*u.v[0]+u.v[1]*u.v[1], r=sqrtf(d+1.e-9f)*.05f;
    float v=n[0]+n[1]*d+n[2]*r;
    return {v,v,n[3]+n[4]*r+n[5]*u.v[2]*u.v[2]};
}
INLINE Vec initQ(){return {.0004f,.0004f,.00001f};}

ENTRY void predict(const Vec* X,const Mat* P,const Vec* step,const bool* first,const float* var,Vec* U,Mat* S){
    int b=blockIdx.x;
    Vec x=X[b*4],d=motion(step[b],x.v[2]);
    Mat A=jac(d);
    U[b]=first[b]?Vec{}:x+d;
    S[b]=first[b]?diag(initQ()):A*P[b*4]*tr(A)+diag(growth(var,step[b]));
}

ENTRY void points(const Vec* X,const Mat* P,const Vec* Rel,const float* Reach,Vec* Y,float* H){
    int b=blockIdx.x,c=threadIdx.x;
    if(c>=12)return;
    int i=b*12+c;
    Vec x=X[b],r=Rel[i];
    Mat p=P[b];
    Y[i]=motion(r,x.v[2])+Vec{x.v[0],x.v[1],0.f};
    float z=sqrtf(dot3(r));
    #pragma unroll
    for(int j=0;j<2;++j){
        const float* v=Reach+3*j;
        H[i*2+j]=.5f/(v[0]+v[1]*(z*z)+v[2]*.5f*(p.v[0]+p.v[4]));
    }
}

ENTRY void proof(const Vec* X,const Mat* P,const Vec* Rel,const Vec* Y,const float* H,const bool* On,
        const float* Stats,const Vec* Step,const float* W1,const float* A1,const float* W2,const float* A2,
        Vec* B,Mat* L,float* Fields){
    int which=blockIdx.x,b=which/2,h=which%2,c=threadIdx.x/32,lane=threadIdx.x%32;
    int i=b*12+c;
    Vec x=X[b], arm=Y[i]-Vec{x.v[0],x.v[1],0.f};
    const float* t=Stats+(i*2+h)*10;
    float found=t[0],ux=t[1],uy=t[2];
    float mx=t[4]-ux*ux,my=t[5]-uy*uy,mxy=t[6]-ux*uy;
    float mid=.5f*(mx+my),half_diff=.5f*(mx-my);
    float extent=.5f/H[i*2+h];
    float gap=sqrtf(half_diff*half_diff+mxy*mxy+1.e-6f*(extent*extent));
    float g1=fmaxf(0.f,1.f-(mid+gap)/extent);
    float g2=fmaxf(0.f,1.f-(mid-gap)/extent);
    float dx=ux-Y[i].v[0],dy=uy-Y[i].v[1],dz=t[3]-Y[i].v[2];
    float xy=sqrtf(dx*dx+dy*dy),radius=sqrtf(extent);
    float feature[9]={found,t[9],logf(extent),logf(sqrtf(dot3(Rel[i]))),t[7]/5.f,t[8],
                      fminf(3.f,mid/extent),xy/radius,fabsf(dz)/radius};
    float a=A1[lane];
    #pragma unroll
    for(int d=0;d<9;++d)a+=W1[9*lane+d]*feature[d];
    float z=sum32(W2[lane]*a*.5f*(1.f+erff(a*.70710678118655f)))+A2[0];
    bool active=On[i];
    float mass=active?found:0.f;
    float w=mass*(z>20.f?z:log1pf(expf(z)))/extent;
    float av=.5f*(g1+g2),diff=(g1-g2)/(2.f*gap);
    float xx=w*(av+diff*half_diff),yy=w*(av-diff*half_diff),cross=w*diff*mxy;
    float jx=-arm.v[1], jy=arm.v[0], tx=xx*jx+cross*jy,ty=cross*jx+yy*jy;
    __shared__ float tmp[12][16];
    if(!lane){
        float v[15]={w*dx,w*dy,w*(dx*jx+dy*jy),xx,yy,cross,tx,ty,tx*jx+ty*jy,
            mass,mass*t[9],mass*t[7],mass*t[8],mass*xy,active?1.f:0.f};
        #pragma unroll
        for(int d=0;d<15;d++)tmp[c][d]=v[d];
    }
    __syncthreads();
    if(c==0){
        if(lane<15){
            float s=0.f;
            #pragma unroll
            for(int d=0;d<12;d++)s+=tmp[d][lane];
            tmp[0][lane]=s;
        }
        __syncwarp();
        float *f=tmp[0];
        Mat q={f[3],f[5],f[6],f[5],f[4],f[7],f[6],f[7],f[8]};
        Vec rhs={f[0],f[1],f[2]};
        if(!lane){B[which]=rhs; L[which]=q;}
        Mat prior=P[b];
        Vec offset=motion(inv(q+inv(prior))*rhs,-x.v[2]);
        float* reply=Fields+27*b+11*h;
        float denom=fmaxf(f[9],1.e-3f);
        if(!lane){
            reply[0]=f[9]/fmaxf(f[14],1.f);
            reply[1]=f[10]/denom;reply[2]=f[11]/denom/5.f;
            reply[3]=f[12]/denom;reply[4]=f[13]/denom;
            #pragma unroll
            for(int j=0;j<3;++j){
                float v=fabsf(offset.v[j]);
                reply[5+j]=fminf(v,4.f);
                reply[8+j]=log1pf(fminf(v/sqrtf(prior.v[4*j]),20.f));
            }
            if(!h){
                reply[22]=Step[b].v[0];reply[23]=Step[b].v[1];reply[24]=Step[b].v[2];
                reply[25]=logf(fmaxf(.5f*(prior.v[0]+prior.v[4]),1.e-12f))*.25f;
                reply[26]=logf(fmaxf(prior.v[8],1.e-12f))*.25f;
            }
        }
    }
}

ENTRY void adjust(const Vec* X,const Mat* P,const Vec* U,const Vec* At,const bool* First,
    const float* Var,const Vec* B,const Mat* L,const float* Guess,Vec* Point,Mat* Cov,float* Reply,Vec* Prior,Mat* Uncertainty,int stage){
    int i=blockIdx.x;
    int earlier=4*i+stage;
    Vec a=X[earlier],x=X[earlier+1],u=U[i],at=At[i];
    Vec v=motion(u,a.v[2]);
    Mat T=jac(v);
    Vec raw=x+motion(u,x.v[2]);
    Vec shift=(a+v-at)+(T*(x-a));
    Vec n=growth(Var,u);
    const float* g=Guess+4*i;
    float u0=1.f/(1.f+expf(3.f-g[0])),u1=1.f/(1.f+expf(3.f-g[1]));
    float plus=log1pf(expf(g[2]-5.f)),spin=log1pf(expf(g[3]-5.f));
    n=n+Vec{plus*plus,plus*plus,spin*spin*.05f};
    Mat S=sym(T*P[earlier+1]*tr(T)+diag(n));
    if(First[i]){
        raw=Vec{};shift=Vec{};S=diag(initQ());
    }
    Mat A=scale9(u0,L[i*2])+scale9(u1,L[i*2+1]);
    Vec b=scale3(u0,B[i*2])+scale3(u1,B[i*2+1]);
    Mat V=sym(inv(eye()+S*A)*S);
    Vec r=at+(shift+V*(b-A*shift));
    Point[i]=r;Cov[i]=V;Prior[i]=at+shift;Uncertainty[i]=S;
    Vec off=motion(r-raw,-raw.v[2]);
    #pragma unroll
    for(int j=0;j<3;j++){
        Reply[i*6+j]=off.v[j];
        Reply[i*6+3+j]=.25f*logf(fmaxf(V.v[4*j],1.e-10f));
    }
}
