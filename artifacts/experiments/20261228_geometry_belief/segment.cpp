// Inference only, on the CPU. Evaluate one contiguous candidate list at a time.
// Matches AW1.6 processor.recall with no graph, no updates in flight, and SP.PAIR per candidate.
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" int segmented(int qcount, int heads, int parts, int things, int width,
                         int dl, int dm, int dv, int pair, int aux, int cells, int nsrc,
                         int slots, int capacity,
                         const float *y, const float *weights, const float *fresh,
                         const float *none, const float *lie, const float *key,
                         const float *kin, const float *val,
                         const int32_t *source, const int32_t *where, const int32_t *spans,
                         const float *way, const float *quality, float *answer, float *seen) {
    if (cells<=0 || things<=0 || parts<=things || aux<pair+2 || width!=dl+dm
        || dl%things || dm%(parts-things) || slots!=cells*capacity) return -1;
    std::vector<float> score, logage, hi(heads), den(heads), agg(parts);
    int d1=dl/things,d2=dm/(parts-things);
    for (int i=0;i<qcount;i++){
        int a=spans[2*i], n=spans[2*i+1], f=where[i/cells];
        if (n<0 || a<0 || a>nsrc || n>nsrc-a) return -2;
        if (!n) continue;
        score.resize(n*heads);
        logage.resize(n);
        float last=std::numeric_limits<float>::infinity();
        for(int j=0;j<n;j++){
            if (source[a+j]<0 || source[a+j]>=slots) return -3;
            float age=std::log(float(std::max(1,f-source[a+j]/cells)));
            logage[j]=age;
            last=std::min(last,age);
        }
        for (int h=0;h<heads;h++) hi[h]=none[i*heads+h];
        const float *look=y+i*width;
        for(int j=0;j<n;j++){
            int src=source[a+j], row=src/cells;
            const float *info=way+(a+j)*pair;
            for(int u=0;u<parts;u++){
                const bool first=u<things;
                int k=first?u*d1:(u-things)*d2;
                const float *x=(first?look:look+dl)+k;
                const float *v=(first?key+src*dl:kin+row*dm)+k;
                int d=first?d1:d2;
                float dot=0;
                #pragma omp simd reduction(+:dot)
                for(int e=0;e<d;e++) dot+=x[e]*v[e];
                agg[u]=dot;
            }
            for(int h=0;h<heads;h++){
                const int pos=i*heads+h;
                const float *w=weights+pos*parts, *q=lie+pos*aux;
                float r=0,s=0;
                for(int u=0;u<parts;u++) r+=agg[u]*w[u];
                for(int u=0;u<pair;u++) s+=q[u]*info[u];
                s+=q[pair]; s+=q[pair+1]*logage[j];
                float t=((r+s)-(logage[j]-last)*fresh[pos])+quality[row];
                score[j*heads+h]=t;
                hi[h]=std::max(hi[h],t);
            }
        }
        for(int h=0;h<heads;h++) den[h]=0;
        for(int j=0;j<n;j++){
            const float *v=val+source[a+j]*dv, *info=way+(a+j)*pair;
            for(int h=0;h<heads;h++){
                int slot=i*heads+h;
                float *z=answer+slot*dv, *b=seen+slot*aux;
                float w=std::exp(score[j*heads+h]-hi[h]);
                den[h]+=w;
                #pragma omp simd
                for(int u=0;u<dv;u++) z[u]+=v[u]*w;
                for(int u=0;u<pair;u++) b[u]+=info[u]*w;
                b[pair]+=w; b[pair+1]+=w*logage[j];
            }
        }
        for(int h=0;h<heads;h++){
            int pos=i*heads+h;
            float scale=den[h]+std::exp(none[pos]-hi[h]);
            if (!std::isfinite(scale)||scale<=0) return -4;
            float *z=answer+pos*dv, *b=seen+pos*aux;
            #pragma omp simd
            for(int u=0;u<dv;u++) z[u]/=scale;
            for(int u=0;u<pair+2;u++) b[u]/=scale;
        }
    }
    return 0;
}
