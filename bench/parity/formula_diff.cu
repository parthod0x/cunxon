/* =============================================================================
 *  formula_diff.cu  --  Phase-A deterministic-math differential (cuNxon vs ref)
 *
 *  Self-contained: needs only the CUDA runtime (no cuNxon lib, no cuRAND, no
 *  network/topology/RNG). It runs, side by side in compiled DEVICE code, the
 *  cuNxon-kernel formula and the MultiNeuraxon2.py reference formula for each
 *  candidate divergence, on an identical controlled input, and prints both
 *  trajectories + the max divergence. This isolates the ARITHMETIC divergence
 *  from the engine's intrinsic FP-atomic nondeterminism (which a full-network
 *  run cannot, since cuNxon is not bit-reproducible).
 *
 *  Each side is transcribed VERBATIM from source with a file:line citation so
 *  the comparison is auditable.
 *
 *  Build & run (Colab T4 = sm_75):
 *      nvcc -std=c++14 -arch=sm_75 formula_diff.cu -o formula_diff && ./formula_diff
 * ============================================================================= */
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>

#define CK(call) do{ cudaError_t e=(call); if(e!=cudaSuccess){ \
    printf("CUDA error %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); return 2;}}while(0)

__device__ __forceinline__ float dev_sigmoid(float x){           // cuNxon_kernels.cu:31
    if (x>=0.f){ float e=__expf(-x); return 1.f/(1.f+e);} else { float e=__expf(x); return e/(1.f+e);} }

/* ---- Defaults from MultiNeuraxon2.py NetworkParameters --------------------- */
#define ADAPT_TAU   100.0f
#define AUTOR_TAU   200.0f
#define DT          1.0f
#define K_DSN       4
#define DSN_BIAS    0.0f

/* =============================================================================
 *  F1 — adaptation & autoreceptor leak+drive, N steps on a fixed spike train.
 *    cuNxon_kernels.cu:670-671:
 *        adaptation   += (-adaptation/tau   + |s|)*dt
 *        autoreceptor += (-autoreceptor/tau + |s|)*dt        (ABS)
 *    MultiNeuraxon2.py Neuraxon.update:
 *        adaptation   += (dt/tau)*(-adaptation   + 0.1*|s|)
 *        autoreceptor += (dt/tau)*(-autoreceptor + 0.2* s )  (SIGNED)
 * ============================================================================= */
__global__ void k_f1(const int* s, int n, float* a_cu, float* a_rf,
                                          float* r_cu, float* r_rf){
    float acu=0.f, arf=0.f, rcu=0.f, rrf=0.f;
    for(int t=0;t<n;++t){
        float sv=(float)s[t], sa=fabsf(sv);
        acu += (-acu/ADAPT_TAU + sa)*DT;                 // cuNxon
        arf += (DT/ADAPT_TAU)*(-arf + 0.1f*sa);          // reference
        rcu += (-rcu/AUTOR_TAU + sa)*DT;                 // cuNxon (abs)
        rrf += (DT/AUTOR_TAU)*(-rrf + 0.2f*sv);          // reference (signed)
        a_cu[t]=acu; a_rf[t]=arf; r_cu[t]=rcu; r_rf[t]=rrf;
    }
}

/* =============================================================================
 *  F4 — DSN causal-conv alpha_t, N steps on a fixed raw-input stream.
 *    Default triangular kernel [1,2,3,4]/10  (cuNxon.cu:487 and py __post_init__).
 *    cuNxon ring (cuNxon_kernels.cu:523-535): head=(head+1)%K; buf[head]=x;
 *        conv=bias+ Σ_k kernel[k]*buf[(head-k+K)%K]   -> kernel[0] * NEWEST
 *    reference (_compute_dsn_alpha): pop(0)/append(x);
 *        conv=bias+ Σ_k kernel[k]*buf[k]              -> kernel[0] * OLDEST
 *    both: alpha = sigmoid(-conv)
 * ============================================================================= */
__global__ void k_f4(const float* x, int n, const float* kern,
                     float* al_cu, float* al_rf, float* cv_cu, float* cv_rf){
    float bufc[K_DSN]={0,0,0,0};  int head=0;      // cuNxon ring
    float bufr[K_DSN]={0,0,0,0};                   // reference list (idx0=oldest)
    for(int t=0;t<n;++t){
        /* cuNxon ring */
        head=(head+1)%K_DSN; bufc[head]=x[t];
        float cc=DSN_BIAS;
        for(int k=0;k<K_DSN;++k){ int ib=(head-k+K_DSN)%K_DSN; cc+=kern[k]*bufc[ib]; }
        /* reference list shift */
        for(int k=0;k<K_DSN-1;++k) bufr[k]=bufr[k+1];
        bufr[K_DSN-1]=x[t];
        float cr=DSN_BIAS;
        for(int k=0;k<K_DSN;++k) cr+=kern[k]*bufr[k];
        cv_cu[t]=cc; cv_rf[t]=cr;
        al_cu[t]=dev_sigmoid(-cc); al_rf[t]=dev_sigmoid(-cr);
    }
}

int main(){
    printf("=== cuNxon vs MultiNeuraxon2.py — deterministic-math differential (device code) ===\n\n");

    const int N=24;
    int   s_h[N];   for(int t=0;t<N;++t){ int p[6]={1,1,0,-1,-1,0}; s_h[t]=p[t%6]; }
    float x_h[N];   for(int t=0;t<N;++t) x_h[t]=0.5f*sinf(0.7f*t)+0.2f*((t%5)-2); /* arbitrary drive */
    float kern_h[K_DSN]; { float z=0; for(int k=0;k<K_DSN;++k){kern_h[k]=k+1.f; z+=kern_h[k];} for(int k=0;k<K_DSN;++k) kern_h[k]/=z; }

    int*   s_d;  float *acu,*arf,*rcu,*rrf,*x_d,*kd,*alc,*alr,*cvc,*cvr;
    CK(cudaMalloc(&s_d,N*sizeof(int)));
    CK(cudaMalloc(&acu,N*4)); CK(cudaMalloc(&arf,N*4)); CK(cudaMalloc(&rcu,N*4)); CK(cudaMalloc(&rrf,N*4));
    CK(cudaMalloc(&x_d,N*4)); CK(cudaMalloc(&kd,K_DSN*4));
    CK(cudaMalloc(&alc,N*4)); CK(cudaMalloc(&alr,N*4)); CK(cudaMalloc(&cvc,N*4)); CK(cudaMalloc(&cvr,N*4));
    CK(cudaMemcpy(s_d,s_h,N*sizeof(int),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x_d,x_h,N*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(kd,kern_h,K_DSN*4,cudaMemcpyHostToDevice));

    k_f1<<<1,1>>>(s_d,N,acu,arf,rcu,rrf);
    k_f4<<<1,1>>>(x_d,N,kd,alc,alr,cvc,cvr);
    CK(cudaDeviceSynchronize());

    float acu_h[N],arf_h[N],rcu_h[N],rrf_h[N],alc_h[N],alr_h[N],cvc_h[N],cvr_h[N];
    CK(cudaMemcpy(acu_h,acu,N*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(arf_h,arf,N*4,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rcu_h,rcu,N*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(rrf_h,rrf,N*4,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(alc_h,alc,N*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(alr_h,alr,N*4,cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cvc_h,cvc,N*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(cvr_h,cvr,N*4,cudaMemcpyDeviceToHost));

    printf("F1 adaptation (tau=100) & autoreceptor (tau=200), spike train {1,1,0,-1,-1,0}...\n");
    printf("  step |   adapt_cuNxon  adapt_ref    ratio |  autor_cuNxon  autor_ref\n");
    float amax=0,rmax=0;
    for(int t=0;t<N;++t){
        float ar = (arf_h[t]!=0)? acu_h[t]/arf_h[t] : 0;
        amax=fmaxf(amax,fabsf(acu_h[t]-arf_h[t])); rmax=fmaxf(rmax,fabsf(rcu_h[t]-rrf_h[t]));
        if(t<6||t==N-1) printf("  %4d | %12.5f %10.5f %8.1fx | %12.5f %10.5f\n",
                               t,acu_h[t],arf_h[t],ar,rcu_h[t],rrf_h[t]);
    }
    printf("  => F1 max|adapt_cuNxon-adapt_ref| = %.4f ; max|autor diff| = %.4f  (expect LARGE)\n\n",amax,rmax);

    printf("F4 DSN causal-conv alpha_t, triangular kernel [0.1,0.2,0.3,0.4]...\n");
    printf("  step |   x_t   |  conv_cuNxon  conv_ref  |  alpha_cuNxon  alpha_ref\n");
    float cvmax=0,almax=0;
    for(int t=0;t<N;++t){
        cvmax=fmaxf(cvmax,fabsf(cvc_h[t]-cvr_h[t])); almax=fmaxf(almax,fabsf(alc_h[t]-alr_h[t]));
        if(t<8||t==N-1) printf("  %4d | %7.3f | %11.5f %9.5f | %12.5f %10.5f\n",
                               t,x_h[t],cvc_h[t],cvr_h[t],alc_h[t],alr_h[t]);
    }
    printf("  => F4 max|conv diff| = %.4f ; max|alpha diff| = %.4f  (expect NONZERO: kernel time-reversed)\n\n",cvmax,almax);

    printf("F2/F3 (single-step numeric demo of the membrane/complement target):\n");
    { float D_scaled=0.8f,g_NA=1.1f,ext=0.5f,osc=0.25f,adapt=0.4f,spont=0.0f,alpha=0.6f,U=0.3f;
      float raw_in=g_NA*D_scaled+ext+osc-adapt+spont;
      float U_cu=alpha*U+(1-alpha)*(g_NA*D_scaled);   // cuNxon_kernels.cu:577
      float U_rf=alpha*U+(1-alpha)*raw_in;            // py: state=alpha*state+(1-alpha)*raw_input
      printf("  raw_in=%.4f  U_cuNxon(target=g_NA*D_scaled)=%.4f  U_ref(target=raw_in)=%.4f  diff=%.4f\n",
             raw_in,U_cu,U_rf,fabsf(U_cu-U_rf));
      float phi_cu=tanhf(0.5f*D_scaled+0.0f), phi_rf=tanhf(0.5f*raw_in+0.0f);
      printf("  CTSN phi: cuNxon(uses D_raw)=%.4f  ref(uses raw_input)=%.4f  diff=%.4f\n\n",
             phi_cu,phi_rf,fabsf(phi_cu-phi_rf)); }

    printf("Interpretation: nonzero F1/F4 divergences in compiled device code confirm the\n");
    printf("source findings are real arithmetic divergences, not transcription error. See PARITY.md.\n");
    return 0;
}
