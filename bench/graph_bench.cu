/* =============================================================================
 *  graph_bench.cu  --  correctness + A/B perf for the inference CUDA-graph path.
 *
 *  The run_colab.sh equivalence gate exercises StepTrain, NOT the opt-in
 *  single-sphere inference graph path (CUNXON_CTX_ENABLE_STEP_GRAPH). This probe
 *  validates that path directly:
 *    (1) CORRECTNESS: run the same inputs/seed through a direct context and a
 *        graph context; the direct-vs-graph divergence must stay within the
 *        engine's own direct-vs-direct FP-atomic noise floor.
 *    (2) PERF: interleaved paired timing of StepInfer, graph vs direct.
 *
 *  Build (link against the static lib, like run_colab does for equiv_bench):
 *    nvcc -std=c++14 -O3 --use_fast_math -arch=sm_75 -I<repo>/include \
 *         graph_bench.cu <lib>/libcunxon_static.a -lcurand -o graph_bench
 * ============================================================================= */
#include "cuNxon.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#define OK(call) do{ cunxonStatus_t _s=(call); if(_s!=CUNXON_OK){ \
    std::fprintf(stderr,"FAIL %s:%d %s -> %s\n",__FILE__,__LINE__,#call, \
        cunxonGetStatusString(_s)); std::exit(2);} }while(0)

struct Lcg { uint64_t s; float next(){ s=s*6364136223846793005ULL+1442695040888963407ULL;
    return ((uint32_t)(s>>32)/2147483648.0f)-1.0f; } };

static double now_ms(){ return std::chrono::duration<double,std::milli>(
    std::chrono::high_resolution_clock::now().time_since_epoch()).count(); }

static void mk_params(cunxonNetworkParameters_t& p,int n_in,int n_hid,int n_out){
    cunxonGetDefaultParameters(&p);
    p.num_input_neurons=n_in; p.num_hidden_neurons=n_hid; p.num_output_neurons=n_out;
    p.random_seed_offset=0;
}
static cunxonNetwork_t build(cunxonContext_t ctx,int n_in,int n_hid,int n_out){
    cunxonNetwork_t net; OK(cunxonNetworkCreate(ctx,&net,"gb"));
    cunxonNetworkParameters_t p; mk_params(p,n_in,n_hid,n_out);
    int sid=-1; OK(cunxonNetworkAddSphere(net,"S0",CUNXON_SPHERE_SENSORY,&p,&sid));
    std::vector<int> pin(n_in),pout(n_out);
    for(int i=0;i<n_in;++i) pin[i]=i;
    for(int i=0;i<n_out;++i) pout[i]=i;
    OK(cunxonNetworkSetSphereInterface(net,sid,pin.data(),n_in,nullptr,0,
                                       pout.data(),n_out,pout.data(),n_out));
    OK(cunxonNetworkFinalize(net));
    return net;
}
/* run S infer steps with a fixed input seed; optionally snapshot U at the end */
static double run_infer(cunxonContext_t ctx,cunxonNetwork_t net,int sid,int n_in,
                        int S,int warmup,uint64_t in_seed,std::vector<float>* U_out){
    std::vector<float> in(n_in,0.f); const float* exti[1]={in.data()};
    Lcg lcg{in_seed};
    for(int t=0;t<warmup;++t){ for(int i=0;i<n_in;++i) in[i]=lcg.next();
        OK(cunxonNetworkStepInfer(net,exti,1.0f)); }
    OK(cunxonContextSync(ctx));
    double t0=now_ms();
    for(int t=0;t<S;++t){ for(int i=0;i<n_in;++i) in[i]=lcg.next();
        OK(cunxonNetworkStepInfer(net,exti,1.0f)); }
    OK(cunxonContextSync(ctx));
    double t1=now_ms();
    if(U_out){ int n=0; OK(cunxonSphereSnapshot(net,sid,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,&n));
        U_out->resize(n); OK(cunxonSphereSnapshot(net,sid,U_out->data(),nullptr,nullptr,nullptr,nullptr,nullptr,&n)); }
    return 1000.0*S/(t1-t0);
}
static float maxabsdiff(const std::vector<float>&a,const std::vector<float>&b){
    float m=0; size_t n=std::min(a.size(),b.size());
    for(size_t i=0;i<n;++i) m=std::max(m,std::fabs(a[i]-b[i])); return m;
}
static double median(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }

int main(int argc,char**argv){
    int n_in =(argc>1)?std::atoi(argv[1]):8;
    int n_hid=(argc>2)?std::atoi(argv[2]):256;
    int n_out=(argc>3)?std::atoi(argv[3]):8;
    int S    =(argc>4)?std::atoi(argv[4]):800;
    int REPS =(argc>5)?std::atoi(argv[5]):15;
    const uint64_t SEED=12345, INSEED=0x9E3779B97F4A7C15ULL;
    printf("=== graph_bench: inference CUDA-graph path (single sphere %d/%d/%d) ===\n",n_in,n_hid,n_out);

    /* ---- (1) correctness: direct-vs-graph <= direct-vs-direct noise floor ---- */
    {
        const int NS=60;
        cunxonContext_t cA,cB,cC;
        OK(cunxonCreateContext(&cA,0,SEED,0));                            /* direct */
        OK(cunxonCreateContext(&cB,0,SEED,0));                            /* direct (noise) */
        OK(cunxonCreateContext(&cC,0,SEED,CUNXON_CTX_ENABLE_STEP_GRAPH)); /* graph  */
        cunxonNetwork_t nA=build(cA,n_in,n_hid,n_out);
        cunxonNetwork_t nB=build(cB,n_in,n_hid,n_out);
        cunxonNetwork_t nC=build(cC,n_in,n_hid,n_out);
        std::vector<float> uA,uB,uC;
        run_infer(cA,nA,0,n_in,NS,0,INSEED,&uA);
        run_infer(cB,nB,0,n_in,NS,0,INSEED,&uB);
        run_infer(cC,nC,0,n_in,NS,0,INSEED,&uC);
        float noise=maxabsdiff(uA,uB), gdiv=maxabsdiff(uA,uC);
        float scale=0; for(float x:uA) scale=std::max(scale,std::fabs(x)); scale+=1e-30f;
        bool okc = gdiv <= 4.f*noise + 1e-5f*scale;
        printf("  correctness: direct|direct noise=%.3e  direct|graph=%.3e  (|U|=%.3e)  => %s\n",
               noise,gdiv,scale, okc?"EQUIVALENT":"DIVERGENT");
        cunxonNetworkDestroy(nA);cunxonNetworkDestroy(nB);cunxonNetworkDestroy(nC);
        cunxonDestroyContext(cA);cunxonDestroyContext(cB);cunxonDestroyContext(cC);
        if(!okc){ printf("  graph path is NOT numerically equivalent -- aborting perf.\n"); return 1; }
    }

    /* ---- (2) perf: interleaved paired, graph vs direct ---- */
    cunxonContext_t cD,cG;
    OK(cunxonCreateContext(&cD,0,SEED,0));
    OK(cunxonCreateContext(&cG,0,SEED,CUNXON_CTX_ENABLE_STEP_GRAPH));
    cunxonNetwork_t nD=build(cD,n_in,n_hid,n_out), nG=build(cG,n_in,n_hid,n_out);
    run_infer(cD,nD,0,n_in,200,0,INSEED,nullptr);     /* warm */
    run_infer(cG,nG,0,n_in,200,0,INSEED,nullptr);
    std::vector<double> rd,rg,ratios; int gwins=0;
    for(int r=0;r<REPS;++r){
        double d =run_infer(cD,nD,0,n_in,S,0,INSEED,nullptr);   /* adjacent -> drift cancels */
        double g =run_infer(cG,nG,0,n_in,S,0,INSEED,nullptr);
        rd.push_back(d); rg.push_back(g); ratios.push_back(g/d); if(g>d)++gwins;
    }
    printf("  perf (StepInfer, reps=%d x %d steps): direct=%.0f st/s  graph=%.0f st/s  ratio*=%.3fx  g-wins=%d/%d\n",
           REPS,S,median(rd),median(rg),median(ratios),gwins,REPS);
    printf("  *ratio = median per-rep graph/direct (paired, drift-cancelling). >1 => graph faster.\n");
    cunxonNetworkDestroy(nD);cunxonNetworkDestroy(nG);
    cunxonDestroyContext(cD);cunxonDestroyContext(cG);
    return 0;
}
