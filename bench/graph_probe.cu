/* =============================================================================
 *  graph_probe.cu  --  measure the reclaimable launch overhead of a CUDA graph
 *                      for a cuNxon-step-SHAPED workload (B4 headroom probe).
 *
 *  cuNxon's per-step forward pipeline is ~12 kernel launches over small
 *  (few-hundred-element) buffers. A CUDA graph replays that fixed launch
 *  sequence with one host call instead of N, removing per-launch CPU dispatch
 *  overhead and tightening back-to-back scheduling. This probe reproduces that
 *  SHAPE -- L light kernels per "step" over an n-element buffer -- and times
 *  S steps two ways: direct per-launch vs captured-graph replay, interleaved
 *  so shared-GPU drift cancels in the per-rep ratio. It answers, honestly and
 *  without touching the engine, how much wall-clock a graph can reclaim here.
 *
 *  Build & run (Colab T4):
 *    nvcc -std=c++14 -O3 --use_fast_math -arch=sm_75 graph_probe.cu -o gp && ./gp
 * ============================================================================= */
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#define CK(c) do{ cudaError_t e=(c); if(e!=cudaSuccess){ \
  printf("CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); return 2;}}while(0)

/* A light element-wise kernel -- a few flops per element, like the per-neuron
 * membrane/MSTH/CTSN work -- so the probe isn't pure no-op (which would flatter
 * the graph) nor heavy (which would hide the overhead). */
__global__ void k_light(float* a, int n, int salt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    #pragma unroll
    for (int k = 0; k < 6; ++k) x = fmaf(x, 0.9999f, 1e-4f * (salt + k));
    a[i] = x - floorf(x);
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

/* time S iterations of L direct launches; returns steps/s */
static double time_direct(float* buf, int n, int L, int S, cudaStream_t st) {
    int tb = 256, nb = (n + tb - 1) / tb;
    CK(cudaStreamSynchronize(st));
    double t0 = now_ms();
    for (int s = 0; s < S; ++s)
        for (int l = 0; l < L; ++l) k_light<<<nb, tb, 0, st>>>(buf, n, l);
    CK(cudaStreamSynchronize(st));
    double t1 = now_ms();
    return 1000.0 * S / (t1 - t0);
}

/* capture L launches once, time S graph replays; returns steps/s */
static double time_graph(float* buf, int n, int L, int S, cudaStream_t st) {
    int tb = 256, nb = (n + tb - 1) / tb;
    cudaGraph_t g; cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < L; ++l) k_light<<<nb, tb, 0, st>>>(buf, n, l);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, 0));
    CK(cudaGraphLaunch(exec, st));                 /* warm */
    CK(cudaStreamSynchronize(st));
    double t0 = now_ms();
    for (int s = 0; s < S; ++s) CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    double t1 = now_ms();
    cudaGraphExecDestroy(exec); cudaGraphDestroy(g);
    return 1000.0 * S / (t1 - t0);
}

static double median(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }

int main() {
    char name[256]; { cudaDeviceProp p; if(cudaGetDeviceProperties(&p,0)==cudaSuccess){ snprintf(name,256,"%s",p.name);} else snprintf(name,256,"?"); }
    printf("=== cuNxon B4 headroom probe (device: %s) ===\n", name);
    printf("step-shaped: L light kernels/step over n floats; direct launches vs captured-graph replay\n");
    printf("(cuNxon's real 1-sphere step is ~12 launches; 8/256/8 => n_total=272)\n\n");

    const int S = 3000, WARM = 300, REPS = 11;
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    struct Cfg { int n, L; } cfgs[] = { {272,12}, {272,8}, {1056,12}, {4096,12} };
    printf("%-14s %12s %12s %9s %8s\n", "n / L", "direct st/s", "graph st/s", "ratio*", "g-wins");
    for (auto c : cfgs) {
        float* buf; CK(cudaMalloc(&buf, c.n * sizeof(float)));
        CK(cudaMemset(buf, 0, c.n * sizeof(float)));
        /* warm both paths */
        time_direct(buf, c.n, c.L, WARM, st);
        time_graph (buf, c.n, c.L, WARM, st);
        std::vector<double> rd, rg, ratios; int gwins = 0;
        for (int r = 0; r < REPS; ++r) {
            double d = time_direct(buf, c.n, c.L, S, st);   /* adjacent so drift cancels */
            double gph = time_graph(buf, c.n, c.L, S, st);
            rd.push_back(d); rg.push_back(gph); ratios.push_back(gph / d);
            if (gph > d) ++gwins;
        }
        printf("%-14s %12.0f %12.0f %8.3fx %5d/%d\n",
               (std::to_string(c.n) + " / " + std::to_string(c.L)).c_str(),
               median(rd), median(rg), median(ratios), gwins, REPS);
        cudaFree(buf);
    }
    printf("\n  *ratio = median per-rep graph/direct (paired, drift-cancelling). >1 => graph faster.\n");
    printf("  Interpretation: this is the UPPER BOUND on what B4 could reclaim for a step of this\n");
    printf("  shape. cuNxon's real step also does H2D input + a D2H energy read per step that stay\n");
    printf("  outside any graph, so the real-engine win would be <= the ratio shown here.\n");
    return 0;
}
