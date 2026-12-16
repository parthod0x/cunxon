/* =============================================================================
 *  equiv_bench.cu  --  state-equivalence gate + perf benchmark for cuNxon.
 *
 *  Two modes (argv[1]):
 *    equiv  : build a deterministic multi-sphere net, run N train steps with
 *             a fixed input stream, then dump a 64-bit FNV-1a hash of the full
 *             observable state (per-sphere U/h/s_tilde/s/firing_rate/astrocyte
 *             + readouts + energy). The upstream and refactored builds MUST
 *             print identical hashes. Build this mode WITHOUT --use_fast_math
 *             (i.e. a non-Release CMAKE_BUILD_TYPE) so device float division is
 *             IEEE prec-div and matches the upstream host-side division exactly.
 *    bench  : build an n-sphere net and time M train steps (steps/sec, ms/step).
 *             Build this mode in Release (the real perf config).
 *
 *  Usage:
 *    equiv_bench equiv  [n_spheres] [n_steps] [n_in] [n_hid] [n_out]
 *    equiv_bench bench  [n_spheres] [n_steps] [n_in] [n_hid] [n_out] [warmup]
 *
 *  Deterministic by construction: fixed context seed, fixed per-step inputs
 *  from a host LCG. The refactor touches no RNG, so runs are reproducible.
 * ============================================================================= */
#include "cuNxon.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <chrono>

#define OK(call)                                                               \
    do {                                                                       \
        cunxonStatus_t _s = (call);                                            \
        if (_s != CUNXON_OK) {                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s -> %s\n", __FILE__, __LINE__, \
                         #call, cunxonGetStatusString(_s));                    \
            std::fprintf(stderr, "  last error: %s\n", cunxonGetLastError());  \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)

/* ---- FNV-1a 64 over raw bytes (bit-exact; NaN-free fields assumed) --------- */
static uint64_t g_hash = 1469598103934665603ULL;
static void hash_bytes(const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { g_hash ^= b[i]; g_hash *= 1099511628211ULL; }
}

/* ---- deterministic input stream (host LCG -> floats in [-1,1]) ------------- */
struct Lcg { uint64_t s; float next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t x = (uint32_t)(s >> 32);
    return (x / 2147483648.0f) - 1.0f;   /* [-1, 1) */
}};

static void mk_params(cunxonNetworkParameters_t& p,
                      int n_in, int n_hid, int n_out, uint64_t seed_off = 0) {
    cunxonGetDefaultParameters(&p);
    p.num_input_neurons  = n_in;
    p.num_hidden_neurons = n_hid;
    p.num_output_neurons = n_out;
    p.random_seed_offset = seed_off;
}
static void mk_link(cunxonLinkParameters_t& lp) {
    std::memset(&lp, 0, sizeof(lp));
    lp.kind = CUNXON_LINK_FEEDFORWARD;
    lp.coherence_band = CUNXON_BAND_GAMMA;
    lp.gain = 1.0f;
    lp.delay_steps = 1;
    lp.transmission_threshold = 0.0f;
    lp.coherence_strength = 0.5f;
    lp.topology = CUNXON_TOPO_DENSE;
    lp.sparse_prob = 0.3f;
    lp.allow_negative_weights = 1;
    lp.plasticity_rate = 1e-3f;
    lp.weight_decay = 1e-5f;
    lp.weight_clip = 1.0f;
    lp.normalize_rows = 0;
    lp.bias = 0.0f;
}

/* Build a feedforward chain: sphere0 (SENSORY) -> s1 -> ... (ASSOCIATION). */
static void build_chain(cunxonNetwork_t net, int n_spheres,
                        int n_in, int n_hid, int n_out,
                        std::vector<int>& sphere_ids) {
    std::vector<int> ports_in(n_in),  ports_out(n_out);
    for (int i = 0; i < n_in;  ++i) ports_in[i]  = i;
    for (int i = 0; i < n_out; ++i) ports_out[i] = i;

    for (int k = 0; k < n_spheres; ++k) {
        cunxonNetworkParameters_t p;
        mk_params(p, n_in, n_hid, n_out, (uint64_t)k * 100u);
        int sid = -1;
        cunxonSphereKind_t kind = (k == 0) ? CUNXON_SPHERE_SENSORY
                                           : CUNXON_SPHERE_ASSOCIATION;
        OK(cunxonNetworkAddSphere(net, (k==0?"S0":"Sk"), kind, &p, &sid));
        if (k == 0) {
            OK(cunxonNetworkSetSphereInterface(net, sid,
                    ports_in.data(), n_in,     /* sensory in  */
                    nullptr, 0,                /* relay in    */
                    ports_out.data(), n_out,   /* relay out   */
                    ports_out.data(), n_out)); /* readout     */
        } else {
            OK(cunxonNetworkSetSphereInterface(net, sid,
                    nullptr, 0,                /* sensory in  */
                    ports_in.data(), n_in,     /* relay in    */
                    ports_out.data(), n_out,   /* relay out   */
                    ports_out.data(), n_out)); /* readout     */
        }
        sphere_ids.push_back(sid);
    }
    for (int k = 0; k + 1 < n_spheres; ++k) {
        cunxonLinkParameters_t lp; mk_link(lp);
        int lid = -1;
        OK(cunxonNetworkAddLink(net, sphere_ids[k], sphere_ids[k+1], &lp, &lid));
    }
    OK(cunxonNetworkFinalize(net));
}

int main(int argc, char** argv) {
    const char* mode = (argc > 1) ? argv[1] : "equiv";
    int n_spheres = (argc > 2) ? std::atoi(argv[2]) : 1;
    int n_steps   = (argc > 3) ? std::atoi(argv[3]) : 200;
    int n_in      = (argc > 4) ? std::atoi(argv[4]) : 8;
    int n_hid     = (argc > 5) ? std::atoi(argv[5]) : 256;
    int n_out     = (argc > 6) ? std::atoi(argv[6]) : 8;
    int warmup    = (argc > 7) ? std::atoi(argv[7]) : 20;

    cunxonContext_t ctx; OK(cunxonCreateContext(&ctx, 0, /*seed*/12345, 0));
    cunxonNetwork_t net; OK(cunxonNetworkCreate(ctx, &net, "equiv_bench"));
    std::vector<int> sph;
    build_chain(net, n_spheres, n_in, n_hid, n_out, sph);

    /* per-step external input: only sphere 0 receives sensory input */
    std::vector<float> in(n_in, 0.f);
    std::vector<const float*> exti(n_spheres, nullptr);
    exti[0] = in.data();
    Lcg lcg{0x9E3779B97F4A7C15ULL};

    if (std::strcmp(mode, "bench") == 0) {
        for (int t = 0; t < warmup; ++t) {
            for (int i = 0; i < n_in; ++i) in[i] = lcg.next();
            OK(cunxonNetworkStepTrain(net, exti.data(), 1.0f));
        }
        OK(cunxonContextSync(ctx));
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int t = 0; t < n_steps; ++t) {
            for (int i = 0; i < n_in; ++i) in[i] = lcg.next();
            OK(cunxonNetworkStepTrain(net, exti.data(), 1.0f));
        }
        OK(cunxonContextSync(ctx));
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("BENCH spheres=%d steps=%d size=%d/%d/%d  %.3f ms total  "
                    "%.4f ms/step  %.1f steps/s\n",
                    n_spheres, n_steps, n_in, n_hid, n_out,
                    ms, ms / n_steps, 1000.0 * n_steps / ms);
    } else {
        for (int t = 0; t < n_steps; ++t) {
            for (int i = 0; i < n_in; ++i) in[i] = lcg.next();
            OK(cunxonNetworkStepTrain(net, exti.data(), 1.0f));
        }
        /* hash full observable state of every sphere */
        for (int k = 0; k < n_spheres; ++k) {
            int n = 0;
            OK(cunxonSphereSnapshot(net, sph[k], nullptr, nullptr, nullptr,
                                    nullptr, nullptr, nullptr, &n));
            std::vector<float>  U(n), h(n), st(n), fr(n), as(n);
            std::vector<int8_t> s(n);
            OK(cunxonSphereSnapshot(net, sph[k], U.data(), h.data(), st.data(),
                                    s.data(), fr.data(), as.data(), &n));
            hash_bytes(U.data(),  n*sizeof(float));
            hash_bytes(h.data(),  n*sizeof(float));
            hash_bytes(st.data(), n*sizeof(float));
            hash_bytes(s.data(),  n*sizeof(int8_t));
            hash_bytes(fr.data(), n*sizeof(float));
            hash_bytes(as.data(), n*sizeof(float));
            int nr = 0;
            OK(cunxonSphereGetReadout(net, sph[k], nullptr, &nr));
            std::vector<int8_t> rd(nr);
            OK(cunxonSphereGetReadout(net, sph[k], rd.data(), &nr));
            hash_bytes(rd.data(), nr*sizeof(int8_t));
        }
        double e = 0.0;
        OK(cunxonNetworkGetEnergy(net, &e));
        hash_bytes(&e, sizeof(double));
        std::printf("EQUIV spheres=%d steps=%d size=%d/%d/%d  state_hash=%016llx  energy=%.9g\n",
                    n_spheres, n_steps, n_in, n_hid, n_out,
                    (unsigned long long)g_hash, e);
    }

    OK(cunxonNetworkDestroy(net));
    OK(cunxonDestroyContext(ctx));
    return 0;
}
