// Thread-safe C11 dynamic dlopen dispatcher for Blood `pf_cuda` + `pf_kernels` -> AMD gfx1100 ROCm.
// Zero LD_LIBRARY_PATH needed; POSIX mmap for zero-copy multi-GB safetensors GPU DMA.

#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/mman.h>

static void* g_lib = NULL;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

static void* get_lib(void) {
    pthread_mutex_lock(&g_mu);
    if (g_lib != NULL) {
        void* h = g_lib;
        pthread_mutex_unlock(&g_mu);
        return h;
    }
    char env_buf[4096];
    char home_buf[4096];
    const char* env_dir = getenv("BLOOD3D_LIB_DIR");
    const char* home = getenv("HOME");
    const char* paths[8];
    int n = 0;
    if (env_dir && env_dir[0]) {
        snprintf(env_buf, sizeof(env_buf), "%s/libblood_rocm_infer.so", env_dir);
        paths[n++] = env_buf;
    }
    paths[n++] = "./build/libblood_rocm_infer.so";
    if (home && home[0]) {
        snprintf(home_buf, sizeof(home_buf), "%s/.local/lib/libblood_rocm_infer.so", home);
        paths[n++] = home_buf;
    }
    paths[n++] = "/usr/local/lib/libblood_rocm_infer.so";
    paths[n++] = "libblood_rocm_infer.so";
    paths[n] = NULL;
    for (int i = 0; paths[i] != NULL; ++i) {
        void* h = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
        if (h != NULL) {
            g_lib = h;
            pthread_mutex_unlock(&g_mu);
            return h;
        }
    }
    pthread_mutex_unlock(&g_mu);
    return NULL;
}

#define LOAD_SYM(name, ret, ...) \
    typedef ret (*fn_t)(__VA_ARGS__); \
    void* _h = get_lib(); \
    if (!_h) return (ret)-100; \
    fn_t _fn = (fn_t)dlsym(_h, #name); \
    if (!_fn) return (ret)-101

#define LOAD_SYM_VOID(name, ...) \
    typedef void (*fn_t)(__VA_ARGS__); \
    void* _h = get_lib(); \
    if (!_h) return; \
    fn_t _fn = (fn_t)dlsym(_h, #name); \
    if (!_fn) return

#define LOAD_SYM_ZERO(name, ret, ...) \
    typedef ret (*fn_t)(__VA_ARGS__); \
    void* _h = get_lib(); \
    if (!_h) return (ret)0; \
    fn_t _fn = (fn_t)dlsym(_h, #name); \
    if (!_fn) return (ret)0

// POSIX mmap (zero-copy safetensors)
uint64_t pfc_mmap_open(const uint8_t* path, uint64_t path_len, uint64_t* out_size) {
    if (!path || path_len == 0 || !out_size) return 0;
    *out_size = 0;
    char pbuf[4096];
    size_t n = path_len < sizeof(pbuf) - 1 ? (size_t)path_len : sizeof(pbuf) - 1;
    memcpy(pbuf, path, n);
    pbuf[n] = '\0';
    int fd = open(pbuf, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return 0; }
    void* p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return 0;
    madvise(p, (size_t)st.st_size, MADV_SEQUENTIAL);
    *out_size = (uint64_t)st.st_size;
    return (uint64_t)(uintptr_t)p;
}

void pfc_mmap_close(uint64_t addr, uint64_t size) {
    if (addr && size) {
        void* p = (void*)(uintptr_t)addr;
        madvise(p, (size_t)size, MADV_DONTNEED);
        munmap(p, (size_t)size);
    }
}

// Runtime + Memory + Streams + Graphs + GEMM + Conv
int32_t pfc_init(uint8_t* buf, uint64_t len) { LOAD_SYM(pfc_init, int32_t, uint8_t*, uint64_t); return _fn(buf, len); }
void pfc_shutdown(void) { LOAD_SYM_VOID(pfc_shutdown, void); _fn(); }
int32_t pfc_cudnn_available(void) { LOAD_SYM_ZERO(pfc_cudnn_available, int32_t, void); return _fn(); }
void pfc_set_autotune(int32_t e) { LOAD_SYM_VOID(pfc_set_autotune, int32_t); _fn(e); }
uint64_t pfc_compute_stream(void) { LOAD_SYM_ZERO(pfc_compute_stream, uint64_t, void); return _fn(); }
uint64_t pfc_copy_stream(void) { LOAD_SYM_ZERO(pfc_copy_stream, uint64_t, void); return _fn(); }
uint64_t pfc_alloc(uint64_t bytes) { LOAD_SYM_ZERO(pfc_alloc, uint64_t, uint64_t); return _fn(bytes); }
void pfc_free(uint64_t ptr) { LOAD_SYM_VOID(pfc_free, uint64_t); _fn(ptr); }
uint64_t pfc_host_alloc_pinned(uint64_t bytes) { LOAD_SYM_ZERO(pfc_host_alloc_pinned, uint64_t, uint64_t); return _fn(bytes); }
void pfc_host_free_pinned(uint64_t ptr) { LOAD_SYM_VOID(pfc_host_free_pinned, uint64_t); _fn(ptr); }
int32_t pfc_sync(void) { LOAD_SYM(pfc_sync, int32_t, void); return _fn(); }
int32_t pfc_sync_copy(void) { LOAD_SYM(pfc_sync_copy, int32_t, void); return _fn(); }
int32_t pfc_memset_zero(uint64_t p, uint64_t b) { LOAD_SYM(pfc_memset_zero, int32_t, uint64_t, uint64_t); return _fn(p, b); }
int32_t pfc_memcpy_h2d_bytes(uint64_t d, const uint8_t* s, uint64_t l) { LOAD_SYM(pfc_memcpy_h2d_bytes, int32_t, uint64_t, const uint8_t*, uint64_t); return _fn(d, s, l); }
int32_t pfc_memcpy_h2d_raw_async(uint64_t d, uint64_t s, uint64_t b, int32_t c) { LOAD_SYM(pfc_memcpy_h2d_raw_async, int32_t, uint64_t, uint64_t, uint64_t, int32_t); return _fn(d, s, b, c); }
int32_t pfc_memcpy_h2d_pinned(uint64_t d, uint64_t s, uint64_t b) { LOAD_SYM(pfc_memcpy_h2d_pinned, int32_t, uint64_t, uint64_t, uint64_t); return _fn(d, s, b); }
int32_t pfc_memcpy_d2h_bytes(uint8_t* d, uint64_t l, uint64_t s) { LOAD_SYM(pfc_memcpy_d2h_bytes, int32_t, uint8_t*, uint64_t, uint64_t); return _fn(d, l, s); }
int32_t pfc_memcpy_d2h_raw_async(uint64_t d, uint64_t s, uint64_t b) { LOAD_SYM(pfc_memcpy_d2h_raw_async, int32_t, uint64_t, uint64_t, uint64_t); return _fn(d, s, b); }
int32_t pfc_memcpy_d2d_async(uint64_t d, uint64_t s, uint64_t b) { LOAD_SYM(pfc_memcpy_d2d_async, int32_t, uint64_t, uint64_t, uint64_t); return _fn(d, s, b); }
int32_t pfc_fill_fp16(uint64_t p, uint64_t c, float v) { LOAD_SYM(pfc_fill_fp16, int32_t, uint64_t, uint64_t, float); return _fn(p, c, v); }
int32_t pfc_fill_i8(uint64_t p, uint64_t c, int32_t v) { LOAD_SYM(pfc_fill_i8, int32_t, uint64_t, uint64_t, int32_t); return _fn(p, c, v); }
int32_t pfc_fill_fp8_e4m3_val(uint64_t p, uint64_t c, uint32_t v) { return pfc_fill_i8(p, c, (int32_t)v); }
int32_t pfc_fill_nvfp4_ones(uint64_t p, uint64_t c, uint64_t sp, uint64_t sc) { (void)p; (void)c; (void)sp; (void)sc; return -99; }
int32_t pfc_fill_f32(uint64_t p, uint64_t c, float v) { LOAD_SYM(pfc_fill_f32, int32_t, uint64_t, uint64_t, float); return _fn(p, c, v); }
float pfc_read_fp16_first(uint64_t p) { LOAD_SYM_ZERO(pfc_read_fp16_first, float, uint64_t); return _fn(p); }
int32_t pfc_read_i32_first(uint64_t p) { LOAD_SYM_ZERO(pfc_read_i32_first, int32_t, uint64_t); return _fn(p); }
float pfc_read_f32_first(uint64_t p) { LOAD_SYM_ZERO(pfc_read_f32_first, float, uint64_t); return _fn(p); }
float pfc_read_bf16_first(uint64_t p) { LOAD_SYM_ZERO(pfc_read_bf16_first, float, uint64_t); return _fn(p); }
double pfc_vram_used_mb(void) { LOAD_SYM_ZERO(pfc_vram_used_mb, double, void); return _fn(); }
uint64_t pfc_vram_free_bytes(void) { LOAD_SYM_ZERO(pfc_vram_free_bytes, uint64_t, void); return _fn(); }
uint64_t pfc_vram_total_bytes(void) { LOAD_SYM_ZERO(pfc_vram_total_bytes, uint64_t, void); return _fn(); }
int32_t pfc_lt_gemm(int32_t knd, uint64_t a, uint64_t b, uint64_t c, int32_t m, int32_t n, int32_t k, int32_t tb, float beta) {
    LOAD_SYM(pfc_lt_gemm, int32_t, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, float);
    return _fn(knd, a, b, c, m, n, k, tb, beta);
}
int32_t pfc_lt_gemm_ab(int32_t knd, uint64_t a, uint64_t b, uint64_t c, uint64_t d, int32_t m, int32_t n, int32_t k, int32_t tb, float al, float be) {
    LOAD_SYM(pfc_lt_gemm_ab, int32_t, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, float, float);
    return _fn(knd, a, b, c, d, m, n, k, tb, al, be);
}
int32_t pfc_lt_gemm_bf16_bias(uint64_t a, uint64_t b, uint64_t bi, uint64_t r, uint64_t d, int32_t m, int32_t n, int32_t k, int32_t tb, float be) {
    LOAD_SYM(pfc_lt_gemm_bf16_bias, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, float);
    return _fn(a, b, bi, r, d, m, n, k, tb, be);
}
int32_t pfc_lt_gemm_fp8_scaled(uint64_t a, uint64_t as, uint64_t b, uint64_t bs, uint64_t c, int32_t m, int32_t n, int32_t k, float be) { (void)a;(void)as;(void)b;(void)bs;(void)c;(void)m;(void)n;(void)k;(void)be; return -99; }
int32_t pfc_lt_gemm_fp8_bf16(uint64_t a, uint64_t as, uint64_t b, uint64_t bs, uint64_t d, int32_t m, int32_t n, int32_t k, float be) { (void)a;(void)as;(void)b;(void)bs;(void)d;(void)m;(void)n;(void)k;(void)be; return -99; }
int32_t pfc_lt_gemm_mxfp8(uint64_t a, uint64_t as, uint64_t b, uint64_t bs, uint64_t bi, uint64_t r, uint64_t d, int32_t m, int32_t n, int32_t k) { (void)a;(void)as;(void)b;(void)bs;(void)bi;(void)r;(void)d;(void)m;(void)n;(void)k; return -99; }
int32_t pfc_lt_gemm_nvfp4(uint64_t a, uint64_t as, uint64_t b, uint64_t bs, uint64_t c, int32_t m, int32_t n, int32_t k) { (void)a;(void)as;(void)b;(void)bs;(void)c;(void)m;(void)n;(void)k; return -99; }
int32_t pfc_lt_gemm_nvfp4_ex(uint64_t a, uint64_t as, uint64_t b, uint64_t bs, uint64_t bi, uint64_t r, uint64_t d, int32_t m, int32_t n, int32_t k, float al) { (void)a;(void)as;(void)b;(void)bs;(void)bi;(void)r;(void)d;(void)m;(void)n;(void)k;(void)al; return -99; }
int32_t pfc_lt_gemm_nvfp4_bf16(uint64_t a, uint64_t as, uint64_t b, uint64_t bs, uint64_t bi, uint64_t r, uint64_t d, int32_t m, int32_t n, int32_t k, uint64_t ad) { (void)a;(void)as;(void)b;(void)bs;(void)bi;(void)r;(void)d;(void)m;(void)n;(void)k;(void)ad; return -99; }
int32_t pfc_lt_gemm_nvfp4_bf16_host(uint64_t a, uint64_t as, uint64_t b, uint64_t bs, uint64_t bi, uint64_t r, uint64_t d, int32_t m, int32_t n, int32_t k, float al) { (void)a;(void)as;(void)b;(void)bs;(void)bi;(void)r;(void)d;(void)m;(void)n;(void)k;(void)al; return -99; }
int32_t pfc_cudnn_conv3x3_nhwc_f16(uint64_t x, uint64_t w, uint64_t bi, uint64_t r, uint64_t y, int32_t b, int32_t h, int32_t wp, int32_t ci, int32_t co, int32_t s, int32_t f) {
    LOAD_SYM(pfc_cudnn_conv3x3_nhwc_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
    return _fn(x, w, bi, r, y, b, h, wp, ci, co, s, f);
}
int32_t pfc_cudnn_conv2d_nhwc(uint64_t x, uint64_t w, uint64_t bi, uint64_t r, uint64_t y, int32_t b, int32_t h, int32_t wp, int32_t ci, int32_t co, int32_t kh, int32_t kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw, int32_t dh, int32_t dw, int32_t gr, int32_t bf, int32_t f) {
    LOAD_SYM(pfc_cudnn_conv2d_nhwc, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
    return _fn(x, w, bi, r, y, b, h, wp, ci, co, kh, kw, sh, sw, ph, pw, dh, dw, gr, bf, f);
}
int32_t pfc_graph_begin(void) { LOAD_SYM(pfc_graph_begin, int32_t, void); return _fn(); }
uint64_t pfc_graph_end_instantiate(void) { LOAD_SYM_ZERO(pfc_graph_end_instantiate, uint64_t, void); return _fn(); }
int32_t pfc_graph_launch(uint64_t h) { LOAD_SYM(pfc_graph_launch, int32_t, uint64_t); return _fn(h); }
void pfc_graph_destroy(uint64_t h) { LOAD_SYM_VOID(pfc_graph_destroy, uint64_t); _fn(h); }
int32_t pfc_gpu_sm_arch(void) { LOAD_SYM_ZERO(pfc_gpu_sm_arch, int32_t, void); return _fn(); }
int32_t pfc_gpu_philox_max_grid(void) { LOAD_SYM_ZERO(pfc_gpu_philox_max_grid, int32_t, void); return _fn(); }
int32_t pfc_debug_flags(void) { LOAD_SYM_ZERO(pfc_debug_flags, int32_t, void); return _fn(); }
void pfc_prof_mark(int32_t s) { (void)s; }
uint64_t pfc_ptx_load(const uint8_t* p, uint64_t pl, uint8_t* e, uint64_t el, uint64_t* oel) { (void)p;(void)pl;(void)e;(void)el; if(oel)*oel=0; return 0; }
uint64_t pfc_ptx_get_fn(uint64_t m, const uint8_t* n, uint64_t nl) { (void)m;(void)n;(void)nl; return 0; }
void pfc_ptx_unload(uint64_t m) { (void)m; }
int32_t pfc_ptx_launch(uint64_t f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, uint32_t sm, uint64_t st, const uint64_t* a, uint64_t al) { (void)f;(void)gx;(void)gy;(void)gz;(void)bx;(void)by;(void)bz;(void)sm;(void)st;(void)a;(void)al; return -99; }
void pfc_ptx_register_module(uint64_t m) { (void)m; }
void pfc_ptx_set_slot(int32_t s, uint64_t f) { (void)s;(void)f; }
uint64_t pfc_ptx_get_slot(int32_t s) { (void)s; return 0; }

// Wave32 HIP Kernel Dispatchers (`rocmk_*`)
int32_t rocmk_f32_to_bf16(uint64_t s, uint64_t d, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_f32_to_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(s,d,n,st); }
int32_t rocmk_bf16_to_f32(uint64_t s, uint64_t d, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_bf16_to_f32, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(s,d,n,st); }
int32_t rocmk_f32_to_f16(uint64_t s, uint64_t d, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_f32_to_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(s,d,n,st); }
int32_t rocmk_bf16_to_f16(uint64_t s, uint64_t d, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_bf16_to_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(s,d,n,st); }
int32_t rocmk_f16_to_bf16(uint64_t s, uint64_t d, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_f16_to_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(s,d,n,st); }
int32_t rocmk_fp8_to_bf16_scaled(uint64_t s, uint64_t d, uint64_t n, float sc, uint64_t st) { LOAD_SYM(rocmk_fp8_to_bf16_scaled, int32_t, uint64_t, uint64_t, uint64_t, float, uint64_t); return _fn(s,d,n,sc,st); }
int32_t rocmk_embed_lookup_bf16(uint64_t i, uint64_t t, uint64_t o, int32_t sq, int32_t d, int32_t f8, float sc, uint64_t st) { LOAD_SYM(rocmk_embed_lookup_bf16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(i,t,o,sq,d,f8,sc,st); }
int32_t rocmk_qwen_tap_pack_bf16(uint64_t s, uint64_t d, int32_t sq, int32_t dm, int32_t nt, int32_t ti, int32_t il, uint64_t st) { LOAD_SYM(rocmk_qwen_tap_pack_bf16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(s,d,sq,dm,nt,ti,il,st); }
int32_t rocmk_add_bias_residual_bf16(uint64_t y, uint64_t b, uint64_t r, uint64_t g, int32_t rw, int32_t d, uint64_t st) { LOAD_SYM(rocmk_add_bias_residual_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(y,b,r,g,rw,d,st); }
int32_t rocmk_add_bias_residual_f16(uint64_t y, uint64_t b, uint64_t r, int64_t rw, int32_t d, uint64_t st) { LOAD_SYM(rocmk_add_bias_residual_f16, int32_t, uint64_t, uint64_t, uint64_t, int64_t, int32_t, uint64_t); return _fn(y,b,r,rw,d,st); }
int32_t rocmk_gated_res_inplace_bf16(uint64_t x, uint64_t y, uint64_t g, int32_t rw, int32_t d, uint64_t st) { LOAD_SYM(rocmk_gated_res_inplace_bf16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(x,y,g,rw,d,st); }
int32_t rocmk_silu_mul_bf16(uint64_t g, uint64_t u, uint64_t o, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_silu_mul_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(g,u,o,n,st); }
int32_t rocmk_gelu_bf16(uint64_t x, uint64_t o, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_gelu_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(x,o,n,st); }
int32_t rocmk_silu_or_add_bcast_bf16(uint64_t a, uint64_t b, uint64_t d, int32_t rw, int32_t dm, int32_t fl, uint64_t st) { LOAD_SYM(rocmk_silu_or_add_bcast_bf16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t); return _fn(a,b,d,rw,dm,fl,st); }
int32_t rocmk_rmsnorm_bf16(uint64_t x, uint64_t w, uint64_t ms, uint64_t msh, uint64_t o, int32_t rw, int32_t d, float ep, uint64_t st) { LOAD_SYM(rocmk_rmsnorm_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, float, uint64_t); return _fn(x,w,ms,msh,o,rw,d,ep,st); }
int32_t rocmk_adaln_bf16(uint64_t x, uint64_t sc, uint64_t sh, uint64_t o, int32_t rw, int32_t d, float ep, uint64_t st) { LOAD_SYM(rocmk_adaln_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, float, uint64_t); return _fn(x,sc,sh,o,rw,d,ep,st); }
int32_t rocmk_groupnorm_silu_nhwc_f16(uint64_t x, uint64_t g, uint64_t b, uint64_t o, int32_t bt, int32_t hw, int32_t c, int32_t gr, float ep, int32_t sl, uint64_t st) { LOAD_SYM(rocmk_groupnorm_silu_nhwc_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, uint64_t); return _fn(x,g,b,o,bt,hw,c,gr,ep,sl,st); }
int32_t rocmk_groupnorm_silu_nhwc_bf16(uint64_t x, uint64_t g, uint64_t b, uint64_t o, int32_t bt, int32_t hw, int32_t c, int32_t gr, float ep, int32_t sl, uint64_t st) { LOAD_SYM(rocmk_groupnorm_silu_nhwc_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, uint64_t); return _fn(x,g,b,o,bt,hw,c,gr,ep,sl,st); }
int32_t rocmk_quant_bf16_to_i8_rowwise(uint64_t x, uint64_t q, uint64_t rs, int32_t m, int32_t k, int32_t cr, uint64_t st) { LOAD_SYM(rocmk_quant_bf16_to_i8_rowwise, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,q,rs,m,k,cr,st); }
int32_t rocmk_adaln_to_i8_rowwise(uint64_t x, uint64_t sc, uint64_t sh, uint64_t q, uint64_t rs, int32_t m, int32_t d, float ep, int32_t cr, uint64_t st) { LOAD_SYM(rocmk_adaln_to_i8_rowwise, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, float, int32_t, uint64_t); return _fn(x,sc,sh,q,rs,m,d,ep,cr,st); }
int32_t rocmk_swiglu_to_bf16(uint64_t a, uint64_t ml, uint64_t o, int32_t m, int32_t da, int32_t dm, int32_t sr, uint64_t st) { LOAD_SYM(rocmk_swiglu_to_bf16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(a,ml,o,m,da,dm,sr,st); }
int32_t rocmk_swiglu_to_i8_rowwise(uint64_t a, uint64_t ml, uint64_t q, uint64_t rs, int32_t m, int32_t da, int32_t dm, int32_t sr, int32_t cr, uint64_t st) { LOAD_SYM(rocmk_swiglu_to_i8_rowwise, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(a,ml,q,rs,m,da,dm,sr,cr,st); }
int32_t rocmk_dequant_i32_to_bf16(uint64_t ac, uint64_t rs, uint64_t ws, uint64_t bi, uint64_t re, uint64_t gt, uint64_t o, int32_t m, int32_t n, int32_t wv, uint64_t st) { LOAD_SYM(rocmk_dequant_i32_to_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t); return _fn(ac,rs,ws,bi,re,gt,o,m,n,wv,st); }
int32_t rocmk_gemm_i8_dequant_bf16(uint64_t ai, uint64_t bi, uint64_t rs, uint64_t ws, uint64_t bs, uint64_t re, uint64_t gt, uint64_t o, int32_t m, int32_t n, int32_t k, int32_t wv, uint64_t st) { LOAD_SYM(rocmk_gemm_i8_dequant_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(ai,bi,rs,ws,bs,re,gt,o,m,n,k,wv,st); }
int32_t rocmk_dequant_i8_weight_to_bf16(uint64_t w, uint64_t s, uint64_t d, int32_t n, int32_t k, uint64_t st) { LOAD_SYM(rocmk_dequant_i8_weight_to_bf16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(w,s,d,n,k,st); }
int32_t rocmk_qk_rmsnorm_rope_bf16(uint64_t q, uint64_t k, uint64_t qw, uint64_t kw, uint64_t c, uint64_t sn, int32_t b, int32_t s, int32_t hq, int32_t hkv, int32_t d, int32_t qs, int32_t ks, float ep, int32_t pw, uint64_t st) { LOAD_SYM(rocmk_qk_rmsnorm_rope_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, uint64_t); return _fn(q,k,qw,kw,c,sn,b,s,hq,hkv,d,qs,ks,ep,pw,st); }
int32_t rocmk_flash_sdpa_bf16_hd128(uint64_t q, uint64_t k, uint64_t v, uint64_t o, uint64_t l, int32_t b, int32_t hq, int32_t hkv, int32_t sq, int32_t sk, int32_t qs, int32_t ks, int32_t vs, int32_t os, int32_t fl, int32_t vk, float sc, uint64_t st) { LOAD_SYM(rocmk_flash_sdpa_bf16_hd128, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(q,k,v,o,l,b,hq,hkv,sq,sk,qs,ks,vs,os,fl,vk,sc,st); }
int32_t rocmk_lse_merge_2way_bf16(uint64_t oa, uint64_t ob, uint64_t la, uint64_t lb, uint64_t o, int32_t m, int32_t d, uint64_t st) { LOAD_SYM(rocmk_lse_merge_2way_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(oa,ob,la,lb,o,m,d,st); }
int32_t rocmk_lse_merge_nag_bf16(uint64_t oii, uint64_t oip, uint64_t oin, uint64_t lii, uint64_t lip, uint64_t lin, uint64_t ob, uint64_t qo, uint64_t rs, int32_t m, int32_t d, float sc, float tu, float al, int32_t cr, uint64_t st) { LOAD_SYM(rocmk_lse_merge_nag_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, float, float, float, int32_t, uint64_t); return _fn(oii,oip,oin,lii,lip,lin,ob,qo,rs,m,d,sc,tu,al,cr,st); }
int32_t rocmk_oihw_to_ohwi_gen(uint64_t s, uint64_t d, int32_t co, int32_t ci, int32_t ka, uint64_t st) { LOAD_SYM(rocmk_oihw_to_ohwi_gen, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t); return _fn(s,d,co,ci,ka,st); }
int32_t rocmk_im2col_3x3_s2_asym_strip_f16(uint64_t x, uint64_t c, int32_t h, int32_t w, int32_t ch, int32_t o0, int32_t oc, uint64_t st) { LOAD_SYM(rocmk_im2col_3x3_s2_asym_strip_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,c,h,w,ch,o0,oc,st); }
int32_t rocmk_upsample2x_nhwc_f16(uint64_t x, uint64_t o, int32_t b, int32_t h, int32_t w, int32_t c, uint64_t st) { LOAD_SYM(rocmk_upsample2x_nhwc_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,o,b,h,w,c,st); }
int32_t rocmk_softmax_rows_f16(uint64_t x, int32_t r, int32_t c, float sc, uint64_t st) { LOAD_SYM(rocmk_softmax_rows_f16, int32_t, uint64_t, int32_t, int32_t, float, uint64_t); return _fn(x,r,c,sc,st); }
int32_t rocmk_softmax_rows_bf16(uint64_t x, int32_t r, int32_t c, float sc, uint64_t st) { LOAD_SYM(rocmk_softmax_rows_bf16, int32_t, uint64_t, int32_t, int32_t, float, uint64_t); return _fn(x,r,c,sc,st); }
int32_t rocmk_rgb_u8_to_nhwc_f16(uint64_t s, uint64_t d, int64_t n, float sc, float of, uint64_t st) { LOAD_SYM(rocmk_rgb_u8_to_nhwc_f16, int32_t, uint64_t, uint64_t, int64_t, float, float, uint64_t); return _fn(s,d,n,sc,of,st); }
int32_t rocmk_vae_nhwc_to_rgb_u8(uint64_t s, uint64_t d, int64_t n, uint64_t st) { LOAD_SYM(rocmk_vae_nhwc_to_rgb_u8, int32_t, uint64_t, uint64_t, int64_t, uint64_t); return _fn(s,d,n,st); }
int32_t rocmk_moments_split_norm_bf16(uint64_t s, uint64_t d, uint64_t m, uint64_t sd, int32_t np, int32_t c, int32_t dn, uint64_t st) { LOAD_SYM(rocmk_moments_split_norm_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t); return _fn(s,d,m,sd,np,c,dn,st); }
int32_t rocmk_flux2_patchify_bn_bf16(uint64_t s, uint64_t d, uint64_t m, uint64_t v, uint64_t sc, uint64_t sh, int32_t b, int32_t h, int32_t w, int32_t dc, uint64_t st) { LOAD_SYM(rocmk_flux2_patchify_bn_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(s,d,m,v,sc,sh,b,h,w,dc,st); }
int32_t rocmk_flow_euler_step_f32(uint64_t x, uint64_t v, uint64_t xb, uint64_t n, float dt, uint64_t st) { LOAD_SYM(rocmk_flow_euler_step_f32, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, float, uint64_t); return _fn(x,v,xb,n,dt,st); }
int32_t rocmk_flow_cfg_euler_step_f32(uint64_t x, uint64_t vc, uint64_t vu, uint64_t xb, uint64_t n, float cfg, float dt, uint64_t st) { LOAD_SYM(rocmk_flow_cfg_euler_step_f32, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, float, float, uint64_t); return _fn(x,vc,vu,xb,n,cfg,dt,st); }
int32_t rocmk_lora_bypass_bf16_inplace(uint64_t x, uint64_t bo, uint64_t dn, uint64_t up, int32_t m, int32_t k, int32_t r, int32_t n, float sc, uint64_t st) { LOAD_SYM(rocmk_lora_bypass_bf16_inplace, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(x,bo,dn,up,m,k,r,n,sc,st); }
int32_t rocmk_dequant_nvfp4_comfy_to_bf16(uint64_t w, uint64_t s, uint64_t o, int32_t n, int32_t k, float ts, uint64_t st) { LOAD_SYM(rocmk_dequant_nvfp4_comfy_to_bf16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, float, uint64_t); return _fn(w,s,o,n,k,ts,st); }
int32_t rocmk_layernorm_bf16(uint64_t x, uint64_t w, uint64_t b, uint64_t o, int32_t rw, int32_t d, float ep, uint64_t st) { LOAD_SYM(rocmk_layernorm_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, float, uint64_t); return _fn(x,w,b,o,rw,d,ep,st); }
int32_t rocmk_layernorm_f16(uint64_t x, uint64_t w, uint64_t b, uint64_t o, int32_t rw, int32_t d, float ep, uint64_t st) { LOAD_SYM(rocmk_layernorm_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, float, uint64_t); return _fn(x,w,b,o,rw,d,ep,st); }
int32_t rocmk_layerscale_res_bf16(uint64_t x, uint64_t l, uint64_t r, uint64_t o, int32_t rw, int32_t d, uint64_t st) { LOAD_SYM(rocmk_layerscale_res_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(x,l,r,o,rw,d,st); }
int32_t rocmk_gelu_f16(uint64_t x, uint64_t o, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_gelu_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(x,o,n,st); }
int32_t rocmk_gelu_exact_bf16(uint64_t x, uint64_t o, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_gelu_exact_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(x,o,n,st); }
int32_t rocmk_relu_f16(uint64_t x, uint64_t o, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_relu_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(x,o,n,st); }
int32_t rocmk_sigmoid_mul_f16(uint64_t x, uint64_t g, uint64_t o, int32_t hw, int32_t c, uint64_t st) { LOAD_SYM(rocmk_sigmoid_mul_f16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(x,g,o,hw,c,st); }
int32_t rocmk_dino_patch16_im2col_bf16(uint64_t r, uint64_t c, int32_t H, int32_t W, uint64_t st) { LOAD_SYM(rocmk_dino_patch16_im2col_bf16, int32_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(r,c,H,W,st); }
int32_t rocmk_dino_rope_bf16(uint64_t q, uint64_t k, uint64_t cs, uint64_t sn, int32_t sq, int32_t np, int32_t h, int32_t hd, uint64_t st) { LOAD_SYM(rocmk_dino_rope_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(q,k,cs,sn,sq,np,h,hd,st); }
int32_t rocmk_flash_sdpa_bf16_hd64(uint64_t q, uint64_t k, uint64_t v, uint64_t o, int32_t b, int32_t hq, int32_t hkv, int32_t sq, int32_t sk, int32_t qs, int32_t ks, int32_t vs, int32_t os, float sc, uint64_t st) { LOAD_SYM(rocmk_flash_sdpa_bf16_hd64, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(q,k,v,o,b,hq,hkv,sq,sk,qs,ks,vs,os,sc,st); }
int32_t rocmk_bilinear_nhwc_bf16(uint64_t s, uint64_t d, int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C, int32_t ac, uint64_t st) { LOAD_SYM(rocmk_bilinear_nhwc_bf16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(s,d,Hi,Wi,Ho,Wo,C,ac,st); }
int32_t rocmk_bilinear_nhwc_f16(uint64_t s, uint64_t d, int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C, int32_t ac, uint64_t st) { LOAD_SYM(rocmk_bilinear_nhwc_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(s,d,Hi,Wi,Ho,Wo,C,ac,st); }
int32_t rocmk_avgpool_nhwc_bf16(uint64_t s, uint64_t d, int32_t Hi, int32_t Wi, int32_t Ho, int32_t Wo, int32_t C, uint64_t st) { LOAD_SYM(rocmk_avgpool_nhwc_bf16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(s,d,Hi,Wi,Ho,Wo,C,st); }
int32_t rocmk_reflect_conv3x3_nhwc_bf16(uint64_t x, uint64_t w, uint64_t b, uint64_t y, int32_t H, int32_t W, int32_t Ci, int32_t Co, uint64_t st) { LOAD_SYM(rocmk_reflect_conv3x3_nhwc_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,w,b,y,H,W,Ci,Co,st); }
int32_t rocmk_naf_rope_nhwc_bf16(uint64_t x, uint64_t p, int32_t H, int32_t W, int32_t nh, int32_t dh, uint64_t st) { LOAD_SYM(rocmk_naf_rope_nhwc_bf16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,p,H,W,nh,dh,st); }
int32_t rocmk_naf_na2d_bf16(uint64_t q, uint64_t k, uint64_t v, uint64_t o, int32_t H, int32_t W, int32_t h, int32_t w, int32_t nh, int32_t dqk, int32_t dv, int32_t kh, int32_t kw, float sc, uint64_t st) { LOAD_SYM(rocmk_naf_na2d_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(q,k,v,o,H,W,h,w,nh,dqk,dv,kh,kw,sc,st); }
int32_t rocmk_swin_window_attn_f16(uint64_t qkv, uint64_t rt, uint64_t ri, uint64_t sm, uint64_t o, int32_t nw, int32_t nmw, int32_t N, int32_t h, int32_t hd, float sc, uint64_t st) { LOAD_SYM(rocmk_swin_window_attn_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(qkv,rt,ri,sm,o,nw,nmw,N,h,hd,sc,st); }
int32_t rocmk_deform_conv2d_nhwc_f16(uint64_t x, uint64_t of, uint64_t mk, uint64_t w, uint64_t b, uint64_t y, int32_t H, int32_t W, int32_t Ci, int32_t Co, int32_t Kh, int32_t Kw, int32_t pd, int32_t sg, uint64_t st) { LOAD_SYM(rocmk_deform_conv2d_nhwc_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,of,mk,w,b,y,H,W,Ci,Co,Kh,Kw,pd,sg,st); }
int32_t rocmk_mh_qk_rmsnorm_rope_bf16(uint64_t q, uint64_t k, uint64_t qw, uint64_t kw, uint64_t cs, uint64_t sn, int32_t sq, int32_t sk, int32_t h, int32_t hd, int32_t qs, int32_t ks, int32_t dr, float ep, uint64_t st) { LOAD_SYM(rocmk_mh_qk_rmsnorm_rope_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(q,k,qw,kw,cs,sn,sq,sk,h,hd,qs,ks,dr,ep,st); }
int32_t rocmk_backproj_sample_bf16(uint64_t cr, uint64_t fm, uint64_t wc, float fp, float ms, float ir, int32_t fh, int32_t fw, int32_t C, int32_t N, int32_t cr_r, uint64_t of, int32_t os, int32_t oc, float wm, uint64_t st) { LOAD_SYM(rocmk_backproj_sample_bf16, int32_t, uint64_t, uint64_t, uint64_t, float, float, float, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t, int32_t, int32_t, float, uint64_t); return _fn(cr,fm,wc,fp,ms,ir,fh,fw,C,N,cr_r,of,os,oc,wm,st); }
int32_t rocmk_dense_conv3d_bf16(uint64_t x, uint64_t w, uint64_t b, uint64_t r, uint64_t y, int32_t D, int32_t H, int32_t W, int32_t Ci, int32_t Co, int32_t ks, uint64_t st) { LOAD_SYM(rocmk_dense_conv3d_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,w,b,r,y,D,H,W,Ci,Co,ks,st); }
int32_t rocmk_pixel_shuffle_3d_bf16(uint64_t x, uint64_t o, int32_t D, int32_t H, int32_t W, int32_t Co, uint64_t st) { LOAD_SYM(rocmk_pixel_shuffle_3d_bf16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,o,D,H,W,Co,st); }
int32_t rocmk_sparse_hash_build(uint64_t c, int32_t N, int32_t W, int32_t H, int32_t D, uint64_t k, uint64_t v, uint32_t cap, uint64_t st) { LOAD_SYM(rocmk_sparse_hash_build, int32_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t, uint64_t, uint32_t, uint64_t); return _fn(c,N,W,H,D,k,v,cap,st); }
int32_t rocmk_sparse_subm_conv3d_bf16(uint64_t f, uint64_t c, uint64_t k, uint64_t v, uint32_t cap, uint64_t w, uint64_t b, uint64_t o, int32_t N, int32_t W, int32_t H, int32_t D, int32_t Ci, int32_t Co, uint64_t st) { LOAD_SYM(rocmk_sparse_subm_conv3d_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(f,c,k,v,cap,w,b,o,N,W,H,D,Ci,Co,st); }
int32_t rocmk_render_mesh_normals(uint64_t v, uint64_t vn, uint64_t f, int32_t nf, uint64_t cam, int32_t res, uint64_t zb, uint64_t on, uint64_t om, uint64_t od, uint64_t st) { LOAD_SYM(rocmk_render_mesh_normals, int32_t, uint64_t, uint64_t, uint64_t, int32_t, uint64_t, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(v,vn,f,nf,cam,res,zb,on,om,od,st); }
int32_t rocmk_sparse_subdiv_gather_bf16(uint64_t s, uint64_t i, uint64_t o, int32_t m, int32_t c, uint64_t st) { LOAD_SYM(rocmk_sparse_subdiv_gather_bf16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(s,i,o,m,c,st); }
int32_t rocmk_sparse_skip_add_bf16(uint64_t h, uint64_t sk, int32_t m, int32_t co, int32_t cs, uint64_t st) { LOAD_SYM(rocmk_sparse_skip_add_bf16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t); return _fn(h,sk,m,co,cs,st); }
int32_t rocmk_rescale_cfg_euler_step_f32(uint64_t x, uint64_t vc, uint64_t vu, uint64_t ob, uint64_t n, float sg, float dt, float cfg, float ml, uint64_t st) { LOAD_SYM(rocmk_rescale_cfg_euler_step_f32, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, float, float, float, float, uint64_t); return _fn(x,vc,vu,ob,n,sg,dt,cfg,ml,st); }
int32_t rocmk_scatter_bg_tokens_bf16(uint64_t pf, uint64_t ki, uint64_t xf, uint64_t bf, uint64_t df, int32_t nf, int32_t nk, int32_t d, float sg, uint64_t st) { LOAD_SYM(rocmk_scatter_bg_tokens_bf16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(pf,ki,xf,bf,df,nf,nk,d,sg,st); }
int32_t rocmk_uv_eval_texels_pn(uint64_t v, uint64_t vn, uint64_t f, uint64_t fi, uint64_t b, uint64_t cp, int32_t k, uint64_t op, uint64_t on, uint64_t st) { LOAD_SYM(rocmk_uv_eval_texels_pn, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, uint64_t, uint64_t, uint64_t); return _fn(v,vn,f,fi,b,cp,k,op,on,st); }
int32_t rocmk_depth_edges_fade(uint64_t d, int32_t h, int32_t w, float oh, float th, uint64_t ku, uint64_t ff, uint64_t st) { LOAD_SYM(rocmk_depth_edges_fade, int32_t, uint64_t, int32_t, int32_t, float, float, uint64_t, uint64_t, uint64_t); return _fn(d,h,w,oh,th,ku,ff,st); }
int32_t rocmk_finalize_uv_proj(uint64_t nm, uint64_t dn, uint64_t cp, int32_t k, int32_t r, uint64_t orgb, uint64_t ov, uint64_t st) { LOAD_SYM(rocmk_finalize_uv_proj, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t, uint64_t, uint64_t); return _fn(nm,dn,cp,k,r,orgb,ov,st); }
int32_t rocmk_rgb_u8_to_f32(uint64_t s, uint64_t d, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_rgb_u8_to_f32, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(s,d,n,st); }
int32_t rocmk_rgb_f32_to_u8(uint64_t s, uint64_t d, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_rgb_f32_to_u8, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(s,d,n,st); }
int32_t rocmk_conv2d_nhwc_f16(uint64_t x, uint64_t w, uint64_t b, uint64_t r, uint64_t y, int32_t H, int32_t W, int32_t Ci, int32_t Co, int32_t Kh, int32_t Kw, int32_t sh, int32_t sw, int32_t ph, int32_t pw, uint64_t st) { LOAD_SYM(rocmk_conv2d_nhwc_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,w,b,r,y,H,W,Ci,Co,Kh,Kw,sh,sw,ph,pw,st); }
int32_t rocmk_fold_bn_conv_f16(uint64_t wo, uint64_t bc, uint64_t bw, uint64_t bb, uint64_t bm, uint64_t bv, uint64_t oo, uint64_t ob, int32_t Co, int32_t Ci, int32_t ka, float ep, uint64_t st) { LOAD_SYM(rocmk_fold_bn_conv_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, float, uint64_t); return _fn(wo,bc,bw,bb,bm,bv,oo,ob,Co,Ci,ka,ep,st); }
int32_t rocmk_birefnet_img_norm_f16(uint64_t r, uint64_t o, int32_t H, int32_t W, uint64_t st) { LOAD_SYM(rocmk_birefnet_img_norm_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(r,o,H,W,st); }
int32_t rocmk_swin_win_part_f16(uint64_t x, uint64_t o, int32_t H, int32_t W, int32_t C, int32_t wn, int32_t sh, uint64_t st) { LOAD_SYM(rocmk_swin_win_part_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,o,H,W,C,wn,sh,st); }
int32_t rocmk_swin_win_rev_f16(uint64_t wx, uint64_t o, int32_t H, int32_t W, int32_t C, int32_t wn, int32_t sh, uint64_t st) { LOAD_SYM(rocmk_swin_win_rev_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(wx,o,H,W,C,wn,sh,st); }
int32_t rocmk_swin_patch_merge_f16(uint64_t x, uint64_t o, int32_t H, int32_t W, int32_t C, uint64_t st) { LOAD_SYM(rocmk_swin_patch_merge_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t); return _fn(x,o,H,W,C,st); }
int32_t rocmk_concat_ch_f16(uint64_t a, uint64_t b, uint64_t o, int32_t hw, int32_t ca, int32_t cb, uint64_t st) { LOAD_SYM(rocmk_concat_ch_f16, int32_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t); return _fn(a,b,o,hw,ca,cb,st); }
int32_t rocmk_avgpool1x1_nhwc_f16(uint64_t x, uint64_t o, int32_t hw, int32_t C, uint64_t st) { LOAD_SYM(rocmk_avgpool1x1_nhwc_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(x,o,hw,C,st); }
int32_t rocmk_bcast_spatial_f16(uint64_t x, uint64_t o, int32_t hw, int32_t C, uint64_t st) { LOAD_SYM(rocmk_bcast_spatial_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t); return _fn(x,o,hw,C,st); }
int32_t rocmk_birefnet_patches_f16(uint64_t i, uint64_t o, int32_t H, int32_t W, int32_t th, int32_t tw, uint64_t st) { LOAD_SYM(rocmk_birefnet_patches_f16, int32_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, uint64_t); return _fn(i,o,H,W,th,tw,st); }
int32_t rocmk_sigmoid_to_u8_f16(uint64_t l, uint64_t o, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_sigmoid_to_u8_f16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(l,o,n,st); }
int32_t rocmk_orient_visible_faces(uint64_t v, uint64_t f, int32_t nf, uint64_t ca, int32_t nc, int32_t r, uint64_t zb, uint64_t vt, uint64_t st) { LOAD_SYM(rocmk_orient_visible_faces, int32_t, uint64_t, uint64_t, int32_t, uint64_t, int32_t, int32_t, uint64_t, uint64_t, uint64_t); return _fn(v,f,nf,ca,nc,r,zb,vt,st); }
int32_t rocmk_project_view_uv_cam16(uint64_t p, uint64_t n, uint64_t k, uint64_t cam, uint64_t vw, int32_t h, int32_t w, uint64_t dep, uint64_t kp, uint64_t fd, float be, uint64_t nm, uint64_t dn, uint64_t st) { LOAD_SYM(rocmk_project_view_uv_cam16, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, uint64_t, uint64_t, uint64_t, float, uint64_t, uint64_t, uint64_t); return _fn(p,n,k,cam,vw,h,w,dep,kp,fd,be,nm,dn,st); }
int32_t rocmk_depth_edges_fade_v2(uint64_t d, uint64_t vw, int32_t h, int32_t w, float oh, float th, uint64_t ku, uint64_t ff, uint64_t st) { LOAD_SYM(rocmk_depth_edges_fade_v2, int32_t, uint64_t, uint64_t, int32_t, int32_t, float, float, uint64_t, uint64_t, uint64_t); return _fn(d,vw,h,w,oh,th,ku,ff,st); }
int32_t rocmk_solid_remesh_mt(const float* vi, const int32_t* fi, int32_t nv, int32_t nf, int32_t gr, float sr, int32_t sp, float* ov, int32_t* of, int32_t mv, int32_t mf, int32_t* onv, int32_t* onf, uint64_t st) { LOAD_SYM(rocmk_solid_remesh_mt, int32_t, const float*, const int32_t*, int32_t, int32_t, int32_t, float, int32_t, float*, int32_t*, int32_t, int32_t, int32_t*, int32_t*, uint64_t); return _fn(vi,fi,nv,nf,gr,sr,sp,ov,of,mv,mf,onv,onf,st); }
int32_t rocmk_finalize_uv_proj_vcol(uint64_t nm, uint64_t dn, uint64_t cp, uint64_t fi, uint64_t br, uint64_t fc, uint64_t vc, uint64_t vk, int32_t k, uint64_t orgb, uint64_t ov, uint64_t st) { LOAD_SYM(rocmk_finalize_uv_proj_vcol, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int32_t, uint64_t, uint64_t, uint64_t); return _fn(nm,dn,cp,fi,br,fc,vc,vk,k,orgb,ov,st); }
int32_t rocmk_bf16_sub_out(uint64_t a, uint64_t b, uint64_t o, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_bf16_sub_out, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(a,b,o,n,st); }
int32_t rocmk_bf16_add_inplace(uint64_t d, uint64_t dl, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_bf16_add_inplace, int32_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(d,dl,n,st); }
int32_t rocmk_bf16_sub_l1_ratio(uint64_t a, uint64_t b, uint64_t p, uint64_t r, uint64_t s2, uint64_t n, uint64_t st) { LOAD_SYM(rocmk_bf16_sub_l1_ratio, int32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t); return _fn(a,b,p,r,s2,n,st); }
int32_t pfc_slot_copy_record(int32_t s) { LOAD_SYM(pfc_slot_copy_record, int32_t, int32_t); return _fn(s); }
int32_t pfc_slot_compute_wait_copy(int32_t s) { LOAD_SYM(pfc_slot_compute_wait_copy, int32_t, int32_t); return _fn(s); }
int32_t pfc_slot_compute_record(int32_t s) { LOAD_SYM(pfc_slot_compute_record, int32_t, int32_t); return _fn(s); }
int32_t pfc_slot_copy_wait_compute(int32_t s) { LOAD_SYM(pfc_slot_copy_wait_compute, int32_t, int32_t); return _fn(s); }
int32_t pfc_memcpy_h2h_raw(uint64_t d, uint64_t s, uint64_t b) { LOAD_SYM(pfc_memcpy_h2h_raw, int32_t, uint64_t, uint64_t, uint64_t); return _fn(d,s,b); }
int32_t pfc_host_register_ro(uint64_t a, uint64_t b) { LOAD_SYM(pfc_host_register_ro, int32_t, uint64_t, uint64_t); return _fn(a,b); }
void pfc_host_unregister(uint64_t a) { LOAD_SYM_VOID(pfc_host_unregister, uint64_t); _fn(a); }
