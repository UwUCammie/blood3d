// Minimal Linux OS + dynamic ROCm HIP kernel dispatcher for Blood:
//  - posix_fadvise(DONTNEED) page-cache eviction & malloc_trim(0)
//  - Fast CPU FP32->BF16 converter
//  - Lazy dlopen loader for libblood_hip_kernels.so (gfx1100 Wave32 HIP + hipBLAS)
//    so Blood binaries & cdylibs work cleanly everywhere with zero LD_LIBRARY_PATH needed.

#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <malloc.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/mman.h>

int32_t blood_sys_drop_page_cache(const char* path) {
    if (!path || !path[0]) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    int rc = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    return rc;
}

int32_t blood_sys_trim_heap(void) {
    return malloc_trim(0);
}

void blood_cpu_fp32_to_bf16(const float* src, uint16_t* dst, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        uint32_t bits;
        memcpy(&bits, &src[i], sizeof(bits));
        uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
        dst[i] = (uint16_t)((bits + rounding_bias) >> 16);
    }
}

uint64_t blood_sys_mmap_ro(const char* path, uint64_t* out_size) {
    if (!path || !out_size) return 0;
    *out_size = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return 0;
    }
    void* p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return 0;
    madvise(p, (size_t)st.st_size, MADV_SEQUENTIAL);
    *out_size = (uint64_t)st.st_size;
    return (uint64_t)(uintptr_t)p;
}

int32_t blood_sys_munmap_ro(uint64_t addr, uint64_t size) {
    if (addr == 0 || size == 0) return 0;
    void* p = (void*)(uintptr_t)addr;
    madvise(p, (size_t)size, MADV_DONTNEED);
    return munmap(p, (size_t)size);
}

// ---------------------------------------------------------------------------
// Dynamic ROCm HIP Kernel Loader (zero LD_LIBRARY_PATH requirement)
// ---------------------------------------------------------------------------

static void* g_hip_lib = NULL;
static pthread_mutex_t g_hip_lib_mu = PTHREAD_MUTEX_INITIALIZER;

static void* get_hip_lib(void) {
    pthread_mutex_lock(&g_hip_lib_mu);
    if (g_hip_lib != NULL) {
        void* h = g_hip_lib;
        pthread_mutex_unlock(&g_hip_lib_mu);
        return h;
    }
    char env_buf[4096];
    char home_buf[4096];
    const char* env_dir = getenv("BLOOD3D_LIB_DIR");
    const char* home = getenv("HOME");
    const char* paths[8];
    int n = 0;
    if (env_dir && env_dir[0]) {
        snprintf(env_buf, sizeof(env_buf), "%s/libblood_hip_kernels.so", env_dir);
        paths[n++] = env_buf;
    }
    if (home && home[0]) {
        snprintf(home_buf, sizeof(home_buf), "%s/.local/lib/libblood_hip_kernels.so", home);
        paths[n++] = home_buf;
    }
    paths[n++] = "./build/libblood_hip_kernels.so";
    paths[n++] = "./blood3d_rocm/hipsrc/libblood_hip_kernels.so";
    paths[n++] = "/usr/local/lib/libblood_hip_kernels.so";
    paths[n++] = "libblood_hip_kernels.so";
    paths[n] = NULL;
    for (int i = 0; paths[i] != NULL; ++i) {
        void* h = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
        if (h != NULL) {
            g_hip_lib = h;
            pthread_mutex_unlock(&g_hip_lib_mu);
            return h;
        }
    }
    pthread_mutex_unlock(&g_hip_lib_mu);
    return NULL;
}

int32_t blood_hip_mem_info(uint64_t* free_bytes, uint64_t* total_bytes) {
    typedef int32_t (*fn_t)(uint64_t*, uint64_t*);
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_mem_info");
    return fn ? fn(free_bytes, total_bytes) : -101;
}

int32_t blood_hip_device_name(char* buf, int32_t buf_len) {
    typedef int32_t (*fn_t)(char*, int32_t);
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_device_name");
    return fn ? fn(buf, buf_len) : -101;
}

int32_t blood_hip_sync(void) {
    typedef int32_t (*fn_t)(void);
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_sync");
    return fn ? fn() : -101;
}

int32_t blood_hip_rasterize_uv(
    uint64_t faces_ptr, uint64_t uvs_ptr, uint32_t num_faces, int32_t res,
    uint64_t out_face_idx_ptr, uint64_t out_bary_ptr, uint64_t out_cov_ptr, uint64_t stream_ptr
) {
    typedef int32_t (*fn_t)(uint64_t, uint64_t, uint32_t, int32_t, uint64_t, uint64_t, uint64_t, uint64_t);
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_rasterize_uv");
    return fn ? fn(faces_ptr, uvs_ptr, num_faces, res, out_face_idx_ptr, out_bary_ptr, out_cov_ptr, stream_ptr) : -101;
}

int32_t blood_hip_jfa_fill(
    uint64_t img_ptr, uint64_t mask_ptr, int32_t H, int32_t W, int32_t C,
    uint64_t out_ptr, uint64_t stream_ptr
) {
    typedef int32_t (*fn_t)(uint64_t, uint64_t, int32_t, int32_t, int32_t, uint64_t, uint64_t);
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_jfa_fill");
    return fn ? fn(img_ptr, mask_ptr, H, W, C, out_ptr, stream_ptr) : -101;
}

int32_t blood_hip_project_view_uv(
    uint64_t P_ptr, uint64_t N_ptr, uint64_t K,
    float eye_x, float eye_y, float eye_z,
    float fx_x, float fx_y, float fx_z,
    float rx_x, float rx_y, float rx_z,
    float ux_x, float ux_y, float ux_z,
    float tan_half_fov, float ortho_half, int32_t is_ortho,
    uint64_t view_ptr, int32_t H, int32_t W, int32_t C_view,
    uint64_t depth_ptr, int32_t Hd, int32_t Wd,
    uint64_t keep_ptr, uint64_t fades_ptr, float blend_exp,
    uint64_t num_ptr, uint64_t den_ptr, uint64_t alpha_ptr, uint64_t conf_ptr,
    uint64_t stream_ptr
) {
    typedef int32_t (*fn_t)(
        uint64_t, uint64_t, uint64_t,
        float, float, float, float, float, float, float, float, float, float, float, float,
        float, float, int32_t,
        uint64_t, int32_t, int32_t, int32_t,
        uint64_t, int32_t, int32_t,
        uint64_t, uint64_t, float,
        uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
    );
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_project_view_uv");
    return fn ? fn(
        P_ptr, N_ptr, K,
        eye_x, eye_y, eye_z, fx_x, fx_y, fx_z, rx_x, rx_y, rx_z, ux_x, ux_y, ux_z,
        tan_half_fov, ortho_half, is_ortho,
        view_ptr, H, W, C_view, depth_ptr, Hd, Wd, keep_ptr, fades_ptr, blend_exp,
        num_ptr, den_ptr, alpha_ptr, conf_ptr, stream_ptr
    ) : -101;
}

int32_t blood_hip_lora_release_scratch(void) {
    typedef int32_t (*fn_t)(void);
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_lora_release_scratch");
    return fn ? fn() : -101;
}

int32_t blood_hip_lora_bypass_bf16_inplace(
    uint64_t x_ptr, uint64_t base_out_ptr, uint64_t down_ptr, uint64_t up_ptr,
    int32_t M, int32_t K, int32_t R, int32_t N, float scale, uint64_t stream_ptr
) {
    typedef int32_t (*fn_t)(uint64_t, uint64_t, uint64_t, uint64_t, int32_t, int32_t, int32_t, int32_t, float, uint64_t);
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_lora_bypass_bf16_inplace");
    return fn ? fn(x_ptr, base_out_ptr, down_ptr, up_ptr, M, K, R, N, scale, stream_ptr) : -101;
}

int32_t blood_hip_fp32_to_bf16(uint64_t src_ptr, uint64_t dst_ptr, uint64_t n, uint64_t stream_ptr) {
    typedef int32_t (*fn_t)(uint64_t, uint64_t, uint64_t, uint64_t);
    void* h = get_hip_lib();
    if (!h) return -100;
    fn_t fn = (fn_t)dlsym(h, "blood_hip_fp32_to_bf16");
    return fn ? fn(src_ptr, dst_ptr, n, stream_ptr) : -101;
}

