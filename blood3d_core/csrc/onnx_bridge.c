// Native C11 ONNX Runtime bridge for Blood (0 MB GPU VRAM, zero Python).
// Dynamically loads libonnxruntime.so.1.32.0 via dlopen and caches up to 4 YOLO sessions.

#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <dlfcn.h>
#include <pthread.h>

#include "onnxruntime_c_api.h"

typedef const OrtApiBase* (*ort_get_api_base_fn)(void);

typedef struct {
    char path[512];
    OrtSession* session;
    char input_name[128];
    char output_name[128];
} CachedSession;

static pthread_mutex_t g_ort_mu = PTHREAD_MUTEX_INITIALIZER;
static void* g_ort_lib = NULL;
static const OrtApi* g_ort = NULL;
static OrtEnv* g_env = NULL;
static OrtMemoryInfo* g_mem_info = NULL;
static CachedSession g_sessions[8];
static int g_num_sessions = 0;

static int init_ort(void) {
    if (g_ort != NULL && g_env != NULL) return 0;
    const char* env_ort = getenv("ONNXRUNTIME_LIB_PATH");
    const char* candidates[6];
    int n = 0;
    if (env_ort && env_ort[0]) candidates[n++] = env_ort;
    candidates[n++] = "/usr/local/lib/libonnxruntime.so";
    candidates[n++] = "/usr/lib/libonnxruntime.so";
    candidates[n++] = "libonnxruntime.so";
    candidates[n] = NULL;
    for (int i = 0; candidates[i] != NULL; ++i) {
        g_ort_lib = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
        if (g_ort_lib != NULL) break;
    }
    if (!g_ort_lib) return -1;

    ort_get_api_base_fn get_base = (ort_get_api_base_fn)dlsym(g_ort_lib, "OrtGetApiBase");
    if (!get_base) return -2;
    const OrtApiBase* base = get_base();
    if (!base || !base->GetApi) return -3;
    g_ort = base->GetApi(17);
    if (!g_ort) g_ort = base->GetApi(1);
    if (!g_ort) return -4;

    OrtStatus* st = g_ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "blood3d", &g_env);
    if (st) { g_ort->ReleaseStatus(st); return -5; }

    st = g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &g_mem_info);
    if (st) { g_ort->ReleaseStatus(st); return -6; }
    return 0;
}

static CachedSession* get_or_load_session(const char* model_path) {
    pthread_mutex_lock(&g_ort_mu);
    if (init_ort() != 0) {
        pthread_mutex_unlock(&g_ort_mu);
        return NULL;
    }
    for (int i = 0; i < g_num_sessions; ++i) {
        if (strcmp(g_sessions[i].path, model_path) == 0) {
            CachedSession* found = &g_sessions[i];
            pthread_mutex_unlock(&g_ort_mu);
            return found;
        }
    }
    if (g_num_sessions >= 8) {
        pthread_mutex_unlock(&g_ort_mu);
        return NULL;
    }

    OrtSessionOptions* opts = NULL;
    OrtStatus* st = g_ort->CreateSessionOptions(&opts);
    if (st) { g_ort->ReleaseStatus(st); pthread_mutex_unlock(&g_ort_mu); return NULL; }
    (void)g_ort->SetIntraOpNumThreads(opts, 4);
    (void)g_ort->SetInterOpNumThreads(opts, 1);
    (void)g_ort->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_BASIC);

    OrtSession* sess = NULL;
    st = g_ort->CreateSession(g_env, model_path, opts, &sess);
    g_ort->ReleaseSessionOptions(opts);
    if (st || !sess) {
        if (st) g_ort->ReleaseStatus(st);
        pthread_mutex_unlock(&g_ort_mu);
        return NULL;
    }

    OrtAllocator* alloc = NULL;
    st = g_ort->GetAllocatorWithDefaultOptions(&alloc);
    if (st || !alloc) {
        if (st) g_ort->ReleaseStatus(st);
        g_ort->ReleaseSession(sess);
        pthread_mutex_unlock(&g_ort_mu);
        return NULL;
    }

    char* in_name = NULL;
    char* out_name = NULL;
    st = g_ort->SessionGetInputName(sess, 0, alloc, &in_name);
    if (st) { g_ort->ReleaseStatus(st); g_ort->ReleaseSession(sess); pthread_mutex_unlock(&g_ort_mu); return NULL; }
    st = g_ort->SessionGetOutputName(sess, 0, alloc, &out_name);
    if (st) {
        g_ort->ReleaseStatus(st);
        (void)g_ort->AllocatorFree(alloc, in_name);
        g_ort->ReleaseSession(sess);
        pthread_mutex_unlock(&g_ort_mu);
        return NULL;
    }

    CachedSession* cs = &g_sessions[g_num_sessions++];
    snprintf(cs->path, sizeof(cs->path), "%s", model_path);
    cs->session = sess;
    snprintf(cs->input_name, sizeof(cs->input_name), "%s", in_name);
    snprintf(cs->output_name, sizeof(cs->output_name), "%s", out_name);
    (void)g_ort->AllocatorFree(alloc, in_name);
    (void)g_ort->AllocatorFree(alloc, out_name);
    pthread_mutex_unlock(&g_ort_mu);
    return cs;
}

// Run single-class YOLOv8/v11 detector on RGB8 image (width x height x 3)
// Writes highest-confidence detection (conf, x0, y0, x1, y1 normalized 0..1) into out_box[5].
// Returns: 1 if box found >= conf_thresh, 0 if no detection, <0 on error.
int32_t blood_onnx_detect_top_box(
    const char* model_path,
    const uint8_t* rgb,
    int32_t w,
    int32_t h,
    int32_t input_size,
    float conf_thresh,
    float* out_box5
) {
    if (!model_path || !rgb || w <= 0 || h <= 0 || input_size <= 0 || !out_box5) return -1;
    CachedSession* cs = get_or_load_session(model_path);
    if (!cs) return -2;

    float scale = fminf((float)input_size / (float)w, (float)input_size / (float)h);
    int32_t nw = (int32_t)lroundf((float)w * scale);
    int32_t nh = (int32_t)lroundf((float)h * scale);
    if (nw < 1) nw = 1;
    if (nh < 1) nh = 1;
    int32_t px = (input_size - nw) / 2;
    int32_t py = (input_size - nh) / 2;

    size_t plane = (size_t)input_size * (size_t)input_size;
    float* tensor_data = (float*)malloc(3 * plane * sizeof(float));
    if (!tensor_data) return -3;

    // Fill letterbox gray 114/255
    float pad_val = 114.0f / 255.0f;
    for (size_t i = 0; i < 3 * plane; ++i) tensor_data[i] = pad_val;

    // Bilinear resize RGB -> NCHW float32 [0..1]
    for (int32_t dy = 0; dy < nh; ++dy) {
        float sy = ((float)dy + 0.5f) * ((float)h / (float)nh) - 0.5f;
        int32_t y0 = (int32_t)floorf(sy);
        float fy = sy - (float)y0;
        int32_t y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y1 >= h) y1 = h - 1;
        if (y0 >= h) y0 = h - 1;

        size_t dst_row = (size_t)(py + dy) * (size_t)input_size + (size_t)px;
        for (int32_t dx = 0; dx < nw; ++dx) {
            float sx = ((float)dx + 0.5f) * ((float)w / (float)nw) - 0.5f;
            int32_t x0 = (int32_t)floorf(sx);
            float fx = sx - (float)x0;
            int32_t x1 = x0 + 1;
            if (x0 < 0) x0 = 0;
            if (x1 >= w) x1 = w - 1;
            if (x0 >= w) x0 = w - 1;

            const uint8_t* p00 = rgb + ((size_t)y0 * (size_t)w + (size_t)x0) * 3;
            const uint8_t* p01 = rgb + ((size_t)y0 * (size_t)w + (size_t)x1) * 3;
            const uint8_t* p10 = rgb + ((size_t)y1 * (size_t)w + (size_t)x0) * 3;
            const uint8_t* p11 = rgb + ((size_t)y1 * (size_t)w + (size_t)x1) * 3;
            float w00 = (1.0f - fx) * (1.0f - fy);
            float w01 = fx * (1.0f - fy);
            float w10 = (1.0f - fx) * fy;
            float w11 = fx * fy;

            size_t idx = dst_row + (size_t)dx;
            for (int c = 0; c < 3; ++c) {
                float v = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                tensor_data[c * plane + idx] = v * (1.0f / 255.0f);
            }
        }
    }

    int64_t dims[4] = {1, 3, (int64_t)input_size, (int64_t)input_size};
    OrtValue* input_tensor = NULL;
    OrtStatus* st = g_ort->CreateTensorWithDataAsOrtValue(
        g_mem_info, tensor_data, 3 * plane * sizeof(float),
        dims, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensor
    );
    if (st || !input_tensor) {
        if (st) g_ort->ReleaseStatus(st);
        free(tensor_data);
        return -4;
    }

    const char* in_names[1] = { cs->input_name };
    const char* out_names[1] = { cs->output_name };
    OrtValue* output_tensor = NULL;
    st = g_ort->Run(cs->session, NULL, in_names, (const OrtValue* const*)&input_tensor, 1, out_names, 1, &output_tensor);
    g_ort->ReleaseValue(input_tensor);
    free(tensor_data);
    if (st || !output_tensor) {
        if (st) g_ort->ReleaseStatus(st);
        return -5;
    }

    OrtTensorTypeAndShapeInfo* info = NULL;
    st = g_ort->GetTensorTypeAndShape(output_tensor, &info);
    if (st || !info) {
        if (st) g_ort->ReleaseStatus(st);
        g_ort->ReleaseValue(output_tensor);
        return -6;
    }
    size_t ndims = 0;
    (void)g_ort->GetDimensionsCount(info, &ndims);
    int64_t odims[4] = {0, 0, 0, 0};
    if (ndims <= 4) (void)g_ort->GetDimensions(info, odims, ndims);
    g_ort->ReleaseTensorTypeAndShapeInfo(info);

    float* out_data = NULL;
    st = g_ort->GetTensorMutableData(output_tensor, (void**)&out_data);
    if (st || !out_data || ndims < 3) {
        if (st) g_ort->ReleaseStatus(st);
        g_ort->ReleaseValue(output_tensor);
        return -7;
    }

    // Handle both (1, C, A) and (1, A, C) YOLO output layouts
    int64_t d1 = odims[1];
    int64_t d2 = odims[2];
    int transposed = (d1 < d2) ? 1 : 0; // transposed => (C, A) where C = d1, A = d2
    int64_t n_anchors = transposed ? d2 : d1;
    int64_t n_attrs = transposed ? d1 : d2;

    float best_score = -1.0f;
    int64_t best_a = -1;
    for (int64_t a = 0; a < n_anchors; ++a) {
        float sc = -1.0f;
        for (int64_t k = 4; k < n_attrs; ++k) {
            float v = transposed ? out_data[k * n_anchors + a] : out_data[a * n_attrs + k];
            if (v > sc) sc = v;
        }
        if (sc > best_score) {
            best_score = sc;
            best_a = a;
        }
    }

    int32_t found = 0;
    if (best_a >= 0 && best_score >= conf_thresh) {
        float cx = transposed ? out_data[0 * n_anchors + best_a] : out_data[best_a * n_attrs + 0];
        float cy = transposed ? out_data[1 * n_anchors + best_a] : out_data[best_a * n_attrs + 1];
        float bw = transposed ? out_data[2 * n_anchors + best_a] : out_data[best_a * n_attrs + 2];
        float bh = transposed ? out_data[3 * n_anchors + best_a] : out_data[best_a * n_attrs + 3];

        float x0 = fmaxf(0.0f, (cx - bw * 0.5f - (float)px) / scale) / (float)w;
        float y0 = fmaxf(0.0f, (cy - bh * 0.5f - (float)py) / scale) / (float)h;
        float x1 = fminf((float)w, (cx + bw * 0.5f - (float)px) / scale) / (float)w;
        float y1 = fminf((float)h, (cy + bh * 0.5f - (float)py) / scale) / (float)h;
        if (x1 > x0 && y1 > y0) {
            out_box5[0] = best_score;
            out_box5[1] = x0;
            out_box5[2] = y0;
            out_box5[3] = x1;
            out_box5[4] = y1;
            found = 1;
        }
    }

    g_ort->ReleaseValue(output_tensor);
    return found;
}
