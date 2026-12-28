# Blood3D — Pure-Blood GPU 3D Generation Engine

> **Zero Python. Zero PyTorch. Zero Shims. 100% Pure [Blood](https://github.com/blood-lang/blood) + Native GPU Compute Kernels.**

---

## Tell Your AI Agent to Set This Up

Copy and paste this prompt into your AI coding assistant (Claude Code, Antigravity, Codex, T3 Code, Cursor, etc.) to install, build, and configure **Blood3D** for your hardware automatically:

```text
Set up Blood3D from https://github.com/UwUCammie/blood3d on my computer.
1. Clone https://github.com/UwUCammie/blood3d and check if the Blood compiler (`blood`) and ROCm (`hipcc`) are installed (install or report anything missing).
2. Detect my GPU architecture (e.g. `rocminfo` / `lspci`) and build `libblood_rocm_infer.so`, `libblood_hip_kernels.so`, and the Pure-Blood `blood3d` release binary (`blood build --release -o build/blood3d blood3d_cli`) installed into `~/.local/bin/blood3d` (and symlink/copy as `~/.local/bin/gen3d`) and `~/.local/lib/`.
3. Run `blood3d status` and `blood3d profiles` to confirm my GPU and auto-selected hardware optimization profile (and verify VRAM headroom). If my GPU doesn't have a dedicated profile in `crates/pf_cuda/profiles.blood` yet, let me know so we can add one!
4. Install the bundled AI skill from `skills/comfy3d/SKILL.md` into my AI assistant's skills directory (e.g. `~/.gemini/config/skills/comfy3d/SKILL.md` and/or `~/.claude/skills/comfy3d/SKILL.md`), replacing `$BLOOD3D_DIR` with the cloned repo path so that whenever I type `blood3d` or `comfy3d` with an image, you automatically generate the 4K PBR `.glb`, render the finished textured model on a dark-grey studio backdrop (via Baku `ba` if installed, or `blood3d`'s built-in `preview_png`), and embed the rendered preview directly in chat without asking — never showing raw purple normal maps.
5. Configure `BLOOD3D_MODELS_DIR` to point to my model checkpoints directory (or tell me which `.safetensors` checkpoints I need to download) and run `blood test blood3d_rig` to verify everything works.
```

---

## What is Blood3D?

**Blood3D** is an end-to-end **Image / Multi-View / Turnaround Sheet → 1024³ Watertight 4K PBR `.glb` 3D Asset & Auto-Rig Engine** written in **Pure Blood** (`blood 0.0.23`), completely replacing Python, PyTorch, FastAPI, and bloated glue frameworks with a single `4.7 MB` native binary (`2.4 MB` warm RSS — **253× less RAM** than Python) driving native GPU compute kernels directly.

### Pipeline Highlights
- **BiRefNet Foreground Matting (Pure Blood + Wave32 HIP):** Full Swin-Large 12×12 + ASPP Deformable Conv2d matting with fused BatchNorm folding (`~120 ms` @ `1024×1024`).
- **Pixal3D Multi-View 1024³ Geometry (Pure Blood + Wave32 HIP):** DINOv3-L/16 NAF + 3-stage exact-BF16 sparse 3D flow-matching (`32³ → 64³ → 1024³`) + Shape VAE + `512³` tight-seal watertight solid remeshing + `180K`-triangle strict QEM decimation + 2-pass Taubin polish + cohesive 14-axis PCA UV unwrapping & bitmask atlas packing (`0` boundary edges, `0` non-manifold edges).
- **UltraTex 4K PBR Painter (Pure Blood + Wave32 INT8 WMMA):** FLUX.2-Klein 9B INT8 ConvRot-256 + instant BF16 LoRA bypass swap (Albedo + cleaned dielectric Metallic/Roughness), XOR-swizzled **Wave32 FULL-INT8 WMMA SageAttention**, **Pure-Blood FBCache**, **Dual-Resolution PBR (`1024px` Albedo / `640px` MR)**, zero-copy `mmap` pinned async DMA streaming, 6-px depth-aware macro-occlusion bleed guard + white/black halo rejection, 4K GPU UV rasterization + 6-view projection + 3D surface color diffusion + JFA fill (`< 170 ms`), and **automatic 2×2 dark-grey studio 4-angle shaded preview PNG (`<out_stem>_preview.png`)** returned in stdout JSON!
- **Pure-Blood Anatomical Auto-Rigging (`blood3d rig-plan`) + Self-Contained Baku Studio Stage (`scripts/apply_blood_rig.js`):** 25-bone A-pose / T-pose rig planner with Z-sliced arm tracking, touching-thigh crotch isolation, tail/wing centering, zero cuff leaks, and `styleMode: 'anime' | 'pbr'` dark-grey studio Cycles presentation.
- **Bundled AI Skill (`skills/comfy3d/SKILL.md`):** Drop-in skill for Claude Code / Antigravity / T3 Code / Codex that automatically runs `blood3d`, renders the finished textured `.glb` (via Baku or built-in `preview_png`), and embeds the final 4-angle showcase directly in chat.
- **Multi-View Turnaround Sheet Auto-Splitter (`--sheet`):** Automatically foreground-segments, splits, and foot-baseline-aligns 2/3/4-panel character sheets in Pure Blood.

---

## Hardware Auto-Optimization Profiles (Built for Community Expansion!)

Blood3D automatically detects your GPU architecture at startup via [`crates/pf_cuda/profiles.blood`](crates/pf_cuda/profiles.blood) and applies hardware-tuned kernel, FBCache, Dual-Res MR, and VRAM headroom settings with zero manual configuration:

| Profile ID | Target Hardware | Status | Key Optimizations |
|---|---|---|---|
| `amd-rdna3-gfx1100` | **AMD Radeon RX 7900 XT / XTX / W7900** (`gfx1100`, RDNA 3) | **Verified First-Class** | Wave32 INT8 WMMA SageAttention (`63.1 TOPS`), ConvRot-256 INT8 Linear, FBCache, Dual-Res `1024/640` PBR, Zero-Copy `mmap` Async DMA (`>= 3 GB` free VRAM buffer) |
| `generic-safe` | Other / Unverified GPUs | Built-in Fallback | Safe conservative scratch & headroom defaults until a tuned profile is contributed |
| *Your GPU here!* | AMD RDNA 3 (`gfx1101`/`1102`), RDNA 4 (`gfx1200`/`1201`), CDNA (`gfx90a`/`942`), NVIDIA (`sm_89`/`90`/`120`) | **Contributions Welcome!** | Open & claim a [GPU Profile Issue](.github/ISSUE_TEMPLATE/gpu_profile.yml) — see [CONTRIBUTING.md](CONTRIBUTING.md) |

Run `blood3d status` to inspect live GPU telemetry + your active auto-selected profile, or `blood3d profiles` to list all registered profiles.

---

## Verified RX 7900 XT (`gfx1100`) Benchmarks

Full 4-view `1024×1024` character → `180K` watertight tris + `4K` PBR Albedo & MetallicRoughness `.glb` on **AMD Radeon RX 7900 XT (20 GB)** while running concurrent desktop apps (`~7.4 GB` desktop VRAM active):

| Metric | Baseline Pure-Blood v1 | Optimized Pure-Blood v2 (`amd-rdna3-gfx1100`) | Improvement |
|---|---:|---:|---:|
| **End-to-End Total Time** | `186.54 s` | **`94.57 s`** | **`1.97× faster`** (`512³` remesh + exact BF16 geometry) |
| **UltraTex 4K PBR Total** | `158.87 s` | **`67.57 s`** | **`2.35× faster`** |
| Albedo Diffusion (`1024px`) | `82.30 s` | **`33.93 s`** | **`2.43× faster`** |
| Metallic/Roughness Diffusion | `51.58 s` | **`9.17 s`** | **`5.62× faster`** |
| Attention Kernel (`32×16K×128`) | `151.04 ms` (BF16) | **`66.51 ms`** (Wave32 INT8 WMMA) | **`2.27× faster`** (`cos_sim=0.999971`) |
| Peak System VRAM | `20,101 MB` (`0.35 GB` free) | **`17,299 MB`** (**`3.09 GB` free buffer**) | **`-2.80 GB` VRAM, zero desktop stutter** |
| Warm Daemon RAM | `1,132.7 MB` (Python) | **`2.43 MB`** (Pure Blood) | **`253× less RAM`** |

---

## Building from Source (AMD RDNA 3 `gfx1100`)

### Prerequisites
- **Blood compiler** (`blood` `>= 0.0.23`, in `$PATH` or `~/.blood/bin`)
- **ROCm / HIP** (`hipcc`, `hipblas`) for AMD GPUs
- Model checkpoints in `$BLOOD3D_MODELS_DIR` (or `$COMFYUI_DIR/models`):
  - `background_removal/birefnet.safetensors`
  - `clip_vision/dino_v3_L_naf_fp32.safetensors`
  - `diffusion_models/pixal3d_multiview_int8_convrot.safetensors`
  - `vae/trellis_2_shape_vae_bf16.safetensors`
  - `diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors`
  - `vae/ultratex_flux2_vae_fp32.safetensors`
  - `embeddings/flux-2-klein-9b_empty_prompt.safetensors`
  - `loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors`
  - `loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors`

### Build & Install
```sh
# 1. Build native Wave32 GPU inference & rasterizer libraries (adjust --offload-arch for your GPU)
mkdir -p build ~/.local/lib ~/.local/bin

hipcc --offload-arch=gfx1100 -O3 -fPIC -shared \
  crates/pf_cuda/hipsrc/rocm_infer_runtime.hip \
  -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lhipblas \
  -o build/libblood_rocm_infer.so

hipcc --offload-arch=gfx1100 -O3 -fPIC -shared \
  blood3d_rocm/hipsrc/rocm_kernels.hip \
  -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 \
  -o build/libblood_hip_kernels.so

cp -f build/libblood_rocm_infer.so build/libblood_hip_kernels.so ~/.local/lib/

# 2. Build the Pure-Blood CLI binary
blood build --release -o build/blood3d blood3d_cli
cp -f build/blood3d ~/.local/bin/blood3d
cp -f build/blood3d ~/.local/bin/gen3d

# 3. Verify GPU profile & rig planner tests
blood3d status
blood3d profiles
blood test blood3d_rig
```

### Usage
```sh
# Multi-view orthographic PNGs -> 180K watertight 4K PBR .glb
blood3d native-3d \
  --front front.png --left left.png --back back.png --right right.png \
  --out character_raw.glb --debug-dir ./debug

# Direct 2/3/4-panel turnaround character sheet -> 4K PBR .glb
blood3d native-3d --sheet turnaround_sheet.png --out character_raw.glb

# Pure-Blood 25-bone anatomical auto-rig plan
blood3d rig-plan character_raw.glb > rig_plan.json

# Zero-copy GLB mesh audit
blood3d inspect character_raw.glb
```

---

## Contributing (READ THIS FIRST — Humans & AI Agents!)

We enforce **two strict rules** on every contribution (see [CONTRIBUTING.md](CONTRIBUTING.md)):

1. **Issue-Before-Work & Claim Protocol:** You **MUST** open (or find) a GitHub Issue and post a `Claiming this issue` comment *before* writing code, and link `Fixes #<issue>` in your PR. This prevents multiple AI agents or contributors from colliding on the same task.
2. **100% Pure Blood — ZERO Shims:** All host logic, orchestration, math, profiling, benchmarks, and GPU profile selection MUST be written in **Blood** (`.blood`). Pull requests adding Python scripts, Bash wrappers, or non-Blood host shims are rejected automatically by CI.
