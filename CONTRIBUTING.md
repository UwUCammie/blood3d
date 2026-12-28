# Contributing to Blood3D

Thank you for helping push **Blood3D** forward! This repository is built to be **100% Pure Blood** — ultra-fast, tiny memory footprint, hardware-optimized, and strictly coordinated so human developers and AI coding agents never duplicate or overwrite each other's work.

Read and follow **every rule** below before opening a branch or writing a single line of code.

---

## 1. Mandatory Issue-Before-Work & Claim Protocol (Humans & AI Agents)

> **NO UNCLAIMED OR UNTRACKED WORK.** Every PR must link to an existing GitHub Issue that you explicitly claimed *before* starting work. This prevents multiple AI agents or contributors from working on the same kernel, optimization, or bug simultaneously.

1. **Search open Issues & PRs first.** Check whether someone has already filed or claimed the task.
2. **Open an Issue before coding** using one of our templates (`.github/ISSUE_TEMPLATE/`):
   - **Feature / Optimization / Task** (`feature_or_task.yml`)
   - **New GPU Hardware Profile** (`gpu_profile.yml`)
   - **Bug Report** (`bug_report.yml`)
3. **Claim the Issue explicitly.** Before starting work, post a comment on the issue:
   ```text
   Claiming this issue.
   Scope: <exact files / crates I will touch>
   Branch: <branch-name>
   ETA: <rough estimate>
   ```
   - If another human or agent already posted an active claim within the last **24 hours** (or has an open Draft/Ready PR), **DO NOT start competing work on that issue**. Pick a different issue or coordinate in the issue comments first.
   - If you abandon or pause an issue for > 24 hours, post an `Unclaiming` comment so others can take over cleanly.
4. **Link the Issue in your PR.** Every Pull Request description MUST contain `Fixes #<issue-number>` or `Closes #<issue-number>`. PRs without a linked, claimed issue will be closed automatically.

---

## 2. 100% Pure Blood Policy — ZERO Shims, ZERO Python

Blood3D exists to eliminate Python, PyTorch, Bash wrapper chains, and bloated glue layers from 3D AI inference.

- **All host code MUST be written in Blood (`.blood`)**: CLI, daemon, MCP server, pipelines, safetensors streaming, QEM decimation, UV unwrapping/packing, auto-rigging, math, telemetry, and GPU hardware profile dispatch.
- **NO Python (`.py`), NO PyTorch, NO Node/TS host runners, NO Bash/shell wrapper shims, NO Rust/Go/C++ host reimplementations.**
- **GPU Compute Kernels**: Only native device ISA kernel sources (e.g., `.hip` for AMD ROCm Wave32/Wave64, `.cu` / PTX for NVIDIA CUDA) and minimal `extern service` ABI bindings required for the Blood compiler to invoke GPU drivers directly are permitted. Do not move host orchestration logic into C/C++ or external scripts.
- **CI Enforcement**: `.github/workflows/pure-blood-guard.yml` automatically rejects PRs that introduce `.py`, `.sh` runtime wrappers, or unapproved host-language shims.

---

## 3. Adding Hardware-Specific GPU Optimization Profiles

Blood3D auto-detects the local GPU at runtime and applies the matching Pure-Blood optimization profile from [`crates/pf_cuda/profiles.blood`](crates/pf_cuda/profiles.blood).

We start with our first-class **AMD RDNA 3 (`gfx1100` — RX 7900 XT / XTX / W7900) Wave32 WMMA** profile and welcome community-contributed profiles for other GPUs (AMD RDNA 3 `gfx1101`/`gfx1102`, RDNA 4 `gfx1200`/`gfx1201`, CDNA `gfx90a`/`gfx942`, NVIDIA Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120`, etc.).

### How to Contribute a GPU Profile
1. Open and claim a **GPU Hardware Profile** issue (`gpu_profile.yml`) naming the exact target architecture (e.g., `amd-rdna4-gfx1200` or `nvidia-blackwell-sm120`).
2. Add your Pure-Blood constructor function in `crates/pf_cuda/profiles.blood` (e.g. `pub fn profile_amd_rdna4_gfx1200() -> GpuOptimizationProfile`).
3. Register it in BOTH:
   - `registered_gpu_profiles()` (so `blood3d profiles` lists it)
   - `detect_gpu_profile(gpu_info, vram_total_mb, vram_free_mb)` (so Blood3D auto-applies it automatically with zero user config!)
4. If adding architecture-specific GPU kernels (e.g., Wave64 MFMA for CDNA or FP8/NVFP4 Tensor Core kernels for NVIDIA), keep all dispatch logic in Pure Blood and guard kernel compilation cleanly per `--offload-arch`.
5. **Required Verification in your PR:**
   - **Speed Benchmark**: Before vs. after end-to-end `blood3d native-3d` wall time on real hardware.
   - **VRAM Headroom Compliance**: Must preserve `>= 3.0 GB` free VRAM buffer for desktop apps (`vram_headroom_floor_mb >= 3072`) — do not crash or starve concurrent desktop workloads!
   - **Visual Parity**: Never sacrifice 3D mesh fidelity or 4K PBR texture sharpness for speed. Attach side-by-side renders proving zero visual degradation.

---

## 4. Code Quality & Testing Checklist

Before marking a PR ready for review:
```sh
blood build --release -o build/blood3d blood3d_cli
blood test blood3d_rig
./build/blood3d status
./build/blood3d profiles
```
- Keep changes focused to your claimed issue.
- Never hardcode personal filesystem paths (always respect `BLOOD3D_MODELS_DIR`, `BLOOD3D_LIB_DIR`, and `HOME`).
- Never commit model weights (`.safetensors`), binaries (`.so`, `.o`), or huge `.glb`/`.blend` outputs.
