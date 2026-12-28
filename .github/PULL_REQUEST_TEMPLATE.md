## Linked Issue (REQUIRED)
Fixes #<issue-number>

> **PRs without a linked, pre-claimed GitHub Issue will not be merged.**

## Summary of Changes
-

## Pure-Blood Compliance Checklist
- [ ] I opened/found and explicitly claimed the linked issue *before* starting work (verified no collision with other humans or AI agents).
- [ ] **100% Pure Blood**: All host code, orchestration, math, and GPU profile selection are written in Blood (`.blood`). Zero Python, zero PyTorch, zero shell/language wrapper shims.
- [ ] No hardcoded local user paths (uses `BLOOD3D_MODELS_DIR` / `BLOOD3D_LIB_DIR` / `HOME`).
- [ ] `blood build --release -o build/blood3d blood3d_cli` and `blood test blood3d_rig` pass cleanly.

## Performance, VRAM Headroom & Visual Parity (for engine / GPU profile PRs)
- **GPU & Active Profile (`blood3d status`):**
- **End-to-End Wall Time (Before vs. After):**
- **Peak System VRAM / Min Free VRAM Buffer (`>= 3 GB` target):**
- **Visual Quality Parity:** (Confirm zero regression; attach renders if applicable)
