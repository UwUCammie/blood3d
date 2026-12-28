---
name: comfy3d
description: Trigger words "comfy3d" OR "blood3d" ONLY (case-insensitive, with or without $ or /). One-shot Image/Turnaround/Text to 4K PBR .glb 3D model via the Pure-Blood GPU engine (`blood3d` / `gen3d`, zero Python/PyTorch, auto-applied hardware GPU profiles), plus automatic dark-grey studio rendering, auto-rigging, and visual QA embedded directly in chat. Trigger ONLY when the user explicitly writes "comfy3d" or "blood3d". Do NOT trigger when the user only mentions "baku" or asks to model directly in Blender/Baku.
---

# Comfy3D / Blood3D (Pure-Blood Edition) — Trigger Words: `comfy3d` or `blood3d`

Whenever the user writes **`comfy3d`** or **`blood3d`** (e.g., `"comfy3d"` + image, `"blood3d this character"`, `"blood3d"` + turnaround sheet, `"comfy3d a traffic cone"`), run this **complete end-to-end Pure-Blood `blood3d` → Render & Show in Chat** pipeline automatically without pausing to ask!

> **Engine:** `blood3d` (aliased as `gen3d`), built from `https://github.com/UwUCammie/blood3d` (`100% Pure Blood` host/pipeline/rig/math + native GPU compute kernels, **zero Python/PyTorch**). Hardware optimizations auto-apply at runtime via `crates/pf_cuda/profiles.blood` (`blood3d status` / `blood3d profiles`).

---

## HARD RULES — READ BEFORE DOING ANYTHING

1. **NEVER stop after writing `.glb` and ask *"if you want me to render it in Blender or Baku, let me know"*.** The user expects to **SEE the finished textured 3D model in chat automatically** every single time!
2. **NEVER show a raw normal map (`debug/ut_normal_v*.png`, the purple/pink image) as the finished model preview!** Always show the **textured, shaded 4K PBR `.glb` render** (or `blood3d`'s built-in dark-grey studio `preview_png`).
3. **ALWAYS embed the final 4-angle textured studio render directly in your chat reply** using Markdown image syntax with its absolute file path (`![Preview](/abs/path/to/preview.png)`), alongside clickable links to the `.glb` (and `.blend` if created).

---

## Step 0 — Context & Intent Analysis (ALWAYS DO FIRST!)

Before running any command, **visually inspect every attached image** and parse the user's exact words across these five dimensions:

### 1. Art Style Inference vs. Explicit User Override
- **No style change requested:** Lock tightly onto the **exact art style** of the reference image (e.g., 2D cel-shaded anime, stylized indie, furry/anthro, chibi, painterly, realistic photography). Preserve unique eye shapes/highlights, linework feel, surface shading, and proportions — **never** flatten a stylized character into generic glossy plastic 3D or invent generic eyes.
- **Explicit style override requested** (e.g., *"make this anime character hyper realistic anime"*, *"render in Pixar style"*, *"match the original 2D cel-shaded style"*, *"Arcane painterly"*): Pass `--style "<exact user directive>"` AND reflect the exact material/shading target in any multi-view preparation prompt.

### 2. Input Type & Multi-View Sheet Triage
| User Input | Best Pipeline Path |
|---|---|
| **Single photo / concept illustration** | Infer unseen back/side/footwear details faithfully from the image (hair back, ponytail, tail, wings, jacket back, boots). Run `blood3d gen --image ...` or generate aligned `1024×1024` A-pose 4-view orthographic PNGs (`front/left/back/right`) and run `blood3d native-3d`. |
| **Multiple reference photos** | Pass repeatable `--ref <path>` (or place matching front/side/back refs into `native-3d`) so face, unique eyes, accessories, and back details stay 100% consistent. |
| **2/3/4-panel Turnaround Sheet** | **Inspect panel resolution & pose FIRST!** (See Multi-View Sheet Gate below.) |
| **Static prop / vehicle / weapon / furniture** | Use `--rig-pose none`. **Never** add a humanoid rig to a prop or bust. |
| **Bust / statue / user wants exact input pose preserved** | Use `--rig-pose none` (and `--no-clean` if the input is already a clean 3D render). |

**Multi-View Character Sheet Quality Gate (CRITICAL):**
Check the sheet's per-panel width (`sheet_width / num_panels`) and arm/leg pose:
- **Upgrade views first** if ANY of these apply:
  1. Per-panel resolution is low (`< 500 px` wide per panel, e.g., a 4-panel `1344×756` sheet is only `336 px`/panel — causes noisy silhouettes and muddy textures).
  2. Heavy 2D black ink outlines or floating disconnected cloth threads/ribbons that turn into stray mesh islands.
  3. **Arms hanging straight down pressed against the hips/thighs** (causes arm-to-thigh rig bleed).
  - **Fix:** Produce crisp `1024×1024` pure-white-background orthographic **A-pose** (~35–40° arm angle, parted legs) `front`, `left`, `back`, `right` views preserving **100%** of every detail & art style from all panels of the sheet, then feed them into `blood3d native-3d --front --left --back --right`.
- **Direct sheet path** if the sheet is already high-res (`>= 768 px`/panel), clean, and A-pose/T-pose: pass `--sheet /abs/path/sheet.png` directly to `blood3d native-3d` (use `--sheet-order front,left,back,right` or `skip` for any `3/4` concept panel).

### 3. Special Deliverable Requests
Watch the user's prompt for:
- **Pose requests:** Keep the exported `.glb` in clean rest pose AND render a posed still/turntable (or save a separate posed `.glb` if asked).
- **360° Turntable Video / File-Size Cap** (e.g., *"save as a video under 4 MB"*): Render a smooth 360° orbit (`60–90` frames, `768–1024 px`, Cycles GPU) and encode H.264 MP4 (`-pix_fmt yuv420p -movflags +faststart`, tuned CRF/bitrate) verified strictly below the requested size cap.
- **Background & Shading Style Preference:** Default to **dark grey studio backdrop** (`[0.09, 0.095, 0.11]`) unless the user asks otherwise. Match `styleMode` in `applyBloodRig` to the character's art style:
  - `styleMode: 'anime'` for 2D anime, cel-shaded, stylized, furry/anthro, chibi, or cartoon references (`Standard` view transform to preserve vibrant reference hues, matte-velvet `Specular IOR Level = 0.08`, soft wrap lighting, and subtle `0.30` Albedo emission lift — zero plastic hotspots, zero muddy clay double-shadows).
  - `styleMode: 'pbr'` for photorealistic, sculpted clay, metal armor, or realistic photography references (`AgX - Medium High Contrast`, directional 3-point softbox PBR lighting).

### 4. Hardware Profile & VRAM Hygiene Check
Run `blood3d status` before heavy generation to confirm:
- Active Pure-Blood GPU profile (`amd-rdna3-gfx1100` auto-enables Wave32 INT8 WMMA SageAttention, Pure-Blood FBCache, Dual-Res `1024` Albedo / `640` MR, and zero-copy `mmap` Single-Block streaming).
- Free VRAM headroom (`blood3d` automatically protects a `>= 3 GB` free buffer for concurrent desktop apps via zero-copy async DMA streaming — never launch competing GPU tasks simultaneously).

---

## Step 1 — Generate the 4K PBR `.glb` + Built-In Preview (Pure Blood)

### Path A: Direct Pure-Blood Multi-View or Sheet → 4K PBR `.glb` (`blood3d native-3d`)
Default settings (auto-optimized by `crates/pf_cuda/profiles.blood`): **`512³` tight-seal solid remesh, `180K` watertight manifold tris, `4K` PBR Albedo + cleaned dielectric MetallicRoughness, 6-px macro-occlusion bleed guard, `1024px` 12-step Albedo + `640px` 8-step Dual-Res MR, Wave32 INT8 SageAttention + FBCache**.

Every run also automatically writes a **2×2 dark-grey studio 4-angle shaded preview PNG** (`<out_stem>_preview.png`) and returns `"preview_png"` in stdout JSON!

```sh
# From aligned 4-view orthographic PNGs (highest quality):
blood3d native-3d \
  --front /abs/path/front.png \
  --left  /abs/path/left.png \
  --back  /abs/path/back.png \
  --right /abs/path/right.png \
  --out   /abs/dest/<asset>_raw.glb \
  --debug-dir /abs/dest/debug

# Or directly from a clean high-res 2/3/4-panel turnaround sheet:
blood3d native-3d \
  --sheet /abs/path/turnaround_sheet.png \
  --out   /abs/dest/<asset>_raw.glb \
  --debug-dir /abs/dest/debug
```

### Path B: One-Shot Single Image / Multi-Ref / Prompt (`blood3d gen`)
```sh
blood3d gen \
  --image /abs/path/to/user_image.png \
  --name short_asset_slug \
  --quality studio_aaa \
  --rig-pose a_pose \
  --json
# Optional flags: --style "<directive>"  --ref /abs/extra_ref.png  --rig-pose none|a_pose|t_pose
```

**Fast Pure-Blood Utilities:**
- `blood3d status` — GPU telemetry + active auto-selected hardware profile (`< 1 ms` sysfs + HIP).
- `blood3d profiles` — list all registered Pure-Blood GPU optimization profiles.
- `blood3d inspect /abs/path/model.glb` — zero-copy binary glTF 2.0 triangle/vertex/bounds audit.

---

## Step 2 — AUTOMATIC Studio Render & Auto-Rig (DO NOT ASK — JUST DO IT!)

Detect what renderer is available (`command -v ba` / `command -v blender`) and run the best available path **automatically** before replying to the user:

### Option A (Preferred): Baku (`ba`) is installed — Headless Blender 5.3 Cycles GPU Studio Render + Auto-Rig
Let `$BLOOD3D_DIR` be the cloned Blood3D repo path (e.g. wherever `scripts/apply_blood_rig.js` lives).

**If Character (Human / Anime / Anthropomorphic / Creature):**
```sh
blood3d rig-plan /abs/dest/<asset>_raw.glb > /abs/dest/rig_plan.json
ba --session comfy3d session.reset --width 1024 --height 1024 --fps 24
ba --session comfy3d script --timeout_ms 600000 \
  --root /abs/dest \
  --module_paths "$BLOOD3D_DIR/scripts" - <<'EOF'
import { applyBloodRig } from './apply_blood_rig.js';
const rigPlan = JSON.parse(fs.read('rig_plan.json'));
return await applyBloodRig({
  inGlb: '/abs/dest/<asset>_raw.glb',
  rigPlan,
  targetHeight: 1.70,
  targetTris: 180000,
  previewIsoPng: '/abs/dest/<asset>_preview_iso.png',
  contactSheetPng: '/abs/dest/<asset>_contact_sheet.png',
  poseTestPng: '/abs/dest/<asset>_rig_pose_test.png',
  outGlb: '/abs/dest/<asset>_rigged.glb',
  outBlend: '/abs/dest/<asset>_rigged.blend',
  samples: 32,
  device: 'GPU',
  styleMode: 'anime', // Use 'pbr' for photorealistic/sculpted references!
});
EOF
ba --session comfy3d session.shutdown
ba daemon list
```

**If Static Prop / Non-Rigged Asset (no armature):**
Import `/abs/dest/<asset>_raw.glb` in `ba --session comfy3d`, ground at `Z = 0`, stage the dark-grey studio backdrop (`[0.09, 0.095, 0.11]`), render a 4-angle Cycles GPU contact sheet (`Hero 3/4`, `Front`, `Back`, `Close-Up`) to `/abs/dest/<asset>_contact_sheet.png`, then run `ba --session comfy3d session.shutdown` (`ba daemon list` → `count: 0`).

### Option B: Baku is NOT installed, but `blood3d native-3d` built-in `preview_png` exists
`blood3d native-3d` ALREADY wrote a clean 2×2 dark-grey studio 4-angle shaded preview PNG at `<out_stem>_preview.png` (the `"preview_png"` field in stdout JSON). Inspect it visually and **embed it directly in chat** (optionally also rendering a Cycles still with `blender -b` if the user specifically requested Blender). **NEVER** show `debug/ut_normal_v*.png` instead!

---

## Step 3 — Mandatory Quality & Anatomy QA Inspection (NEVER SKIP!)

Always visually inspect the rendered contact sheet / `preview_png` (and `poseTestPng` if rigged) **side-by-side against the user's reference image** before replying:

1. **Art Style & Face Fidelity:** Eyes (shape, iris color, specular highlights), expression, hair/ears/antlers/antennae match the reference image (or explicit `--style` override).
2. **Texture Bleed & Surface Cleanliness:** Zero foreground-over-background bleed (check outer hips behind hands, hair tips, antlers, collar), zero white/black halo specks, zero patchy plastic/metallic glare on skin/hair/cloth.
3. **Hand Chirality & Thumbs (CRITICAL):** Confirm palms face inward/downward and thumbs point forward/medially — **never ship backwards/180°-rotated hands!**
4. **Deformation & Weighting (`poseTestPng`):** Confirm clean shoulder/elbow/hip/knee bends, zero sleeve/cuff pulling, zero outer-hip/thigh drag on arm motion, `0` unweighted vertices.
5. **Grounding & Cleanliness:** Feet/hooves/boots rest cleanly on `Z = 0`, zero floating disconnected mesh islands, dark-grey studio lighting looks crisp and balanced.

If any defect fails QA, fix it immediately before replying!

---

## Step 4 — Mandatory Baku Session Shutdown & Final Deliverable

If you opened a Baku session, **always** shut it down so GPU VRAM is 100% released:
```sh
ba --session comfy3d session.shutdown
ba daemon list
```

Then reply immediately with:
- **Embedded finished 4-angle textured studio preview** (`![Model Preview](/abs/path/to/<asset>_contact_sheet.png)` or `<asset>_preview.png`, plus pose-test render / MP4 turntable if created).
- Clickable absolute links to the final `.glb` (and `.blend` / raw `.glb` if created), plus triangle/bone counts, generation timing, and VRAM headroom summary.
