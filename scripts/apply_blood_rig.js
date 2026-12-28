/**
 * Minimal Baku (headless Blender 5.3) applier for Blood3D's native RigPlan JSON.
 * All heavy anatomical cross-section analysis, tail/wing bone detection, and skeleton layout
 * are computed in pure Blood (`blood3d rig-plan <model.glb>`).
 * This thin script imports the GLB, cleans/normalizes/decimates to game budget, constructs the
 * exact Blood-computed armature (22..27 bones), binds weights + cleans cuff leaks, renders
 * Cycles HIP GPU studio contact sheet + live pose test, packs textures, saves .blend & .glb.
 */

import bpy from 'bpy';
import { Vector, Matrix } from 'mathutils';

export function findTargetMesh(meshName = null) {
  if (meshName) {
    const candidate = D.objects.get(meshName);
    if (candidate && candidate.type === 'MESH') return candidate;
  }
  const meshes = Array.from(C.scene.objects).filter(
    (o) =>
      o.type === 'MESH' &&
      !o.name.startsWith('Stage_') &&
      !o.name.startsWith('_BakuStudio_') &&
      !o.name.startsWith('_BloodStudio_') &&
      o.name !== 'Cube'
  );
  if (meshes.length === 0) {
    throw new Error('No target mesh found in scene.');
  }
  meshes.sort((a, b) => b.data.polygons.length - a.data.polygons.length);
  return meshes[0];
}

function getWorldBounds(obj) {
  const mw = Matrix(obj.matrix_world);
  const n = obj.data.vertices.length;
  const co = new Float32Array(n * 3);
  obj.data.vertices.foreach_get('co', co);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const p = mw.matmul(Vector([co[i * 3], co[i * 3 + 1], co[i * 3 + 2]]));
    if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
    if (p.z < minZ) minZ = p.z; if (p.z > maxZ) maxZ = p.z;
  }
  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
    center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
    size: [maxX - minX, maxY - minY, maxZ - minZ],
  };
}

/**
 * Refined ArtStation / Anime-Figure Cycles studio showcase stage:
 * - styleMode: 'anime' (crisp vibrant colors, zero double-shadow mud, matte-velvet low-specular,
 *   soft wrap lighting + subtle emission lift matching Genshin/VRChat/anime figure presentation)
 *   or 'pbr' (classic realistic 3-point softbox lighting with AgX Medium-High Contrast).
 * Always uses sleek dark-grey seamless studio gallery backdrop + shadow-catcher ground.
 */
async function renderArtStationStudio({
  obj,
  outPng = null,
  contactSheetPng = null,
  resolution = [1024, 1024],
  samples = 48,
  device = 'GPU',
  styleMode = 'anime',
}) {
  const b = getWorldBounds(obj);
  const maxDim = Math.max(b.size[0], b.size[1], b.size[2], 0.2);
  const radius = maxDim * 0.52;
  const center = b.center;
  const minZ = b.min[2];
  const scene = C.scene;
  const tempObjs = [];
  const isAnime = styleMode === 'anime';

  const prev = {
    engine: scene.render.engine,
    viewTransform: scene.view_settings.view_transform,
    look: scene.view_settings.look,
    exposure: scene.view_settings.exposure,
    worldBg: null,
    worldStr: null,
  };

  scene.render.engine = 'CYCLES';
  if (isAnime) {
    // Preserve exact vibrant anime palette without muddy AgX desaturation or dark bang shadow crush
    scene.view_settings.view_transform = 'Standard';
    scene.view_settings.look = 'None';
    scene.view_settings.exposure = -0.22;
  } else {
    scene.view_settings.view_transform = 'AgX';
    scene.view_settings.look = 'AgX - Medium High Contrast';
    scene.view_settings.exposure = 0.05;
  }

  if (!scene.world) scene.world = D.worlds.new('_BloodStudioWorld');
  scene.world.use_nodes = true;
  const bg = scene.world.node_tree?.nodes.get('Background');
  if (bg) {
    prev.worldBg = Array.from(bg.inputs[0].default_value);
    prev.worldStr = bg.inputs[1].default_value;
    // Sleek dark-grey studio gallery backdrop (keeps light/bright characters & white fur crisp!)
    bg.inputs[0].default_value = [0.09, 0.095, 0.11, 1.0];
    bg.inputs[1].default_value = isAnime ? 0.55 : 0.72;
  }

  // Stylized Anime material polish (matte-velvet Specular IOR Level=0.08 + clean Albedo Emission lift=0.36
  // to eliminate plastic glare and muddy realistic double-shadows on cel-shaded textures!)
  const matBackup = [];
  if (isAnime) {
    for (const mat of Array.from(obj.data.materials)) {
      if (!mat || !mat.use_nodes || !mat.node_tree) continue;
      const nt = mat.node_tree;
      const bsdf = nt.nodes.get('Principled BSDF');
      if (!bsdf) continue;
      const specIn = bsdf.inputs.get('Specular IOR Level');
      const emColIn = bsdf.inputs.get('Emission Color');
      const emStrIn = bsdf.inputs.get('Emission Strength');
      const baseIn = bsdf.inputs.get('Base Color');
      const prevSpec = specIn ? specIn.default_value : null;
      const prevEmStr = emStrIn ? emStrIn.default_value : null;
      let addedLink = null;
      if (specIn) specIn.default_value = 0.08;
      if (baseIn && emColIn && emStrIn && baseIn.links && baseIn.links.length > 0 && emColIn.links.length === 0) {
        addedLink = nt.links.new(baseIn.links[0].from_socket, emColIn);
        emStrIn.default_value = 0.30;
      }
      matBackup.push({ nt, specIn, prevSpec, emStrIn, prevEmStr, addedLink });
    }
  }

  // Balanced 3-point softbox lighting: anime uses softer broad wrap key/fill + crisp rim; PBR uses classic directional key
  const lights = isAnime
    ? [
        ['_BloodStudio_Key', [1.4, -3.0, 1.6], 115 * radius * radius, 3.6 * radius, [1.0, 0.99, 0.98]],
        ['_BloodStudio_Fill', [-2.2, -2.5, 1.1], 95 * radius * radius, 4.0 * radius, [0.96, 0.98, 1.0]],
        ['_BloodStudio_Rim', [-0.4, 2.8, 2.0], 140 * radius * radius, 2.2 * radius, [1.0, 0.99, 0.97]],
      ]
    : [
        ['_BloodStudio_Key', [2.1, -2.8, 2.1], 245 * radius * radius, 2.4 * radius, [1.0, 0.96, 0.92]],
        ['_BloodStudio_Fill', [-2.5, -2.0, 1.3], 150 * radius * radius, 3.0 * radius, [0.91, 0.95, 1.0]],
        ['_BloodStudio_Rim', [-0.6, 2.7, 2.3], 210 * radius * radius, 2.0 * radius, [1.0, 0.98, 0.95]],
      ];
  const cVec = Vector(center);
  for (const [lname, off, energy, size, col] of lights) {
    const ld = D.lights.new(lname, { type: 'AREA' });
    ld.energy = energy;
    ld.size = size;
    ld.color = col;
    const lo = D.objects.new(lname, ld);
    scene.collection.objects.link(lo);
    lo.location = cVec.add(Vector(off).mul(radius));
    lo.rotation_euler = cVec.sub(Vector(lo.location)).to_track_quat('-Z', 'Y').to_euler();
    tempObjs.push(lo);
  }

  // Seamless soft shadow-catcher studio floor (soft contact shadow under boots, zero hard horizon seam!)
  bpy.ops.mesh.primitive_plane_add({
    size: Math.max(12, radius * 18),
    location: [center[0], center[1], minZ],
  });
  const floor = C.active_object;
  floor.name = '_BloodStudio_Floor';
  floor.is_shadow_catcher = true;
  const fmat = D.materials.new('_BloodStudio_FloorMat');
  fmat.use_nodes = true;
  const fbsdf = fmat.node_tree.nodes.get('Principled BSDF');
  if (fbsdf) {
    fbsdf.inputs.get('Base Color').default_value = [0.76, 0.77, 0.80, 1.0];
    fbsdf.inputs.get('Roughness').default_value = 0.92;
  }
  floor.data.materials.append(fmat);
  tempObjs.push(floor);

  const dist = radius * 3.15;
  let previewRes = null;
  let sheetRes = null;
  try {
    if (outPng) {
      previewRes = await ba.render.frame({
        path: outPng,
        engine: 'CYCLES',
        device,
        samples,
        width: resolution[0],
        height: resolution[1],
        view: {
          location: [center[0] + dist * 0.48, center[1] - dist * 0.88, center[2] + dist * 0.18],
          target: center,
          lens: 58,
        },
      });
    }
    if (contactSheetPng) {
      sheetRes = await ba.render.contact_sheet({
        path: contactSheetPng,
        preset: 'scene',
        device,
        samples: Math.min(samples, 32),
        tile_width: 512,
        tile_height: 512,
        cols: 2,
        views: [
          { label: 'Front', location: [center[0], center[1] - dist, center[2] + dist * 0.06], target: center, lens: 58 },
          { label: '3/4 ISO', location: [center[0] + dist * 0.50, center[1] - dist * 0.86, center[2] + dist * 0.18], target: center, lens: 58 },
          { label: 'Back', location: [center[0], center[1] + dist, center[2] + dist * 0.06], target: center, lens: 58 },
          { label: 'Side', location: [center[0] + dist, center[1], center[2] + dist * 0.06], target: center, lens: 58 },
        ],
      });
    }
  } finally {
    for (const o of tempObjs) {
      const data = o.data;
      const otype = o.type;
      D.objects.remove(o, { do_unlink: true });
      if (data && data.users === 0) {
        if (otype === 'LIGHT') D.lights.remove(data);
        else if (otype === 'MESH') {
          const mats = Array.from(data.materials);
          D.meshes.remove(data);
          for (const m of mats) if (m && m.users === 0) D.materials.remove(m);
        }
      }
    }
    for (const mb of matBackup) {
      if (mb.addedLink) {
        try { mb.nt.links.remove(mb.addedLink); } catch (_) {}
      }
      if (mb.specIn && mb.prevSpec !== null) mb.specIn.default_value = mb.prevSpec;
      if (mb.emStrIn && mb.prevEmStr !== null) mb.emStrIn.default_value = mb.prevEmStr;
    }
    scene.render.engine = prev.engine;
    scene.view_settings.view_transform = prev.viewTransform;
    scene.view_settings.look = prev.look;
    scene.view_settings.exposure = prev.exposure;
    if (bg && prev.worldBg) {
      bg.inputs[0].default_value = prev.worldBg;
      bg.inputs[1].default_value = prev.worldStr;
    }
  }

  return {
    mesh_name: obj.name,
    vertices: obj.data.vertices.length,
    polygons: obj.data.polygons.length,
    bounds_m: { min_z: +minZ.toFixed(4), size: b.size.map((v) => +v.toFixed(4)) },
    preview_png: outPng,
    contact_sheet_png: contactSheetPng,
    preview_device: previewRes?.device ?? device,
  };
}

function ensureObjectMode() {
  if (C.mode !== 'OBJECT') {
    try { bpy.ops.object.mode_set({ mode: 'OBJECT' }); } catch (_) {}
  }
}

function selectOnly(objs, active = null) {
  ensureObjectMode();
  bpy.ops.object.select_all({ action: 'DESELECT' });
  for (const o of objs) o.select_set(true);
  C.view_layer.objects.active = active ?? objs[0] ?? null;
}

export async function applyBloodRig({
  inGlb,
  rigPlan,
  targetHeight = 1.70,
  targetTris = 65000,
  previewIsoPng,
  contactSheetPng,
  poseTestPng,
  outGlb,
  outBlend,
  samples = 32,
  device = 'GPU',
  styleMode = 'anime',
}) {
  await ba.asset.import({ path: inGlb, import_pack_images: true });
  const obj = findTargetMesh('Mesh_0');

  // 1. Detach glTF empty parents & apply transforms
  ensureObjectMode();
  if (obj.parent !== null) {
    const mw = Matrix(obj.matrix_world);
    obj.parent = null;
    obj.matrix_world = mw;
  }
  for (const o of Array.from(C.scene.objects)) {
    if (o.type === 'EMPTY' && Array.from(o.children).length === 0) {
      D.objects.remove(o, { do_unlink: true });
    }
  }
  selectOnly([obj], obj);
  bpy.ops.object.transform_apply({ location: true, rotation: true, scale: true });

  // 2. Merge seam doubles, record clean per-vertex UVs, close micro-pinholes & inherit exact neighbor UVs!
  selectOnly([obj], obj);
  bpy.ops.object.mode_set({ mode: 'EDIT' });
  bpy.ops.mesh.select_all({ action: 'SELECT' });
  bpy.ops.mesh.remove_doubles({ threshold: 0.0002 });
  bpy.ops.object.mode_set({ mode: 'OBJECT' });

  const mesh0 = obj.data;
  const origPolyCount = mesh0.polygons.length;
  const nV0 = mesh0.vertices.length;
  const vertU = new Float32Array(nV0);
  const vertV = new Float32Array(nV0);
  const vertHasUv = new Uint8Array(nV0);
  const uvLayer0 = mesh0.uv_layers.active;
  if (uvLayer0) {
    const nL0 = mesh0.loops.length;
    const loopVerts0 = new Int32Array(nL0);
    const loopUvs0 = new Float32Array(nL0 * 2);
    mesh0.loops.foreach_get('vertex_index', loopVerts0);
    uvLayer0.data.foreach_get('uv', loopUvs0);
    for (let li = 0; li < nL0; li++) {
      const vi = loopVerts0[li];
      const u = loopUvs0[li * 2], v = loopUvs0[li * 2 + 1];
      if (!vertHasUv[vi] && (u > 1e-4 || v > 1e-4)) {
        vertU[vi] = u;
        vertV[vi] = v;
        vertHasUv[vi] = 1;
      }
    }
  }

  bpy.ops.object.mode_set({ mode: 'EDIT' });
  bpy.ops.mesh.select_all({ action: 'SELECT' });
  bpy.ops.mesh.fill_holes({ sides: 16 });
  bpy.ops.mesh.quads_convert_to_tris();
  bpy.ops.object.mode_set({ mode: 'OBJECT' });

  // Copy exact original neighbor vertex UVs onto every newly filled hole triangle (eliminates (0,0) black wing tris!)
  const uvLayer1 = obj.data.uv_layers.active;
  let fixedHoleLoops = 0;
  if (uvLayer1) {
    const nL1 = obj.data.loops.length;
    const loopVerts1 = new Int32Array(nL1);
    const loopUvs1 = new Float32Array(nL1 * 2);
    obj.data.loops.foreach_get('vertex_index', loopVerts1);
    uvLayer1.data.foreach_get('uv', loopUvs1);
    const nP1 = obj.data.polygons.length;
    const polyStarts = new Int32Array(nP1);
    const polyTotals = new Int32Array(nP1);
    obj.data.polygons.foreach_get('loop_start', polyStarts);
    obj.data.polygons.foreach_get('loop_total', polyTotals);
    for (let pi = 0; pi < nP1; pi++) {
      const ls = polyStarts[pi], lt = polyTotals[pi];
      const isNew = pi >= origPolyCount;
      for (let k = 0; k < lt; k++) {
        const li = ls + k;
        const u = loopUvs1[li * 2], v = loopUvs1[li * 2 + 1];
        if (isNew || (u < 1e-4 && v < 1e-4)) {
          const vi = loopVerts1[li];
          if (vi < nV0 && vertHasUv[vi]) {
            loopUvs1[li * 2] = vertU[vi];
            loopUvs1[li * 2 + 1] = vertV[vi];
            fixedHoleLoops++;
          }
        }
      }
    }
    uvLayer1.data.foreach_set('uv', loopUvs1);
    obj.data.update();
  }

  bpy.ops.object.mode_set({ mode: 'EDIT' });
  bpy.ops.mesh.select_all({ action: 'SELECT' });
  bpy.ops.mesh.delete_loose();
  bpy.ops.mesh.dissolve_degenerate({ threshold: 0.0001 });
  bpy.ops.mesh.normals_make_consistent({ inside: false });
  bpy.ops.object.mode_set({ mode: 'OBJECT' });
  try { bpy.ops.mesh.customdata_custom_splitnormals_clear(); } catch (_) {}

  await ba.mesh.bmesh_ops({
    object: obj.name,
    ops: [
      { op: 'set_smooth_shading', smooth: true },
    ],
  });
  obj.shadow_terminator_geometry_offset = 0.08;
  obj.shadow_terminator_normal_offset = 0.08;

  // 3. Normalize to Z=0 ground, center X/Y, scale to targetHeight (matching Blood RigPlan space!)
  const nV = obj.data.vertices.length;
  const coords = new Float32Array(nV * 3);
  obj.data.vertices.foreach_get('co', coords);
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < nV; i++) {
    const x = coords[i * 3], y = coords[i * 3 + 1], z = coords[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const rawH = Math.max(1e-5, maxZ - minZ);
  const sc = targetHeight / rawH;
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  for (let i = 0; i < nV; i++) {
    coords[i * 3] = (coords[i * 3] - cx) * sc;
    coords[i * 3 + 1] = (coords[i * 3 + 1] - cy) * sc;
    coords[i * 3 + 2] = (coords[i * 3 + 2] - minZ) * sc;
  }
  obj.data.vertices.foreach_set('co', coords);
  obj.data.update();

  // 4. Optional clean decimation to game budget + refresh smooth normals cleanly
  const polyCount = obj.data.polygons.length;
  if (targetTris > 0 && polyCount > targetTris * 1.05) {
    const dec = obj.modifiers.new('_BloodDecimate', 'DECIMATE');
    dec.ratio = targetTris / polyCount;
    dec.use_collapse_triangulate = true;
    selectOnly([obj], obj);
    bpy.ops.object.modifier_apply({ modifier: dec.name });
    try { bpy.ops.mesh.customdata_custom_splitnormals_clear(); } catch (_) {}
    bpy.ops.object.mode_set({ mode: 'EDIT' });
    bpy.ops.mesh.select_all({ action: 'SELECT' });
    bpy.ops.mesh.normals_make_consistent({ inside: false });
    bpy.ops.object.mode_set({ mode: 'OBJECT' });
    await ba.mesh.bmesh_ops({ object: obj.name, ops: [{ op: 'set_smooth_shading', smooth: true }] });
  }

  // 5. Render pre-rig 4-angle ArtStation / Anime studio preview + 3/4 ISO render (Cycles HIP GPU!)
  const preview = await renderArtStationStudio({
    obj,
    outPng: previewIsoPng,
    contactSheetPng,
    resolution: [1024, 1024],
    samples,
    device,
    styleMode,
  });

  // 6. Build exact Blood-planned armature (22 humanoid bones + auto Tail & Wings!)
  ensureObjectMode();
  const armData = D.armatures.new('BloodCharacterRig_Data');
  armData.display_type = 'OCTAHEDRAL';
  const armObj = D.objects.new('BloodCharacterRig', armData);
  C.collection.objects.link(armObj);
  armObj.show_in_front = true;

  selectOnly([armObj], armObj);
  bpy.ops.object.mode_set({ mode: 'EDIT' });
  const eb = armData.edit_bones;
  for (const bs of rigPlan.bones) {
    const b = eb.new(bs.name);
    const h = Vector([bs.head.x, bs.head.y, bs.head.z]);
    const t = Vector([bs.tail.x, bs.tail.y, bs.tail.z]);
    b.head = h;
    b.tail = t.sub(h).length < 0.01 ? h.add(Vector([0, 0, 0.05])) : t;
    b.use_deform = Boolean(bs.deform);
    if (bs.parent) {
      b.parent = eb.get(bs.parent);
      b.use_connect = Boolean(bs.connect);
    }
  }
  bpy.ops.armature.select_all({ action: 'SELECT' });
  bpy.ops.armature.calculate_roll({ type: 'GLOBAL_POS_Z' });
  bpy.ops.object.mode_set({ mode: 'OBJECT' });

  // 7. Bind mesh directly with ARMATURE_AUTO (clean filled-hole manifold mesh -> 0 unweighted smooth Bone Heat!)
  let bindMode = 'ARMATURE_AUTO';
  selectOnly([obj, armObj], armObj);
  obj.vertex_groups.clear();
  try {
    bpy.ops.object.parent_set({ type: 'ARMATURE_AUTO' });
  } catch (e) {
    bindMode = 'FALLBACK';
    bpy.ops.object.parent_set({ type: 'ARMATURE_NAME' });
  }

  // Check for unweighted verts & sleeve/cuff Hips-leakage cleanup
  const wgData = await ba.bulk.vertex_group_weights({ object: obj.name });
  const nVerts = obj.data.vertices.length;
  const vCoords = new Float32Array(nVerts * 3);
  obj.data.vertices.foreach_get('co', vCoords);

  const gMap = new Map();
  for (const g of wgData.groups ?? []) {
    gMap.set(g.name, new Float32Array(g.weights));
  }
  const deformBones = Array.from(armObj.data.bones).filter((b) => b.use_deform);
  for (const db of deformBones) {
    if (!gMap.has(db.name)) gMap.set(db.name, new Float32Array(nVerts));
  }

  // Fill any zero-weight vertices via nearest bone capsule + surgical Arm vs Wing vs Tail & cuff-leak isolation!
  let fixedUnweighted = 0;
  let fixedCuffLeaks = 0;
  let fixedWingArmLeaks = 0;
  const hipsArr = gMap.get('Hips');
  const chestArr = gMap.get('Chest');
  const armLArr = gMap.get('UpperArm.L');
  const armRArr = gMap.get('UpperArm.R');
  const lowArmLArr = gMap.get('LowerArm.L');
  const lowArmRArr = gMap.get('LowerArm.R');
  const handLArr = gMap.get('Hand.L');
  const handRArr = gMap.get('Hand.R');
  const shLArr = gMap.get('Shoulder.L');
  const shRArr = gMap.get('Shoulder.R');
  const wingLArr = gMap.get('Wing.L');
  const wingRArr = gMap.get('Wing.R');
  const tail1Arr = gMap.get('Tail.001');
  const tail2Arr = gMap.get('Tail.002');
  const tail3Arr = gMap.get('Tail.003');

  const chestBone = armObj.data.bones.get('Chest');
  const wingLBone = armObj.data.bones.get('Wing.L');
  const chestY = chestBone ? chestBone.head_local.y : -0.17;
  const armBonesL = ['UpperArm.L', 'LowerArm.L', 'Hand.L'].map((n) => armObj.data.bones.get(n)).filter(Boolean);
  const armBonesR = ['UpperArm.R', 'LowerArm.R', 'Hand.R'].map((n) => armObj.data.bones.get(n)).filter(Boolean);

  const distToChain = (px, py, pz, chain) => {
    let bestD = Infinity, bestX = 0, bestY = 0, bestZ = 0;
    for (const b of chain) {
      const a = b.head_local, c = b.tail_local;
      const abx = c.x - a.x, aby = c.y - a.y, abz = c.z - a.z;
      const den = abx * abx + aby * aby + abz * abz;
      let t = den > 1e-10 ? ((px - a.x) * abx + (py - a.y) * aby + (pz - a.z) * abz) / den : 0;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const qx = a.x + t * abx, qy = a.y + t * aby, qz = a.z + t * abz;
      const d = Math.hypot(px - qx, py - qy, pz - qz);
      if (d < bestD) { bestD = d; bestX = qx; bestY = qy; bestZ = qz; }
    }
    return [bestD, bestX, bestY, bestZ];
  };
  const wingBonesL = ['Wing.L'].map((n) => armObj.data.bones.get(n)).filter(Boolean);
  const wingBonesR = ['Wing.R'].map((n) => armObj.data.bones.get(n)).filter(Boolean);
  const legBonesL = ['UpperLeg.L', 'LowerLeg.L'].map((n) => armObj.data.bones.get(n)).filter(Boolean);
  const legBonesR = ['UpperLeg.R', 'LowerLeg.R'].map((n) => armObj.data.bones.get(n)).filter(Boolean);
  const uLegLArr = gMap.get('UpperLeg.L');
  const uLegRArr = gMap.get('UpperLeg.R');
  const hipsBone = armObj.data.bones.get('Hips');
  const hipsZ = hipsBone ? hipsBone.head_local.z : 0.85;
  const shLBone = armObj.data.bones.get('UpperArm.L');
  const shZ = shLBone ? shLBone.head_local.z : 1.25;
  const isAPose = armBonesL.length >= 2 && (armBonesL[0].head_local.z - armBonesL[armBonesL.length - 1].tail_local.z) > 0.16;
  const armSpanX = armBonesL.length >= 2 ? Math.abs(armBonesL[armBonesL.length - 1].tail_local.x - armBonesL[0].head_local.x) : 0.30;
  const isNarrowArms = isAPose && armSpanX < 0.24;

  for (let vi = 0; vi < nVerts; vi++) {
    let sum = 0;
    for (const arr of gMap.values()) sum += arr[vi];
    const px = vCoords[vi * 3], py = vCoords[vi * 3 + 1], pz = vCoords[vi * 3 + 2];

    if (sum < 1e-4) {
      let bestName = 'Hips', bestD2 = Infinity;
      for (const db of deformBones) {
        const a = db.head_local, c = db.tail_local;
        const abx = c.x - a.x, aby = c.y - a.y, abz = c.z - a.z;
        const denom = abx * abx + aby * aby + abz * abz;
        let t = denom > 1e-10 ? ((px - a.x) * abx + (py - a.y) * aby + (pz - a.z) * abz) / denom : 0;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const dx = px - (a.x + t * abx), dy = py - (a.y + t * aby), dz = pz - (a.z + t * abz);
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) { bestD2 = d2; bestName = db.name; }
      }
      gMap.get(bestName)[vi] = 1.0;
      fixedUnweighted++;
    } else {
      // 1. Sleeve cuff Hips-leakage & Narrow-Arm vs Thigh/Hip isolation!
      const [dArm0, segX0, segY0, segZ0] = px >= 0 ? distToChain(px, py, pz, armBonesL) : distToChain(px, py, pz, armBonesR);
      const [dLeg0] = px >= 0 ? distToChain(px, py, pz, legBonesL) : distToChain(px, py, pz, legBonesR);
      if (Math.abs(px) > 0.22 && dArm0 < 0.13 && dArm0 < dLeg0 * 0.85) {
        const legArr = px >= 0 ? uLegLArr : uLegRArr;
        const hLeak = hipsArr ? hipsArr[vi] : 0;
        const lLeak = legArr ? legArr[vi] : 0;
        if (hLeak + lLeak > 0.02) {
          if (hipsArr) hipsArr[vi] = 0;
          if (legArr) legArr[vi] = 0;
          const chain = px >= 0 ? armBonesL : armBonesR;
          let bestBn = px >= 0 ? 'LowerArm.L' : 'LowerArm.R', bestBD = Infinity;
          for (const b of chain) {
            const [bd] = distToChain(px, py, pz, [b]);
            if (bd < bestBD) { bestBD = bd; bestBn = b.name; }
          }
          const dst = gMap.get(bestBn);
          if (dst) dst[vi] += (hLeak + lLeak);
          fixedCuffLeaks++;
        }
      } else if (pz < shZ - 0.14 && (dArm0 > 0.105 || dLeg0 < dArm0 * 0.90)) {
        // Prevent raised/hanging arms from leaking arm/hand weights onto the outer hips, pockets, waist, or thighs!
        const armArrs = px >= 0 ? [armLArr, lowArmLArr, handLArr] : [armRArr, lowArmRArr, handRArr];
        let aLeak = 0;
        for (const aa of armArrs) {
          if (aa && aa[vi] > 0.005) { aLeak += aa[vi]; aa[vi] = 0; }
        }
        if (aLeak > 0.005) {
          const dstLeg = px >= 0 ? uLegLArr : uLegRArr;
          if (pz < hipsZ && dstLeg) dstLeg[vi] += aLeak;
          else if (hipsArr) hipsArr[vi] += aLeak;
          fixedCuffLeaks++;
        }
      }
      // 2. Universal 3D Arm-Capsule vs Wing isolation (works seamlessly for BOTH A-pose and T-pose!)
      if (wingLArr && wingRArr && wingLBone) {
        const [dWing] = px >= 0 ? distToChain(px, py, pz, wingBonesL) : distToChain(px, py, pz, wingBonesR);
        const isArmVert = (Math.abs(px) > 0.16) && (dArm0 < 0.135) && (py < segY0 + 0.12) && (dArm0 < dWing + 0.03);
        const isWingBlade = !isArmVert && (Math.abs(px) > 0.11) && (py > chestY + 0.14) && (pz > 0.85) && (pz < 1.50) && (dWing < dArm0 - 0.01);
        if (isArmVert) {
          const wLeak = wingLArr[vi] + wingRArr[vi];
          if (wLeak > 1e-4) {
            wingLArr[vi] = 0;
            wingRArr[vi] = 0;
            if (sum - wLeak < 0.05) {
              const chain = px >= 0 ? armBonesL : armBonesR;
              let bestBn = px >= 0 ? 'UpperArm.L' : 'UpperArm.R', bestBD = Infinity;
              for (const b of chain) {
                const [bd] = distToChain(px, py, pz, [b]);
                if (bd < bestBD) { bestBD = bd; bestBn = b.name; }
              }
              const dst = gMap.get(bestBn);
              if (dst) dst[vi] += wLeak;
            }
            fixedWingArmLeaks++;
          }
        } else if (isWingBlade) {
          const armArrays = [shLArr, shRArr, armLArr, armRArr, lowArmLArr, lowArmRArr, handLArr, handRArr];
          let aLeak = 0;
          for (const aa of armArrays) {
            if (aa && aa[vi] > 0) { aLeak += aa[vi]; aa[vi] = 0; }
          }
          if (aLeak > 1e-4) {
            if (px > 0) wingLArr[vi] += aLeak; else wingRArr[vi] += aLeak;
            fixedWingArmLeaks++;
          }
        } else if (py < chestY + 0.12) {
          const wLeak = wingLArr[vi] + wingRArr[vi];
          if (wLeak > 1e-4) {
            wingLArr[vi] = 0; wingRArr[vi] = 0;
            if (sum - wLeak < 0.05 && chestArr) chestArr[vi] += wLeak;
            fixedWingArmLeaks++;
          }
        }
      }
      // 3. Keep Tail bones off the front legs/torso
      if (tail1Arr && tail2Arr && tail3Arr && py < chestY + 0.10) {
        const tLeak = tail1Arr[vi] + tail2Arr[vi] + tail3Arr[vi];
        if (tLeak > 1e-4) {
          tail1Arr[vi] = 0; tail2Arr[vi] = 0; tail3Arr[vi] = 0;
          if (hipsArr) hipsArr[vi] += tLeak;
          fixedWingArmLeaks++;
        }
      }
    }
  }

  if (fixedUnweighted > 0 || fixedCuffLeaks > 0 || fixedWingArmLeaks > 0) {
    // Normalize & cap to top-4 influences per vertex for glTF 2.0 / game engines
    const gNames = Array.from(gMap.keys());
    const gArrs = gNames.map((nm) => gMap.get(nm));
    const nG = gArrs.length;
    for (let vi = 0; vi < nVerts; vi++) {
      let sum = 0;
      for (let gi = 0; gi < nG; gi++) sum += gArrs[gi][vi];
      if (sum > 1e-6) {
        const inv = 1.0 / sum;
        for (let gi = 0; gi < nG; gi++) gArrs[gi][vi] *= inv;
      }
    }
    const groupsOut = gNames.map((name, idx) => ({ name, weights: gArrs[idx] }));
    await ba.bulk.vertex_groups({ object: obj.name, clear: true, groups: groupsOut });
  }

  // 8. Live Pose-Test Verification Render (wave arm, tilt head, lift knee, sway tail & wings!)
  let poseRender = null;
  if (poseTestPng) {
    selectOnly([armObj], armObj);
    bpy.ops.object.mode_set({ mode: 'POSE' });
    const pb = armObj.pose.bones;
    const setRot = (name, rx, ry, rz) => {
      const b = pb.get(name);
      if (!b) return;
      b.rotation_mode = 'XYZ';
      b.rotation_euler = [rx * Math.PI / 180, ry * Math.PI / 180, rz * Math.PI / 180];
    };
    if (isNarrowArms) {
      // Arms hanging close to hips: lift left arm out cleanly & swing right arm slightly OUTWARD (never into thigh!)
      setRot('UpperArm.L', 18, 0, 42);
      setRot('LowerArm.L', 16, 0, 18);
      setRot('UpperArm.R', 8, 0, -14);
      setRot('LowerArm.R', 6, 0, -8);
    } else if (isAPose) {
      setRot('UpperArm.L', 28, 0, 26);
      setRot('LowerArm.L', 24, 0, 22);
      setRot('UpperArm.R', -12, 0, -14);
      setRot('LowerArm.R', -8, 0, -10);
    } else {
      setRot('UpperArm.L', 22, 0, 12);
      setRot('LowerArm.L', 24, 0, 16);
      setRot('UpperArm.R', -26, 0, -10);
      setRot('LowerArm.R', -12, 0, -14);
    }
    setRot('Head', -5, 10, 8);
    setRot('UpperLeg.R', 20, 0, 0);
    setRot('LowerLeg.R', -24, 0, 0);
    setRot('Tail.001', 0, 12, 0);
    setRot('Tail.002', 0, 14, 0);
    setRot('Wing.L', 0, 10, -8);
    setRot('Wing.R', 0, -10, 8);
    bpy.ops.object.mode_set({ mode: 'OBJECT' });

    poseRender = await renderArtStationStudio({
      obj,
      outPng: poseTestPng,
      contactSheetPng: null,
      resolution: [1024, 1024],
      samples,
      device,
      styleMode,
    });

    // Reset cleanly to rest pose before saving/exporting!
    selectOnly([armObj], armObj);
    bpy.ops.object.mode_set({ mode: 'POSE' });
    bpy.ops.pose.select_all({ action: 'SELECT' });
    bpy.ops.pose.transforms_clear();
    bpy.ops.object.mode_set({ mode: 'OBJECT' });
  }

  // 9. Pack textures, save .blend, and export skinned .glb
  try { bpy.ops.file.pack_all(); } catch (_) {}
  if (outBlend) {
    await ba.session.save({ path: outBlend });
  }
  let expRes = null;
  if (outGlb) {
    expRes = await ba.asset.export({
      path: outGlb,
      objects: [armObj.name, obj.name],
      apply_modifiers: false,
      export_animations: false,
    });
  }

  return {
    ok: true,
    bind_mode: bindMode,
    bone_count: rigPlan.bones.length,
    has_tail: rigPlan.has_tail,
    has_wings: rigPlan.has_wings,
    final_vertices: obj.data.vertices.length,
    final_polygons: obj.data.polygons.length,
    fixed_unweighted: fixedUnweighted,
    fixed_cuff_leaks: fixedCuffLeaks,
    fixed_wing_arm_leaks: fixedWingArmLeaks,
    preview,
    pose_render: poseRender,
    export: expRes,
  };
}
