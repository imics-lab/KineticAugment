// three.js scene of the ADL viewer: GT body and object next to the estimated ones, all root-relative.
// Loaded as an ES module by viewer.js; coordinate maths comes from core.js (window.AdlCore).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const C = window.AdlCore;
const col = (hex) => new THREE.Color(hex);
const UP = new THREE.Vector3(0, 1, 0);

const JOINT_R = 0.016;
const HAND_JOINT_R = 0.008;
const BONE_R = 0.007;

// One skeleton: a sphere per joint and a cylinder per bone, updated in place every frame.
class Skeleton3D {
  constructor(parent, nJoints, parents, color, opacity) {
    this.parents = parents;
    this.group = new THREE.Group();
    this.color = col(color);
    this.mat = new THREE.MeshStandardMaterial({ color: this.color, roughness: 0.6, metalness: 0.05,
      transparent: opacity < 1, opacity });
    this.hiMats = {};
    this.joints = [];
    this.bones = [];
    const sg = new THREE.SphereGeometry(1, 12, 8);
    for (let j = 0; j < nJoints; j++) {
      const m = new THREE.Mesh(sg, this.mat);
      m.visible = false;
      this.group.add(m);
      this.joints.push(m);
    }
    const cg = new THREE.CylinderGeometry(1, 1, 1, 8, 1);
    for (let j = 0; j < nJoints; j++) {
      const m = new THREE.Mesh(cg, this.mat);
      m.visible = false;
      this.group.add(m);
      this.bones.push(m);
    }
    parent.add(this.group);
  }

  material(hex) {
    if (!this.hiMats[hex]) {
      this.hiMats[hex] = new THREE.MeshStandardMaterial({ color: col(hex), roughness: 0.4,
        emissive: col(hex), emissiveIntensity: 0.35 });
    }
    return this.hiMats[hex];
  }

  // pts: array of [x,y,z] mm (camera frame) or null. highlight: {jointIndex: hex}.
  update(pts, highlight) {
    const n = pts ? pts.length : 0;
    const v = new THREE.Vector3(), w = new THREE.Vector3();
    for (let j = 0; j < this.joints.length; j++) {
      const m = this.joints[j], ok = j < n && C.isPoint(pts[j]);
      m.visible = ok;
      if (!ok) continue;
      const p = C.camToThree(pts[j]);
      m.position.set(p[0], p[1], p[2]);
      const hand = j >= 25 && n >= 55;
      const hi = highlight && highlight[j];
      m.material = hi ? this.material(hi) : this.mat;
      m.scale.setScalar(hi ? JOINT_R * 1.5 : hand ? HAND_JOINT_R : JOINT_R);
    }
    for (let j = 0; j < this.bones.length; j++) {
      const b = this.bones[j], par = this.parents[j];
      const ok = par >= 0 && j < n && par < n && C.isPoint(pts[j]) && C.isPoint(pts[par]);
      b.visible = ok;
      if (!ok) continue;
      const a = C.camToThree(pts[par]), c = C.camToThree(pts[j]);
      v.set(a[0], a[1], a[2]);
      w.set(c[0], c[1], c[2]);
      const d = w.clone().sub(v), len = d.length();
      if (len < 1e-6) { b.visible = false; continue; }
      b.position.copy(v).addScaledVector(d, 0.5);
      b.quaternion.setFromUnitVectors(UP, d.normalize());
      const hand = j >= 25 && n >= 55;
      const r = hand ? BONE_R * 0.6 : BONE_R;
      b.scale.set(r, len, r);
    }
  }

  setVisible(on) { this.group.visible = on; }
}

function ring(parent, hex) {
  const m = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.009, 8, 32),
    new THREE.MeshBasicMaterial({ color: col(hex), depthTest: false, transparent: true, opacity: 0.95 }));
  m.renderOrder = 10;
  m.visible = false;
  parent.add(m);
  return m;
}

export class AdlScene {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#f6f4ee");
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.05, 50);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x888899, 1.0));
    const dl = new THREE.DirectionalLight(0xffffff, 1.2);
    dl.position.set(1.5, 3, 3);
    this.scene.add(dl);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = false;
    this.world = new THREE.Group();     // everything tied to one clip
    this.scene.add(this.world);
    this.floor = new THREE.Group();
    this.world.add(this.floor);
    this.gtBody = null; this.estBody = null; this.estBodyKey = null;
    this.gtObj = null; this.estSpheres = []; this.estBoxes = [];
    this.rings = {};
    this.view = null;
    this.resetCamera();
    this.resize();
    this.renderer.setAnimationLoop(() => this.renderer.render(this.scene, this.camera));
    new ResizeObserver(() => this.resize()).observe(container);
  }

  resize() {
    const w = this.container.clientWidth || 640, h = this.container.clientHeight || 480;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // Where the recording camera was: on the +z side after the flip, a bit above, looking at the hips.
  resetCamera() {
    this.camera.position.set(0.0, 0.55, 2.7);
    this.controls.target.set(0, 0.05, 0);
    this.controls.update();
  }

  clear() {
    while (this.world.children.length) this.world.remove(this.world.children[0]);
    this.floor = new THREE.Group();
    this.world.add(this.floor);
    this.gtBody = this.estBody = this.gtObj = null;
    this.estBodyKey = null;
    this.estSpheres = []; this.estBoxes = []; this.rings = {};
  }

  // view: exported view JSON (or null to empty the scene); meshJson: {vertices, faces} or null.
  setClip(view, meshJson) {
    this.clear();
    this.view = view;
    if (!view || !view.three_d) return;
    const td = view.three_d, parents = view.skeleton.parents;
    const up = this.floorNormal(view);
    this.buildFloor(view, up);
    if (td.bodies.gt) this.gtBody = new Skeleton3D(this.world, 55, parents, C.COLORS.gtBody, 1);
    this.estBody = null;
    if (td.gt_object && meshJson) this.gtObj = this.buildMesh(meshJson);
    // estimated-object markers, one per hand
    for (let h = 0; h < 2; h++) {
      const s = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12),
        new THREE.MeshStandardMaterial({ color: col(C.COLORS.estObject), emissive: col(C.COLORS.estObject),
          emissiveIntensity: 0.3 }));
      s.visible = false;
      this.world.add(s);
      this.estSpheres.push(s);
      const g = new THREE.BoxGeometry(2, 2, 2);
      const box = new THREE.Group();
      box.add(new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: col(C.COLORS.estObject),
        transparent: true, opacity: 0.28, depthWrite: false })));
      box.add(new THREE.LineSegments(new THREE.EdgesGeometry(g),
        new THREE.LineBasicMaterial({ color: col(C.COLORS.estObject) })));
      box.matrixAutoUpdate = false;
      box.visible = false;
      this.world.add(box);
      this.estBoxes.push(box);
    }
    for (const side of ["gt_left", "gt_right", "m_left", "m_right"]) {
      this.rings[side] = ring(this.world, side.startsWith("gt") ? C.COLORS.contactGt : C.COLORS.contactMethod);
    }
    this.resetCamera();
  }

  // World up in the flipped frame. The camera was pitched down, so the floor is not the xz plane.
  floorNormal(view) {
    const p = view.metrics && view.metrics.body && view.metrics.body.camera_pitch_deg;
    if (typeof p !== "number") return new THREE.Vector3(0, 1, 0);
    const r = (p * Math.PI) / 180;
    return new THREE.Vector3(0, Math.cos(r), Math.sin(r));
  }

  buildFloor(view, up) {
    const bodies = view.three_d.bodies;
    const arr = bodies.gt || bodies.full || bodies.mediapipe;
    const hs = [];
    if (arr) {
      for (const fr of arr) {
        if (!fr) continue;
        let lo = Infinity;
        for (const p of fr) {
          if (!C.isPoint(p)) continue;
          const q = C.camToThree(p);
          lo = Math.min(lo, q[0] * up.x + q[1] * up.y + q[2] * up.z);
        }
        if (isFinite(lo)) hs.push(lo);
      }
    }
    hs.sort((a, b) => a - b);
    const level = hs.length ? hs[Math.floor(hs.length * 0.05)] - 0.02 : -0.95;
    const grid = new THREE.GridHelper(6, 24, 0x9aa3b2, 0xcfd3da);
    // GridHelper lies in xz with normal +y; turn the normal onto the floor normal.
    grid.quaternion.setFromUnitVectors(UP, up);
    grid.position.copy(up).multiplyScalar(level);
    this.floor.add(grid);
    const axes = new THREE.AxesHelper(0.25);   // at the root: x red right, y green up, z blue to camera
    this.floor.add(axes);
  }

  buildMesh(json) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(json.vertices.flat()), 3));
    g.setIndex(json.faces.flat());
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: col(C.COLORS.gtObject),
      transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }));
    mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(g, 35),
      new THREE.LineBasicMaterial({ color: 0x555a63, transparent: true, opacity: 0.6 })));
    mesh.matrixAutoUpdate = false;
    mesh.visible = false;
    this.world.add(mesh);
    return mesh;
  }

  // Display pose of a model-frame object posed as R v + c in the camera frame: F R and F c.
  static poseMatrix(obj, R, centre, scale) {
    const m = C.poseRows(R, centre, scale);
    obj.matrix.set(
      m[0][0], m[0][1], m[0][2], m[0][3],
      m[1][0], m[1][1], m[1][2], m[1][3],
      m[2][0], m[2][1], m[2][2], m[2][3],
      0, 0, 0, 1);
    obj.matrixWorldNeedsUpdate = true;
  }

  ensureEstBody(key) {
    if (this.estBodyKey === key && this.estBody) return;
    if (this.estBody) this.world.remove(this.estBody.group);
    const arr = this.view.three_d.bodies[key];
    const n = arr && arr.find((f) => f && f.length) ? arr.find((f) => f && f.length).length : 22;
    this.estBody = new Skeleton3D(this.world, n, this.view.skeleton.parents, C.COLORS.estBody, 1);
    this.estBodyKey = key;
  }

  // sel: {body, source, repr, method}; showGt / showEst toggles.
  setFrame(t, sel, show) {
    const view = this.view;
    if (!view || !view.three_d) return;
    const td = view.three_d, sk = view.skeleton;
    const gtC = view.contact && view.contact.gt ? view.contact.gt[t] : null;
    const mC = view.contact && view.contact.methods && view.contact.methods[sel.source]
      && view.contact.methods[sel.source][sel.method] ? view.contact.methods[sel.source][sel.method][t] : null;
    const hj = sk.hand_joints;
    const wrists = [hj.left_wrist, hj.right_wrist];
    const hands = [hj.left_hand, hj.right_hand];

    if (this.gtBody) {
      this.gtBody.setVisible(show.gtBody);
      const hi = {};
      [0, 1].forEach((h) => {
        if (gtC && gtC[h]) { hi[wrists[h]] = C.COLORS.contactGt; hands[h].forEach((j) => { hi[j] = C.COLORS.contactGt; }); }
      });
      this.gtBody.update(td.bodies.gt[t], hi);
    }
    if (td.bodies[sel.body]) {
      this.ensureEstBody(sel.body);
      this.estBody.setVisible(show.estBody);
      const hi = {};
      [0, 1].forEach((h) => { if (mC && mC[h]) hi[wrists[h]] = C.COLORS.contactMethod; });
      this.estBody.update(td.bodies[sel.body][t], hi);
    } else if (this.estBody) this.estBody.setVisible(false);   // this clip has no such body (null)
    // contact rings at the wrists: GT ring on the GT body, magenta ring on the estimated body
    [0, 1].forEach((h) => {
      const side = ["left", "right"][h];
      const place = (r, pts, on) => {
        const ok = on && pts && C.isPoint(pts[wrists[h]]);
        r.visible = !!ok;
        if (!ok) return;
        const p = C.camToThree(pts[wrists[h]]);
        r.position.set(p[0], p[1], p[2]);
        r.quaternion.copy(this.camera.quaternion);
      };
      place(this.rings["gt_" + side], td.bodies.gt && td.bodies.gt[t], show.gtBody && gtC && gtC[h]);
      place(this.rings["m_" + side], td.bodies[sel.body] && td.bodies[sel.body][t], show.estBody && mC && mC[h]);
    });

    // GT object
    if (this.gtObj) {
      const go = td.gt_object, c = go.centre[t], R = go.rot[t];
      const ok = show.gtObject && c && C.isPoint(c) && R && R[0] && R[0][0] != null;
      this.gtObj.visible = !!ok;
      if (ok) AdlScene.poseMatrix(this.gtObj, R, c, [0.001, 0.001, 0.001]);
    }
    // estimated objects, one per hand (valid frames only)
    const src = td.objects && td.objects[sel.source];
    ["left", "right"].forEach((side, h) => {
      const sphere = this.estSpheres[h], box = this.estBoxes[h];
      sphere.visible = false; box.visible = false;
      const o = src && src[side];
      if (!o || !show.estObject || !o.valid || !o.valid[t]) return;
      if (sel.repr === "R3") {
        const r3 = o.R3, ax = r3 && r3.axes[t], hf = r3 && r3.half[t], ce = r3 && r3.center[t];
        if (!ax || !ax[0] || ax[0][0] == null || !C.isPoint(ce) || !hf || hf[0] == null) return;
        // axes rows are the box axes; the rotation matrix has them as columns
        const R = [[ax[0][0], ax[1][0], ax[2][0]], [ax[0][1], ax[1][1], ax[2][1]], [ax[0][2], ax[1][2], ax[2][2]]];
        AdlScene.poseMatrix(box, R, ce, [hf[0] * 0.001, hf[1] * 0.001, hf[2] * 0.001]);
        box.visible = true;
      } else {
        const p = o[sel.repr] && o[sel.repr][t];
        if (!C.isPoint(p)) return;
        const q = C.camToThree(p);
        sphere.position.set(q[0], q[1], q[2]);
        sphere.visible = true;
      }
    });
  }
}
