// Camera model and poses (ARCHITECTURE.md §1), browser side.
// Conventions:
//   - TV frame (world): metres, origin at the centre of the active area, X right, Y up, Z towards the camera;
//   - OpenCV camera frame: x right, y down, z forward; X_cam = R · X_tv + t;
//   - three.js camera frame: same x, y and z flipped (S = diag(1, -1, -1));
//   - OpenCV pixel u (pixel centre) = window coordinate u + 0.5:
//       x_ndc = 2(u + 0.5)/w - 1   and   y_ndc = 1 - 2(v + 0.5)/h.
import * as THREE from "three";
import type { CameraModel, TVInfo, TVPose } from "./protocol";
import type { Vec3 } from "./scene-types";

export type Matrix3 = number[][];

/** Setup Calculator assumptions used for the pose (metres, heights from the floor). */
export interface PoseAssumptions {
  camera_height_m: number;
  camera_to_presenter_m: number;
  presenter_to_screen_m: number;
}

// ---------------------------------------------------------------------------
// Basic algebra
// ---------------------------------------------------------------------------

function matVec(M: Matrix3, v: ArrayLike<number>): Vec3 {
  return [
    M[0][0] * v[0] + M[0][1] * v[1] + M[0][2] * v[2],
    M[1][0] * v[0] + M[1][1] * v[1] + M[1][2] * v[2],
    M[2][0] * v[0] + M[2][1] * v[1] + M[2][2] * v[2],
  ];
}

function transpose(M: Matrix3): Matrix3 {
  return [
    [M[0][0], M[1][0], M[2][0]],
    [M[0][1], M[1][1], M[2][1]],
    [M[0][2], M[1][2], M[2][2]],
  ];
}

/** Rodrigues (like cv2.Rodrigues): rotation vector -> 3x3 matrix. */
export function rodrigues(rvec: ArrayLike<number>): number[][] {
  const rx = rvec[0];
  const ry = rvec[1];
  const rz = rvec[2];
  const theta = Math.hypot(rx, ry, rz);
  if (theta < 1e-12) {
    // first-order expansion: R = I + [r]x
    return [
      [1, -rz, ry],
      [rz, 1, -rx],
      [-ry, rx, 1],
    ];
  }
  const kx = rx / theta;
  const ky = ry / theta;
  const kz = rz / theta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const v = 1 - c;
  return [
    [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
    [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
    [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v],
  ];
}

/** Inverse Rodrigues: 3x3 rotation matrix -> rotation vector (like cv2.Rodrigues). */
export function rodriguesInverse(R: Matrix3): [number, number, number] {
  const trace = R[0][0] + R[1][1] + R[2][2];
  const cosT = Math.min(1, Math.max(-1, (trace - 1) / 2));
  const theta = Math.acos(cosT);
  const ax = R[2][1] - R[1][2];
  const ay = R[0][2] - R[2][0];
  const az = R[1][0] - R[0][1];
  const twoSin = Math.hypot(ax, ay, az); // = 2 sin(theta)
  if (theta < 1e-12) return [ax / 2, ay / 2, az / 2];
  if (twoSin > 1e-6) {
    const f = theta / twoSin;
    return [ax * f, ay * f, az * f];
  }
  // theta close to pi: axis from (R + I) / 2 = k k^T
  const xx = Math.sqrt(Math.max(0, (R[0][0] + 1) / 2));
  const yy = Math.sqrt(Math.max(0, (R[1][1] + 1) / 2));
  const zz = Math.sqrt(Math.max(0, (R[2][2] + 1) / 2));
  let k: Vec3;
  if (xx >= yy && xx >= zz) k = [xx, (R[0][1] + R[1][0]) / (4 * xx), (R[0][2] + R[2][0]) / (4 * xx)];
  else if (yy >= zz) k = [(R[0][1] + R[1][0]) / (4 * yy), yy, (R[1][2] + R[2][1]) / (4 * yy)];
  else k = [(R[0][2] + R[2][0]) / (4 * zz), (R[1][2] + R[2][1]) / (4 * zz), zz];
  const n = Math.hypot(k[0], k[1], k[2]);
  return [(k[0] / n) * theta, (k[1] / n) * theta, (k[2] / n) * theta];
}

// ---------------------------------------------------------------------------
// Camera model and pose
// ---------------------------------------------------------------------------

/** Estimated camera before ChArUco: fx = fy = focal * height / 1920, principal point at the image centre. */
export function estimatedCamera(width: number, height: number, focalPx1920: number): CameraModel {
  const f = (focalPx1920 * height) / 1920;
  return {
    width,
    height,
    K: [
      [f, 0, (width - 1) / 2],
      [0, f, (height - 1) / 2],
      [0, 0, 1],
    ],
    dist: [0, 0, 0, 0, 0],
  };
}

/**
 * Assumed pose: camera at C = (0, c - (active_bottom + h/2), D) with D = camera -> presenter + presenter -> screen,
 * looking horizontally towards -Z: R = diag(1, -1, -1) (rvec = [pi, 0, 0]), t = -R·C.
 */
export function poseFromAssumptions(
  a: PoseAssumptions,
  tv: TVInfo & { active_bottom_height_m: number },
): TVPose {
  const h = tv.active_area_m[1];
  const D = a.camera_to_presenter_m + a.presenter_to_screen_m;
  const C: Vec3 = [0, a.camera_height_m - (tv.active_bottom_height_m + h / 2), D];
  // t = -R·C with R = diag(1, -1, -1) exactly ("+ 0" avoids a -0).
  return { rvec: [Math.PI, 0, 0], tvec: [-C[0] + 0, C[1], C[2]] };
}

/** R (3x3) and t of the pose: X_cam = R · X_tv + t. */
export function rtMatrices(pose: TVPose): { R: number[][]; t: number[] } {
  return { R: rodrigues(pose.rvec), t: [pose.tvec[0], pose.tvec[1], pose.tvec[2]] };
}

/** Camera centre in the TV frame: C = -R^T t. */
export function cameraCenter(pose: TVPose): Vec3 {
  const { R, t } = rtMatrices(pose);
  const c = matVec(transpose(R), t);
  return [-c[0], -c[1], -c[2]];
}

/** Pinhole projection (no distortion) of a TV-frame point, in OpenCV pixels (u, v). */
export function projectPoint(p: Vec3, cam: CameraModel, pose: TVPose): [number, number] {
  const { R, t } = rtMatrices(pose);
  const x = matVec(R, p);
  const X = x[0] + t[0];
  const Y = x[1] + t[1];
  const Z = x[2] + t[2];
  const K = cam.K;
  return [(K[0][0] * X + K[0][1] * Y) / Z + K[0][2], (K[1][1] * Y) / Z + K[1][2]];
}

/**
 * Rescale K to another render size (same image borders, OpenCV pixel convention):
 * u' + 0.5 = (u + 0.5) * width' / width.
 */
export function cameraForSize(cam: CameraModel, width: number, height: number): CameraModel {
  if (cam.width === width && cam.height === height) return cam;
  const sx = width / cam.width;
  const sy = height / cam.height;
  const K = cam.K;
  return {
    width,
    height,
    K: [
      [K[0][0] * sx, K[0][1] * sx, (K[0][2] + 0.5) * sx - 0.5],
      [0, K[1][1] * sy, (K[1][2] + 0.5) * sy - 0.5],
      [0, 0, 1],
    ],
    dist: cam.dist,
  };
}

// ---------------------------------------------------------------------------
// three.js cameras
// ---------------------------------------------------------------------------

/** Freeze a camera's matrices: three no longer updates them automatically. */
function freezeCamera(
  camera: THREE.PerspectiveCamera,
  world: THREE.Matrix4,
  projection: THREE.Matrix4,
  near: number,
  far: number,
): THREE.PerspectiveCamera {
  camera.near = near;
  camera.far = far;
  camera.matrixAutoUpdate = false;
  camera.matrixWorldAutoUpdate = false;
  camera.matrix.copy(world);
  camera.matrix.decompose(camera.position, camera.quaternion, camera.scale);
  camera.matrixWorld.copy(world);
  camera.matrixWorldInverse.copy(world).invert();
  camera.matrixWorldNeedsUpdate = false;
  camera.projectionMatrix.copy(projection);
  camera.projectionMatrixInverse.copy(projection).invert();
  // The projection is imposed: any attempt to recompute it is ignored.
  camera.updateProjectionMatrix = () => {};
  const frozenWorld = world.clone();
  camera.updateMatrixWorld = () => {
    camera.matrixWorld.copy(frozenWorld);
    camera.matrixWorldInverse.copy(frozenWorld).invert();
  };
  camera.updateWorldMatrix = () => {
    camera.matrixWorld.copy(frozenWorld);
    camera.matrixWorldInverse.copy(frozenWorld).invert();
  };
  return camera;
}

/** Rows 3 and 4 of the OpenGL projection (depth and w = -z). */
function depthRows(near: number, far: number): [number, number] {
  return [-(far + near) / (far - near), (-2 * far * near) / (far - near)];
}

/** World matrix of the three camera: [R^T·S | C], S = diag(1, -1, -1). */
export function cameraWorldMatrix(pose: TVPose): THREE.Matrix4 {
  const { R } = rtMatrices(pose);
  const C = cameraCenter(pose);
  const Rt = transpose(R);
  // columns of R^T·S: column 0 unchanged, columns 1 and 2 negated
  const m = new THREE.Matrix4();
  m.set(
    Rt[0][0], -Rt[0][1], -Rt[0][2], C[0],
    Rt[1][0], -Rt[1][1], -Rt[1][2], C[1],
    Rt[2][0], -Rt[2][1], -Rt[2][2], C[2],
    0, 0, 0, 1,
  );
  return m;
}

/** three projection built from K, such that the centre of OpenCV pixel (u, v) lands at window (u + 0.5, v + 0.5). */
export function projectionFromK(cam: CameraModel, near: number, far: number): THREE.Matrix4 {
  const w = cam.width;
  const h = cam.height;
  const K = cam.K;
  const fx = K[0][0];
  const s = K[0][1];
  const cx = K[0][2];
  const fy = K[1][1];
  const cy = K[1][2];
  const [c, d] = depthRows(near, far);
  const m = new THREE.Matrix4();
  m.set(
    (2 * fx) / w, (-2 * s) / w, 1 - (2 * cx + 1) / w, 0,
    0, (2 * fy) / h, (2 * cy + 1) / h - 1, 0,
    0, 0, c, d,
    0, 0, -1, 0,
  );
  return m;
}

/** three camera of the camera view (pinhole K, R, t; no distortion). Frozen matrices. */
export function createCameraViewCamera(
  cam: CameraModel,
  pose: TVPose,
  near: number,
  far: number,
): THREE.PerspectiveCamera {
  const camera = new THREE.PerspectiveCamera();
  camera.name = "camera-view";
  return freezeCamera(camera, cameraWorldMatrix(pose), projectionFromK(cam, near, far), near, far);
}

/**
 * three camera of the TV view: off-axis projection (Kooima). Eye = camera centre C, window = active area (plane Z = 0),
 * screen axes = TV-frame axes. The left edge of the active area (X = -w/2) lands at x_ndc = -1 and the top edge
 * (Y = +h/2) at y_ndc = +1: TV pixel (u, v) shows the scene through the panel point (X, Y, 0).
 * `marginPx` (guard band, TV pixels): the window is enlarged by that many pixels of the same pitch on every side,
 * for a render of (W + 2·margin) × (H + 2·margin) whose pixel (u, v) is TV pixel (u − margin, v − margin)
 * (studio/render/planar.py ray_matrix). The live preview uses no margin.
 */
export function createTVViewCamera(
  pose: TVPose,
  tv: TVInfo,
  near: number,
  far: number,
  marginPx = 0,
): THREE.PerspectiveCamera {
  const pe = cameraCenter(pose);
  const d = pe[2]; // distance from the eye to the screen plane
  if (!(d > 0)) throw new Error(`TV view impossible: the eye must be in front of the screen (Z = ${d}).`);
  const lx = tv.active_area_m[0] * (1 + (2 * marginPx) / tv.resolution_px[0]);
  const ly = tv.active_area_m[1] * (1 + (2 * marginPx) / tv.resolution_px[1]);
  const k = near / d;
  const l = (-lx / 2 - pe[0]) * k;
  const r = (lx / 2 - pe[0]) * k;
  const b = (-ly / 2 - pe[1]) * k;
  const t = (ly / 2 - pe[1]) * k;
  const [c, dd] = depthRows(near, far);
  const proj = new THREE.Matrix4();
  proj.set(
    (2 * near) / (r - l), 0, (r + l) / (r - l), 0,
    0, (2 * near) / (t - b), (t + b) / (t - b), 0,
    0, 0, c, dd,
    0, 0, -1, 0,
  );
  const world = new THREE.Matrix4().makeTranslation(pe[0], pe[1], pe[2]);
  const camera = new THREE.PerspectiveCamera();
  camera.name = "tv-view";
  return freezeCamera(camera, world, proj, near, far);
}

// ---------------------------------------------------------------------------
// Conversion helpers (tests, gallery)
// ---------------------------------------------------------------------------

/** OpenCV pixel (u, v) obtained by projecting p with a three camera (current matrices), for a w x h image. */
export function projectWithThreeCamera(p: Vec3, camera: THREE.Camera, w: number, h: number): [number, number] {
  const v = new THREE.Vector4(p[0], p[1], p[2], 1)
    .applyMatrix4(camera.matrixWorldInverse)
    .applyMatrix4(camera.projectionMatrix);
  const xn = v.x / v.w;
  const yn = v.y / v.w;
  return [((xn + 1) * w) / 2 - 0.5, ((1 - yn) * h) / 2 - 0.5];
}

/** TV pixel (u, v) -> panel point (X, Y, 0) in metres (like studio.geometry.frames.tv_px_to_m). */
export function tvPxToM(u: number, v: number, tv: TVInfo): Vec3 {
  const [W, H] = tv.resolution_px;
  const px = tv.active_area_m[0] / W;
  const py = tv.active_area_m[1] / H;
  return [(u - (W - 1) / 2) * px, ((H - 1) / 2 - v) * py, 0];
}

/** Panel point (X, Y) in metres -> TV pixel (u, v) (like studio.geometry.frames.tv_m_to_px). */
export function tvMToPx(X: number, Y: number, tv: TVInfo): [number, number] {
  const [W, H] = tv.resolution_px;
  const px = tv.active_area_m[0] / W;
  const py = tv.active_area_m[1] / H;
  return [X / px + (W - 1) / 2, (H - 1) / 2 - Y / py];
}

/**
 * Near and far planes adapted to a scene bounding box and the eye: near is a fraction of the eye -> panel distance
 * (the backdrop is behind the panel), far covers the farthest box corner with a margin.
 */
export function depthPlanes(
  box: THREE.Box3,
  pose: TVPose,
  opts?: { nearFraction?: number; farMargin?: number },
): { near: number; far: number } {
  const nearFraction = opts?.nearFraction ?? 0.1;
  const farMargin = opts?.farMargin ?? 1.5;
  const C = cameraCenter(pose);
  const eye = new THREE.Vector3(C[0], C[1], C[2]);
  const panelDistance = Math.abs(C[2]);
  const near = Math.max(1e-3, panelDistance * nearFraction);
  let farthest = panelDistance;
  if (!box.isEmpty()) {
    const q = new THREE.Vector3();
    for (const x of [box.min.x, box.max.x])
      for (const y of [box.min.y, box.max.y])
        for (const z of [box.min.z, box.max.z]) farthest = Math.max(farthest, eye.distanceTo(q.set(x, y, z)));
  }
  return { near, far: Math.max(near * 2, farthest * farMargin) };
}
