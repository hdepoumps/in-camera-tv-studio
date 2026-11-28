import { describe, expect, it } from "vitest";
import * as THREE from "three";
import {
  cameraCenter,
  cameraForSize,
  createCameraViewCamera,
  createTVViewCamera,
  depthPlanes,
  estimatedCamera,
  poseFromAssumptions,
  projectPoint,
  projectWithThreeCamera,
  rodrigues,
  rodriguesInverse,
  rtMatrices,
  tvMToPx,
  tvPxToM,
} from "./camera";
import type { CameraModel, TVInfo, TVPose } from "./protocol";
import type { Vec3 } from "./scene-types";

// Test data built here (independent from the config).
const TV: TVInfo = { resolution_px: [3840, 2160], active_area_m: [1.66, 0.934] };
const NEAR = 0.05;
const FAR = 500;

function mul(R: number[][], v: number[]): number[] {
  return [0, 1, 2].map((i) => R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2]);
}

/** Tilted, non-symmetric pose, off-centre eye (Cx != 0, Cy != 0): discriminates R / R^T and signs. */
function tiltedPose(): TVPose {
  const rvec: [number, number, number] = [Math.PI - 0.12, 0.17, -0.08];
  const R = rodrigues(rvec);
  const C = [0.23, -0.31, 2.4];
  const t = mul(R, C).map((x) => -x) as [number, number, number];
  return { rvec, tvec: t };
}

/** Camera with an off-centre principal point and a slight skew. */
function offCentreCamera(): CameraModel {
  return {
    width: 1080,
    height: 1920,
    K: [
      [3180.5, 1.7, 551.3],
      [0, 3205.25, 941.8],
      [0, 0, 1],
    ],
    dist: [0.01, -0.02, 0, 0, 0],
  };
}

function pseudoRandom(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

const ASSUMPTIONS = { camera_height_m: 1.15, camera_to_presenter_m: 2.0, presenter_to_screen_m: 0.35 };

describe("rodrigues", () => {
  it("gives an orthonormal rotation and inverts", () => {
    const rvec: [number, number, number] = [0.3, -1.1, 0.7];
    const R = rodrigues(rvec);
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        const p = R[0][i] * R[0][j] + R[1][i] * R[1][j] + R[2][i] * R[2][j];
        expect(p).toBeCloseTo(i === j ? 1 : 0, 12);
      }
    const r2 = rodriguesInverse(R);
    r2.forEach((x, i) => expect(x).toBeCloseTo(rvec[i], 10));
  });

  it("[pi, 0, 0] gives diag(1, -1, -1)", () => {
    const R = rodrigues([Math.PI, 0, 0]);
    const expected = [
      [1, 0, 0],
      [0, -1, 0],
      [0, 0, -1],
    ];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(R[i][j]).toBeCloseTo(expected[i][j], 12);
    const r = rodriguesInverse(R);
    expect(Math.abs(r[0])).toBeCloseTo(Math.PI, 6);
  });
});

describe("estimated camera and assumed pose", () => {
  it("estimatedCamera follows the convention", () => {
    const c = estimatedCamera(1080, 1920, 3200);
    expect(c.K[0][0]).toBe(3200);
    expect(c.K[1][1]).toBe(3200);
    expect(c.K[0][2]).toBe(539.5);
    expect(c.K[1][2]).toBe(959.5);
    const c2 = estimatedCamera(540, 960, 3200);
    expect(c2.K[0][0]).toBe(1600);
    expect(c2.K[0][2]).toBe(269.5);
  });

  it("poseFromAssumptions places C and looks towards -Z", () => {
    const pose = poseFromAssumptions(ASSUMPTIONS, { ...TV, active_bottom_height_m: 0.53 });
    expect(pose.rvec).toEqual([Math.PI, 0, 0]);
    const C = cameraCenter(pose);
    expect(C[0]).toBeCloseTo(0, 12);
    expect(C[1]).toBeCloseTo(1.15 - (0.53 + 0.934 / 2), 12);
    expect(C[2]).toBeCloseTo(2.35, 12);
    // The screen point at camera height lands on the optical axis.
    const cam = estimatedCamera(1080, 1920, 3200);
    const [u, v] = projectPoint([0, C[1], 0], cam, pose);
    expect(u).toBeCloseTo(539.5, 9);
    expect(v).toBeCloseTo(959.5, 9);
    // The top of the screen is higher in the image (smaller v).
    expect(projectPoint([0, 0.4, 0], cam, pose)[1]).toBeLessThan(v);
  });

  it("rtMatrices and cameraCenter are consistent", () => {
    const pose = tiltedPose();
    const { R, t } = rtMatrices(pose);
    const C = cameraCenter(pose);
    const x = mul(R, C).map((v, i) => v + t[i]);
    x.forEach((v) => expect(Math.abs(v)).toBeLessThan(1e-12));
    expect(C[0]).toBeCloseTo(0.23, 12);
    expect(C[1]).toBeCloseTo(-0.31, 12);
  });

  it("cameraForSize keeps the image borders", () => {
    const cam = offCentreCamera();
    const half = cameraForSize(cam, 540, 960);
    const pose = tiltedPose();
    const p: Vec3 = [0.2, 0.1, -1];
    const [u, v] = projectPoint(p, cam, pose);
    const [u2, v2] = projectPoint(p, half, pose);
    expect(u2 + 0.5).toBeCloseTo((u + 0.5) / 2, 9);
    expect(v2 + 0.5).toBeCloseTo((v + 0.5) / 2, 9);
    expect(cameraForSize(cam, 1080, 1920)).toBe(cam);
  });
});

describe("three camera view = OpenCV pinhole", () => {
  it("a 3D point projected by the three matrices lands on the projectPoint pixel (< 1e-6 px)", () => {
    const cam = offCentreCamera();
    const pose = tiltedPose();
    const camera = createCameraViewCamera(cam, pose, NEAR, FAR);
    const rnd = pseudoRandom(7);
    let maxErr = 0;
    for (let i = 0; i < 200; i++) {
      const p: Vec3 = [(rnd() - 0.5) * 3, (rnd() - 0.5) * 3, -rnd() * 6];
      const expected = projectPoint(p, cam, pose);
      const got = projectWithThreeCamera(p, camera, cam.width, cam.height);
      maxErr = Math.max(maxErr, Math.abs(expected[0] - got[0]), Math.abs(expected[1] - got[1]));
    }
    expect(maxErr).toBeLessThan(1e-6);
  });

  it("also on the assumed pose", () => {
    const cam = estimatedCamera(1080, 1920, 3200);
    const pose = poseFromAssumptions(ASSUMPTIONS, { ...TV, active_bottom_height_m: 0.53 });
    const camera = createCameraViewCamera(cam, pose, NEAR, FAR);
    for (const p of [
      [0.3, 0.6, -1],
      [-0.8, -0.4, 0],
      [0.1, 1.2, -3],
    ] as Vec3[]) {
      const a = projectPoint(p, cam, pose);
      const b = projectWithThreeCamera(p, camera, 1080, 1920);
      expect(Math.abs(a[0] - b[0])).toBeLessThan(1e-6);
      expect(Math.abs(a[1] - b[1])).toBeLessThan(1e-6);
    }
  });

  it("the principal point lands on the expected NDC (pixel-centre convention)", () => {
    const cam = estimatedCamera(1080, 1920, 3200);
    const pose = poseFromAssumptions(ASSUMPTIONS, { ...TV, active_bottom_height_m: 0.53 });
    const camera = createCameraViewCamera(cam, pose, NEAR, FAR);
    const C = cameraCenter(pose);
    const ndc = new THREE.Vector3(C[0], C[1], -1).project(camera);
    // u = cx = 539.5 -> x_ndc = 2 * 540 / 1080 - 1 = 0
    expect(ndc.x).toBeCloseTo(0, 12);
    expect(ndc.y).toBeCloseTo(0, 12);
  });

  it("the three view frame is OpenCV with y and z flipped", () => {
    const pose = tiltedPose();
    const camera = createCameraViewCamera(offCentreCamera(), pose, NEAR, FAR);
    const { R, t } = rtMatrices(pose);
    const p: Vec3 = [0.4, -0.2, -1.3];
    const cv = mul(R, p).map((v, i) => v + t[i]);
    const view = new THREE.Vector3(...p).applyMatrix4(camera.matrixWorldInverse);
    expect(view.x).toBeCloseTo(cv[0], 12);
    expect(view.y).toBeCloseTo(-cv[1], 12);
    expect(view.z).toBeCloseTo(-cv[2], 12);
  });

  it("the matrices are frozen", () => {
    const camera = createCameraViewCamera(offCentreCamera(), tiltedPose(), NEAR, FAR);
    const proj = camera.projectionMatrix.clone();
    const world = camera.matrixWorld.clone();
    camera.fov = 10;
    camera.position.set(5, 5, 5);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld(true);
    expect(camera.projectionMatrix.equals(proj)).toBe(true);
    expect(camera.matrixWorld.equals(world)).toBe(true);
  });
});

describe("TV view (Kooima)", () => {
  it("corners and centres of TV pixels land exactly where expected", () => {
    const pose = tiltedPose();
    const camera = createTVViewCamera(pose, TV, NEAR, FAR);
    const [W, H] = TV.resolution_px;
    const pixels: [number, number][] = [
      [0, 0],
      [W - 1, H - 1],
      [1234, 567],
      [W - 1, 0],
      [17, H - 3],
    ];
    for (const [u, v] of pixels) {
      for (const [du, dv] of [
        [0, 0],
        [-0.5, -0.5],
        [0.5, 0.5],
      ]) {
        const q = tvPxToM(u + du, v + dv, TV);
        const [uu, vv] = projectWithThreeCamera(q, camera, W, H);
        expect(Math.abs(uu - (u + du))).toBeLessThan(1e-6);
        expect(Math.abs(vv - (v + dv))).toBeLessThan(1e-6);
      }
    }
    // Top-left corner of the active area: edge of pixel (0, 0) at (-0.5, -0.5).
    const [u0, v0] = projectWithThreeCamera([-0.83, 0.467, 0], camera, W, H);
    expect(Math.abs(u0 + 0.5)).toBeLessThan(1e-6);
    expect(Math.abs(v0 + 0.5)).toBeLessThan(1e-6);
    // NDC at the borders: x = +1 on the right, y = -1 at the bottom.
    const ndc = new THREE.Vector3(0.83, -0.467, 0).project(camera);
    expect(ndc.x).toBeCloseTo(1, 12);
    expect(ndc.y).toBeCloseTo(-1, 12);
    // Centre of pixel (0, 0): x_ndc = 2 * 0.5 / W - 1.
    const c00 = new THREE.Vector3(...tvPxToM(0, 0, TV)).project(camera);
    expect(c00.x).toBeCloseTo(1 / W - 1, 12);
    expect(c00.y).toBeCloseTo(1 - 1 / H, 12);
  });

  it("with a guard band, pixel (u, v) of the larger render is TV pixel (u - m, v - m)", () => {
    const pose = tiltedPose();
    const m = 24;
    const camera = createTVViewCamera(pose, TV, NEAR, FAR, m);
    const [W, H] = TV.resolution_px;
    for (const [u, v] of [
      [0, 0],
      [W - 1, H - 1],
      [-m, -m],
      [W - 1 + m, 300],
    ] as [number, number][]) {
      const [uu, vv] = projectWithThreeCamera(tvPxToM(u, v, TV), camera, W + 2 * m, H + 2 * m);
      expect(Math.abs(uu - (u + m))).toBeLessThan(1e-6);
      expect(Math.abs(vv - (v + m))).toBeLessThan(1e-6);
    }
  });

  it("the TV-view eye is the camera centre", () => {
    const pose = tiltedPose();
    const camera = createTVViewCamera(pose, TV, NEAR, FAR);
    const p = new THREE.Vector3().setFromMatrixPosition(camera.matrixWorld);
    const C = cameraCenter(pose);
    expect(p.x).toBeCloseTo(C[0], 12);
    expect(p.y).toBeCloseTo(C[1], 12);
    expect(p.z).toBeCloseTo(C[2], 12);
  });

  it("TV view / camera view consistency: exact alignment through the panel", () => {
    const cam = offCentreCamera();
    const pose = tiltedPose();
    const tvCamera = createTVViewCamera(pose, TV, NEAR, FAR);
    const [W, H] = TV.resolution_px;
    const rnd = pseudoRandom(42);
    let maxErr = 0;
    for (let i = 0; i < 200; i++) {
      // backdrop point behind the screen (Z < 0)
      const P: Vec3 = [(rnd() - 0.5) * 4, (rnd() - 0.5) * 3, -0.05 - rnd() * 8];
      const [u, v] = projectWithThreeCamera(P, tvCamera, W, H);
      const Q = tvPxToM(u, v, TV); // panel point (X, Y, 0) that shows P
      expect(Q[2]).toBe(0);
      const viaTV = projectPoint(Q, cam, pose);
      const direct = projectPoint(P, cam, pose);
      maxErr = Math.max(maxErr, Math.abs(viaTV[0] - direct[0]), Math.abs(viaTV[1] - direct[1]));
    }
    expect(maxErr).toBeLessThan(1e-6);
  });

  it("tvPxToM and tvMToPx are inverse", () => {
    const q = tvPxToM(100.25, 2000.5, TV);
    const [u, v] = tvMToPx(q[0], q[1], TV);
    expect(u).toBeCloseTo(100.25, 9);
    expect(v).toBeCloseTo(2000.5, 9);
    expect(tvPxToM(-0.5, -0.5, TV)[0]).toBeCloseTo(-0.83, 12);
    expect(tvPxToM(-0.5, -0.5, TV)[1]).toBeCloseTo(0.467, 12);
  });

  it("refuses an eye behind the screen", () => {
    const pose: TVPose = { rvec: [0, 0, 0], tvec: [0, 0, 2] }; // C = (0, 0, -2)
    expect(() => createTVViewCamera(pose, TV, NEAR, FAR)).toThrow();
  });
});

describe("depthPlanes", () => {
  it("near is in front of the panel, far beyond the farthest corner", () => {
    const pose = poseFromAssumptions(ASSUMPTIONS, { ...TV, active_bottom_height_m: 0.53 });
    const box = new THREE.Box3(new THREE.Vector3(-2, -1, -6), new THREE.Vector3(2, 3, -0.1));
    const { near, far } = depthPlanes(box, pose);
    expect(near).toBeGreaterThan(0);
    expect(near).toBeLessThan(2.35);
    const C = cameraCenter(pose);
    expect(far).toBeGreaterThan(Math.hypot(2, -1 - C[1], -6 - C[2]));
  });
});
