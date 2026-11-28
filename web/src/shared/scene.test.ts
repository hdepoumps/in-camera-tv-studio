// Structure of the built three.js scene (node: no WebGL, no DOM; text, image and texture objects are not exercised).
import { describe, expect, it } from "vitest";
import * as THREE from "three";
import { buildScene, sceneBox } from "./scene";
import type { Scene } from "./scene-types";

function testScene(): Scene {
  return {
    version: 1,
    id: "test",
    name: "Test",
    brand: "neutral",
    description: "Test scene",
    palette: {},
    background: { type: "gradient", top: "#a0c0e0", bottom: "#c0b0a0" },
    lights: [
      { type: "ambient", color: "#ffffff", intensity: 0.5 },
      { type: "hemisphere", color: "#ffffff", ground_color: "#808080", intensity: 0.4 },
      { type: "directional", color: "#fff0e0", intensity: 1.2, direction: [1, -1, -1] },
      { type: "point", color: "#ffffff", intensity: 2, position: [0, 1, -1], range: 5 },
    ],
    key_light: { direction: [-0.5, 0.5, 0.7], color_temperature_k: 5600 },
    objects: [
      {
        id: "wall",
        type: "box",
        position: [0, 0.5, -2],
        rotation_deg: [10, 20, 30],
        size: [4, 3, 0.1],
        material: { color: "#7a8b9c", lit: false },
      },
      {
        id: "shelf",
        type: "group",
        position: [1, 0, -1],
        material: { color: "#d0c0b0", roughness: 0.5 },
        children: [
          { id: "post", type: "cylinder", position: [0, 0.5, 0], radius: 0.05, height: 1 },
          { id: "ball", type: "sphere", position: [0, 1.1, 0], radius: 0.1, material: { color: "#ff8000", emissive: "#ff0000", emissive_intensity: 0.5 } },
        ],
      },
      {
        id: "statue",
        type: "gltf",
        src: null,
        position: [-1, 0, -1.5],
        target_height_m: 1.2,
        fallback: { id: "statue-fallback", type: "box", position: [0, 0.6, 0], size: [0.3, 1.2, 0.3] },
      },
      { id: "floor", type: "plane", position: [0, -1, -1], rotation_deg: [-90, 0, 0], size: [4, 4] },
    ],
  };
}

describe("buildScene", () => {
  it("builds primitives, groups, fallbacks, lights and the background", async () => {
    const { object3d, warnings } = await buildScene(testScene(), "/scene-files/test/");
    expect(object3d).toBeInstanceOf(THREE.Scene);
    // gltf with src null: fallback shown, one warning
    expect(warnings.length).toBe(1);
    const statue = object3d.getObjectByName("statue")!;
    expect(statue.userData.fallback).toBe(true);
    const fb = object3d.getObjectByName("statue-fallback") as THREE.Mesh;
    expect(fb.parent).toBe(statue);
    expect(new THREE.Vector3().setFromMatrixPosition(fb.matrixWorld).toArray()).toEqual([-1, 0.6, -1.5]);

    // lit=false flat colour: MeshBasicMaterial whose sRGB value is exactly the hex
    const wall = object3d.getObjectByName("wall") as THREE.Mesh;
    const wm = wall.material as THREE.MeshBasicMaterial;
    expect(wm).toBeInstanceOf(THREE.MeshBasicMaterial);
    expect(wm.color.getHexString(THREE.SRGBColorSpace)).toBe("7a8b9c");
    expect((wall.geometry as THREE.BoxGeometry).parameters).toMatchObject({ width: 4, height: 3, depth: 0.1 });
    expect(wall.rotation.order).toBe("XYZ");
    expect(wall.rotation.x).toBeCloseTo((10 * Math.PI) / 180, 12);
    expect(wall.rotation.z).toBeCloseTo((30 * Math.PI) / 180, 12);

    // group material inherited, default roughness 0.9 only when not given
    const post = object3d.getObjectByName("post") as THREE.Mesh;
    const pm = post.material as THREE.MeshStandardMaterial;
    expect(pm).toBeInstanceOf(THREE.MeshStandardMaterial);
    expect(pm.roughness).toBe(0.5);
    expect(pm.color.getHexString(THREE.SRGBColorSpace)).toBe("d0c0b0");
    const ball = object3d.getObjectByName("ball") as THREE.Mesh;
    const bm = ball.material as THREE.MeshStandardMaterial;
    expect(bm.roughness).toBe(0.9);
    expect(bm.emissive.getHexString(THREE.SRGBColorSpace)).toBe("ff0000");
    expect(bm.emissiveIntensity).toBe(0.5);
    const floor = object3d.getObjectByName("floor") as THREE.Mesh;
    expect((floor.material as THREE.Material).side).toBe(THREE.DoubleSide);

    // lights
    const lights = object3d.children.filter((o) => (o as THREE.Light).isLight);
    expect(lights.length).toBe(4);
    const dir = lights.find((o) => o instanceof THREE.DirectionalLight) as THREE.DirectionalLight;
    // direction = where the light travels to: the source sits on the opposite side
    const d = new THREE.Vector3().subVectors(dir.target.position, dir.position).normalize();
    expect(d.x).toBeCloseTo(1 / Math.sqrt(3), 12);
    expect(d.y).toBeCloseTo(-1 / Math.sqrt(3), 12);

    // background: one sphere, tagged, excluded from the scene box
    const bg = object3d.getObjectByName("background") as THREE.Mesh;
    expect(bg.userData.background).toBe(true);
    const mat = bg.material as THREE.ShaderMaterial;
    expect(mat.uniforms.uTop.value.x).toBeCloseTo(0xa0 / 255, 12);
    expect(mat.uniforms.uBottom.value.z).toBeCloseTo(0xa0 / 255, 12);
    const box = sceneBox(object3d);
    // the background sphere (radius 1 at the origin before the first render) would not change these;
    // the tilted wall reaches lower than the floor
    expect(box.min.y).toBeLessThan(-1);
    expect(box.max.x).toBeLessThan(4);
    expect(box.min.z).toBeLessThan(-2);
    expect(box.max.z).toBeCloseTo(1, 6); // front edge of the 4 m floor centred at z = -1
  });

  it("noGltf shows fallbacks without warning", async () => {
    const { warnings, object3d } = await buildScene(testScene(), "/scene-files/test/", { noGltf: true });
    expect(warnings.length).toBe(0);
    expect(object3d.getObjectByName("statue-fallback")).toBeTruthy();
  });
});
