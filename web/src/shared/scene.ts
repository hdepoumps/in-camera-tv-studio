// Builds a three.js scene from scenes/<id>/scene.json (ARCHITECTURE.md §1, §2, §6; format in scene-types.ts).
// Colour management: hex colours are read as encoded sRGB (THREE.Color stores them linear), output is sRGB with no
// tone mapping (render.ts), so a lit=false flat colour #rrggbb comes out exactly #rrggbb.
// Background: a large sphere centred on the eye whose colour is a function of the ray direction only, hence
// identical in the TV view and the camera view.
// Group children and gltf fallbacks are expressed in their parent's local frame and inherit its material.
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type {
  Background,
  GltfObject,
  Light,
  Material,
  PrimitiveObject,
  Scene,
  SceneObject,
  TextObject,
} from "./scene-types";
import { hexToRgb8 } from "./colors";
import { t } from "./i18n";

THREE.ColorManagement.enabled = true;

/** Default roughness (matte) when the material gives none. */
const DEFAULT_ROUGHNESS = 0.9;
/** Colour of an object without material (neutral light grey, never dark). */
const DEFAULT_COLOR = "#a8a8a8";
/** Font size (px) of text textures: the letter height in metres maps to this size. */
const TEXT_PX = 256;
const TEXT_MARGIN = 0.25; // fraction of the font size around the text
const TEXT_LINE_HEIGHT = 1.2;
const MAX_TEXT_TEXTURE_WIDTH = 8192;
const CYLINDER_SEGMENTS = 48;
const SPHERE_SEGMENTS: [number, number] = [64, 32];
const TEXTURE_ANISOTROPY = 8;

export interface BuildResult {
  object3d: THREE.Scene;
  /** human-readable warnings, already translated with t() to the current locale */
  warnings: string[];
}

/** Load and (briefly) check a scene file. */
export async function loadScene(url: string): Promise<Scene> {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`Scene not found (${res.status}): ${url}`);
  const raw = (await res.json()) as unknown;
  // Accept the scene itself or an envelope {scene: ...}.
  const scene = (raw && typeof raw === "object" && "scene" in raw && !("objects" in raw)
    ? (raw as { scene: unknown }).scene
    : raw) as Scene;
  if (!scene || typeof scene !== "object") throw new Error(`Invalid scene: ${url}`);
  if (scene.version !== 1) throw new Error(`Unsupported scene version: ${String(scene.version)}`);
  if (!Array.isArray(scene.objects)) throw new Error(`Scene without an object list: ${url}`);
  if (!scene.background) throw new Error(`Scene without a background: ${url}`);
  if (!Array.isArray(scene.lights)) scene.lights = [];
  return scene;
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

function resolveUrl(baseUrl: string, path: string): string {
  const root = typeof location !== "undefined" ? location.href : "http://localhost/";
  const base = new URL(baseUrl.endsWith("/") ? baseUrl : baseUrl + "/", root);
  return new URL(path, base).href;
}

/** THREE.Color from an encoded sRGB hex string (stored linear in the working colour space). */
export function srgbColor(hex: string): THREE.Color {
  return new THREE.Color().setStyle(hex.startsWith("#") ? hex : "#" + hex, THREE.SRGBColorSpace);
}

function applyTransform(o: THREE.Object3D, obj: { position: number[]; rotation_deg?: number[] }): void {
  o.position.set(obj.position[0], obj.position[1], obj.position[2]);
  const r = obj.rotation_deg ?? [0, 0, 0];
  o.rotation.set(
    THREE.MathUtils.degToRad(r[0]),
    THREE.MathUtils.degToRad(r[1]),
    THREE.MathUtils.degToRad(r[2]),
    "XYZ",
  );
}

async function loadTexture(url: string): Promise<THREE.Texture> {
  const tex = await new THREE.TextureLoader().loadAsync(url);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = TEXTURE_ANISOTROPY;
  return tex;
}

interface Context {
  baseUrl: string;
  noGltf: boolean;
  warnings: string[];
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

interface MaterialOptions {
  map?: THREE.Texture;
  alphaFromMap?: boolean;
  side?: THREE.Side;
  defaultColor?: string;
}

async function createMaterial(
  m: Material | undefined,
  ctx: Context,
  options: MaterialOptions = {},
): Promise<THREE.Material> {
  const color = m?.color ?? options.defaultColor ?? DEFAULT_COLOR;
  let map: THREE.Texture | null = options.map ?? null;
  if (!map && m?.texture) {
    try {
      map = await loadTexture(resolveUrl(ctx.baseUrl, m.texture));
    } catch {
      ctx.warnings.push(t("Texture not found: {path} (flat colour used)", { path: m.texture }));
    }
  }
  if (map && m?.repeat) {
    map.wrapS = THREE.RepeatWrapping;
    map.wrapT = THREE.RepeatWrapping;
    map.repeat.set(m.repeat[0], m.repeat[1]);
  }
  const opacity = m?.opacity ?? 1;
  const transparent = opacity < 1 || options.alphaFromMap === true;
  const common = {
    color: srgbColor(color),
    map,
    transparent,
    opacity,
    side: options.side ?? THREE.FrontSide,
    alphaTest: options.alphaFromMap ? 0.01 : 0,
  };
  if (m?.lit === false) return new THREE.MeshBasicMaterial(common);
  const mat = new THREE.MeshStandardMaterial({
    ...common,
    roughness: m?.roughness ?? DEFAULT_ROUGHNESS,
    metalness: m?.metalness ?? 0,
  });
  if (m?.emissive) {
    mat.emissive = srgbColor(m.emissive);
    mat.emissiveIntensity = m.emissive_intensity ?? 1;
  }
  return mat;
}

// ---------------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------------

async function createText(obj: TextObject, material: Material | undefined, ctx: Context): Promise<THREE.Mesh> {
  if (typeof document === "undefined") throw new Error("Text objects need a DOM (canvas)");
  const font = obj.font ?? "Georgia, serif";
  const weight = obj.weight ?? 400;
  const lines = obj.text.split("\n");
  const fontSpec = (size: number) => `${weight} ${size}px ${font}`;
  let px = TEXT_PX;
  try {
    await (document as Document & { fonts?: FontFaceSet }).fonts?.load(fontSpec(px), obj.text);
  } catch {
    /* system font */
  }
  const measure = document.createElement("canvas").getContext("2d")!;
  measure.font = fontSpec(px);
  let textWidth = Math.max(1, ...lines.map((l) => measure.measureText(l).width));
  // Shrink when the texture would exceed the maximum width.
  const factor = Math.min(1, MAX_TEXT_TEXTURE_WIDTH / (textWidth + 2 * TEXT_MARGIN * px));
  px = Math.max(8, Math.floor(px * factor));
  measure.font = fontSpec(px);
  textWidth = Math.max(1, ...lines.map((l) => measure.measureText(l).width));
  const lineHeight = px * TEXT_LINE_HEIGHT;
  const margin = px * TEXT_MARGIN;
  const W = Math.ceil(textWidth + 2 * margin);
  const H = Math.ceil(lineHeight * lines.length + 2 * margin);

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext("2d")!;
  if (obj.background) {
    g.fillStyle = obj.background;
    g.fillRect(0, 0, W, H);
  }
  g.font = fontSpec(px);
  g.fillStyle = obj.color;
  g.textAlign = "center";
  g.textBaseline = "middle";
  lines.forEach((l, i) => g.fillText(l, W / 2, margin + lineHeight * (i + 0.5)));

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = TEXTURE_ANISOTROPY;
  // letter_height (m) corresponds to the font size px: metres per texture pixel.
  const scale = obj.letter_height / px;
  const geo = new THREE.PlaneGeometry(W * scale, H * scale);
  // The colour comes from the texture: the material is white (neutral multiplier).
  const mat = await createMaterial(material ? { ...material, color: "#ffffff", texture: undefined } : undefined, ctx, {
    map: tex,
    alphaFromMap: !obj.background,
    side: THREE.DoubleSide,
    defaultColor: "#ffffff",
  });
  return new THREE.Mesh(geo, mat);
}

// ---------------------------------------------------------------------------
// Objects
// ---------------------------------------------------------------------------

function tagObject(o: THREE.Object3D, obj: { id: string; blur?: boolean }): void {
  o.name = obj.id;
  o.userData.objectId = obj.id;
  o.userData.blur = obj.blur ?? true;
}

async function createPrimitive(
  obj: PrimitiveObject,
  parentMaterial: Material | undefined,
  ctx: Context,
): Promise<THREE.Object3D> {
  const material = obj.material ?? parentMaterial;
  let o: THREE.Object3D;
  switch (obj.type) {
    case "box": {
      const [x, y, z] = obj.size;
      o = new THREE.Mesh(new THREE.BoxGeometry(x, y, z), await createMaterial(material, ctx));
      break;
    }
    case "plane": {
      const [x, y] = obj.size;
      o = new THREE.Mesh(new THREE.PlaneGeometry(x, y), await createMaterial(material, ctx, { side: THREE.DoubleSide }));
      break;
    }
    case "cylinder": {
      const geo = new THREE.CylinderGeometry(
        obj.radius_top ?? obj.radius,
        obj.radius,
        obj.height,
        obj.segments ?? CYLINDER_SEGMENTS,
      );
      o = new THREE.Mesh(geo, await createMaterial(material, ctx));
      break;
    }
    case "sphere": {
      o = new THREE.Mesh(new THREE.SphereGeometry(obj.radius, ...SPHERE_SEGMENTS), await createMaterial(material, ctx));
      break;
    }
    case "image": {
      let map: THREE.Texture | undefined;
      try {
        map = await loadTexture(resolveUrl(ctx.baseUrl, obj.src));
      } catch {
        ctx.warnings.push(t("Image not found: {path} (object {id})", { path: obj.src, id: obj.id }));
      }
      const mat = await createMaterial(material ? { ...material, texture: undefined } : undefined, ctx, {
        map,
        side: THREE.DoubleSide,
        defaultColor: map ? "#ffffff" : DEFAULT_COLOR,
        alphaFromMap: !!map,
      });
      // With an image, the material colour is a multiplier: white unless the scene gives a material.
      o = new THREE.Mesh(new THREE.PlaneGeometry(obj.size[0], obj.size[1]), mat);
      break;
    }
    case "text": {
      o = await createText(obj, material, ctx);
      break;
    }
    default: {
      const unknown = obj as { type: string; id: string };
      ctx.warnings.push(t("Unknown object type \"{type}\" (object {id})", { type: unknown.type, id: unknown.id }));
      o = new THREE.Group();
    }
  }
  applyTransform(o, obj);
  tagObject(o, obj);
  return o;
}

async function createFallback(
  obj: GltfObject,
  parentMaterial: Material | undefined,
  ctx: Context,
): Promise<THREE.Object3D[]> {
  const list = Array.isArray(obj.fallback) ? obj.fallback : obj.fallback ? [obj.fallback] : [];
  return Promise.all(list.map((s) => createPrimitive(s, obj.material ?? parentMaterial, ctx)));
}

async function createGltf(obj: GltfObject, parentMaterial: Material | undefined, ctx: Context): Promise<THREE.Object3D> {
  // The group carries position and rotation; the fallback is expressed relative to it.
  const group = new THREE.Group();
  applyTransform(group, obj);
  tagObject(group, obj);

  let model: THREE.Object3D | null = null;
  if (!ctx.noGltf) {
    if (obj.src) {
      try {
        const gltf = await new GLTFLoader().loadAsync(resolveUrl(ctx.baseUrl, obj.src));
        model = gltf.scene;
      } catch {
        ctx.warnings.push(
          t("Model missing or unreadable: {path} (object {id}): fallback shown", { path: obj.src, id: obj.id }),
        );
      }
    } else {
      ctx.warnings.push(t("Model not generated yet (object {id}): fallback shown", { id: obj.id }));
    }
  }

  if (model) {
    const s = obj.scale;
    if (typeof s === "number") model.scale.setScalar(s);
    else if (Array.isArray(s)) model.scale.set(s[0], s[1], s[2]);
    model.updateMatrixWorld(true);
    let box = new THREE.Box3().setFromObject(model);
    if (obj.target_height_m && !box.isEmpty()) {
      const height = box.max.y - box.min.y;
      if (height > 0) {
        model.scale.multiplyScalar(obj.target_height_m / height);
        model.updateMatrixWorld(true);
        box = new THREE.Box3().setFromObject(model);
      }
    }
    // The object position is the centre of the model's bounding box.
    if (!box.isEmpty()) model.position.sub(box.getCenter(new THREE.Vector3()));
    model.traverse((o) => {
      o.userData.blur = obj.blur ?? true;
    });
    group.add(model);
  } else {
    for (const f of await createFallback(obj, parentMaterial, ctx)) group.add(f);
    group.userData.fallback = true;
  }
  return group;
}

async function createObject(
  obj: SceneObject,
  parentMaterial: Material | undefined,
  ctx: Context,
): Promise<THREE.Object3D> {
  if (obj.type === "group") {
    const g = new THREE.Group();
    applyTransform(g, obj);
    tagObject(g, obj);
    const inherited = obj.material ?? parentMaterial;
    const children = await Promise.all((obj.children ?? []).map((c) => createObject(c, inherited, ctx)));
    for (const c of children) g.add(c);
    return g;
  }
  if (obj.type === "gltf") return createGltf(obj, parentMaterial, ctx);
  return createPrimitive(obj, parentMaterial, ctx);
}

// ---------------------------------------------------------------------------
// Lights
// ---------------------------------------------------------------------------

/** Distance of a directional light's position from its target (only the direction matters). */
const DIRECTIONAL_LIGHT_DISTANCE = 10;

function addLight(scene3d: THREE.Scene, l: Light, ctx: Context): void {
  const color = srgbColor(l.color);
  switch (l.type) {
    case "ambient":
      scene3d.add(new THREE.AmbientLight(color, l.intensity));
      break;
    case "hemisphere":
      scene3d.add(new THREE.HemisphereLight(color, srgbColor(l.ground_color ?? l.color), l.intensity));
      break;
    case "directional": {
      const light = new THREE.DirectionalLight(color, l.intensity);
      // direction = where the light travels TOWARDS: the source is on the opposite side.
      const d = new THREE.Vector3(...(l.direction ?? [0, -1, 0])).normalize();
      light.position.copy(d.multiplyScalar(-DIRECTIONAL_LIGHT_DISTANCE));
      light.target.position.set(0, 0, 0);
      scene3d.add(light);
      scene3d.add(light.target);
      break;
    }
    case "point": {
      const light = new THREE.PointLight(color, l.intensity, l.range ?? 0, 2);
      const p = l.position ?? [0, 0, 0];
      light.position.set(p[0], p[1], p[2]);
      scene3d.add(light);
      break;
    }
    default:
      ctx.warnings.push(t("Unknown light type: {type}", { type: (l as { type: string }).type }));
  }
}

// ---------------------------------------------------------------------------
// Background (ARCHITECTURE.md §1): s = clamp((elevation_deg + 30) / 60, 0, 1), elevation = asin(d_y) of the ray from
// the eye (TV frame), colour = mix(bottom, top, s) in ENCODED sRGB, then converted to the output.
// Reference implementation: gradientColor() in colors.ts.
// ---------------------------------------------------------------------------

const BACKGROUND_VERTEX = /* glsl */ `
varying vec3 vWorld;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  vec4 p = projectionMatrix * viewMatrix * w;
  gl_Position = p.xyww; // always on the far plane: behind every object
}
`;

const BACKGROUND_FRAGMENT = /* glsl */ `
uniform vec3 uBottom;  // encoded sRGB 0..1
uniform vec3 uTop;     // encoded sRGB 0..1
uniform bool uDirectSrgb; // direct output to an sRGB canvas: the encoded value is written as is
varying vec3 vWorld;
vec3 srgbDecode(vec3 c) {
  return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, vec3(lessThanEqual(c, vec3(0.04045))));
}
void main() {
  // The interpolated world position lies on the pixel ray: exact ray direction from the eye.
  vec3 d = normalize(vWorld - cameraPosition);
  float elevation = degrees(asin(clamp(d.y, -1.0, 1.0)));
  float s = clamp((elevation + 30.0) / 60.0, 0.0, 1.0);
  vec3 c = mix(uBottom, uTop, s);
  if (uDirectSrgb) {
    // Avoids three's approximate linear -> sRGB round trip (exponent 0.41666): direct 8-bit rounding.
    gl_FragColor = vec4(c, 1.0);
  } else {
    gl_FragColor = vec4(srgbDecode(c), 1.0);
    #include <colorspace_fragment>
  }
}
`;

function srgbVector(hex: string): THREE.Vector3 {
  const [r, g, b] = hexToRgb8(hex);
  return new THREE.Vector3(r / 255, g / 255, b / 255);
}

/** Background sphere re-centred on the eye at each render. Tagged userData.background = true (skipped by the depth pass). */
export function createBackground(bg: Background): THREE.Mesh {
  const top = bg.top;
  const bottom = bg.type === "gradient" ? (bg.bottom ?? bg.top) : bg.top;
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uBottom: { value: srgbVector(bottom) },
      uTop: { value: srgbVector(top) },
      uDirectSrgb: { value: false },
    },
    vertexShader: BACKGROUND_VERTEX,
    fragmentShader: BACKGROUND_FRAGMENT,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: true,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, ...SPHERE_SEGMENTS), mat);
  mesh.name = "background";
  mesh.userData.background = true;
  mesh.frustumCulled = false;
  mesh.renderOrder = -1;
  mesh.onBeforeRender = (renderer, _scene, camera) => {
    mat.uniforms.uDirectSrgb.value =
      renderer.getRenderTarget() === null && renderer.outputColorSpace === THREE.SRGBColorSpace;
    mat.uniformsNeedUpdate = true;
    // Follow the eye: the eye -> fragment ray gives exactly the viewing direction.
    mesh.position.setFromMatrixPosition(camera.matrixWorld);
    mesh.updateMatrixWorld(true);
  };
  return mesh;
}

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------

/**
 * Build the three.js scene. The promise resolves only once every texture, image and model is loaded (or replaced).
 * opts.noGltf: do not try to load models (fallbacks directly, no warning).
 */
export async function buildScene(
  scene: Scene,
  baseUrl: string,
  opts?: { noGltf?: boolean },
): Promise<{ object3d: THREE.Scene; warnings: string[] }> {
  const ctx: Context = { baseUrl, noGltf: opts?.noGltf === true, warnings: [] };
  const scene3d = new THREE.Scene();
  scene3d.name = scene.id;
  scene3d.userData.scene = scene;

  scene3d.add(createBackground(scene.background));
  for (const l of scene.lights ?? []) addLight(scene3d, l, ctx);
  const objects = await Promise.all(scene.objects.map((o) => createObject(o, undefined, ctx)));
  for (const o of objects) scene3d.add(o);
  scene3d.updateMatrixWorld(true);
  return { object3d: scene3d, warnings: ctx.warnings };
}

/** Bounding box of the scene objects (background and lights excluded). */
export function sceneBox(scene3d: THREE.Object3D): THREE.Box3 {
  const box = new THREE.Box3();
  scene3d.updateMatrixWorld(true);
  scene3d.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh && !m.userData.background) box.expandByObject(m);
  });
  return box;
}

/** Release the geometries, materials and textures of a built scene. */
export function disposeScene(scene3d: THREE.Object3D): void {
  scene3d.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    m.geometry?.dispose();
    const mats = Array.isArray(m.material) ? m.material : [m.material];
    for (const mat of mats) {
      if (!mat) continue;
      for (const v of Object.values(mat)) if (v instanceof THREE.Texture) v.dispose();
      mat.dispose();
    }
  });
}
