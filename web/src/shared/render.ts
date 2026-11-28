// Offscreen render of a view (TV or camera): exact 8-bit sRGB colour + OpenCV camera z depth (ARCHITECTURE.md §1, §2).
//
// Colour: three 0.170 applies the sRGB output transfer only when rendering to the canvas; a WebGLRenderTarget receives
// LINEAR values (WebGLPrograms: outputColorSpace = LinearSRGBColorSpace for any non-XR render target). So the colour
// pass renders to the renderer's own canvas (outputColorSpace = SRGBColorSpace, NoToneMapping, pixel ratio 1) and
// reads it back with gl.readPixels right after the render.
// Depth: second pass; every mesh gets a ShaderMaterial writing (R·X_world + t).z into a FloatType target
// (EXT_color_buffer_float). Pixels not covered (background) = infiniteDepth.
import * as THREE from "three";

/** Rows read back at once from the float target (bounds the temporary buffer). */
const ROWS_PER_BAND = 256;
/** Alpha threshold under which a transparent fragment does not write depth. */
const TRANSPARENT_DEPTH_ALPHA = 0.5;

export interface RenderOptions {
  depth?: boolean;
  /** real camera pose (X_cam = R·X + t): depth is the OpenCV camera z; default: derived from the three camera */
  R?: number[][];
  t?: number[];
  /** value given to the background (render.infinite_depth_m from the config); required when depth is requested */
  infiniteDepth?: number;
}

export interface RenderResult {
  /** 8-bit sRGB RGBA, rows from top to bottom */
  color: Uint8ClampedArray;
  /** OpenCV camera z in metres, rows from top to bottom; background = infiniteDepth */
  depth?: Float32Array;
}

/** Output settings shared by direct and offscreen rendering. */
export function configureOutput(renderer: THREE.WebGLRenderer): void {
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.NoToneMapping;
}

/** Offscreen renderer dedicated to renders (canvas not attached to the document). */
export function createOffscreenRenderer(width: number, height: number): THREE.WebGLRenderer {
  const canvas = document.createElement("canvas");
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    preserveDrawingBuffer: true,
    powerPreference: "high-performance",
  });
  configureOutput(renderer);
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  return renderer;
}

// ---------------------------------------------------------------------------
// Depth pass
// ---------------------------------------------------------------------------

const DEPTH_VERTEX = /* glsl */ `
uniform mat3 uUvTransform;
varying vec3 vWorld;
varying vec2 vUv;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  vUv = (uUvTransform * vec3(uv, 1.0)).xy;
  gl_Position = projectionMatrix * viewMatrix * w;
}
`;

const DEPTH_FRAGMENT = /* glsl */ `
uniform vec3 uRz;     // third row of R
uniform float uTz;    // third component of t
uniform sampler2D uMap;
uniform bool uUseMap;
uniform float uOpacity;
uniform float uAlphaThreshold;
varying vec3 vWorld;
varying vec2 vUv;
void main() {
  float a = uOpacity;
  if (uUseMap) a *= texture2D(uMap, vUv).a;
  if (a < uAlphaThreshold) discard;
  gl_FragColor = vec4(dot(uRz, vWorld) + uTz, 0.0, 0.0, 1.0);
}
`;

type MaterialWithMap = THREE.Material & { map?: THREE.Texture | null; opacity: number; alphaTest: number };

function depthMaterial(source: THREE.Material, uRz: THREE.Vector3, uTz: { value: number }): THREE.ShaderMaterial {
  const o = source as MaterialWithMap;
  const map = o.map ?? null;
  if (map) map.updateMatrix();
  const threshold = o.transparent ? TRANSPARENT_DEPTH_ALPHA : o.alphaTest || 0;
  return new THREE.ShaderMaterial({
    uniforms: {
      uRz: { value: uRz },
      uTz: uTz,
      uMap: { value: map },
      uUseMap: { value: !!map && threshold > 0 },
      uOpacity: { value: o.transparent ? o.opacity : 1 },
      uAlphaThreshold: { value: threshold },
      uUvTransform: { value: map ? map.matrix.clone() : new THREE.Matrix3() },
    },
    vertexShader: DEPTH_VERTEX,
    fragmentShader: DEPTH_FRAGMENT,
    side: source.side,
    blending: THREE.NoBlending,
    transparent: false,
    depthWrite: true,
    depthTest: true,
  });
}

/** Third row of R and third component of t; otherwise derived from the three camera (OpenCV z = -view z). */
function zRow(camera3d: THREE.Camera, R?: number[][], t?: number[]): [THREE.Vector3, number] {
  if (R && t) return [new THREE.Vector3(R[2][0], R[2][1], R[2][2]), t[2]];
  camera3d.updateMatrixWorld();
  const e = camera3d.matrixWorldInverse.elements; // column-major
  return [new THREE.Vector3(-e[2], -e[6], -e[10]), -e[14]];
}

function renderDepth(
  renderer: THREE.WebGLRenderer,
  scene3d: THREE.Scene,
  camera3d: THREE.Camera,
  width: number,
  height: number,
  opts: RenderOptions,
): Float32Array {
  if (opts.infiniteDepth === undefined) throw new Error("infiniteDepth is required for the depth pass");
  if (!renderer.extensions.has("EXT_color_buffer_float")) {
    throw new Error("Depth render impossible: EXT_color_buffer_float missing (float render target not supported)");
  }
  const [uRzValue, uTzValue] = zRow(camera3d, opts.R, opts.t);
  const uTz = { value: uTzValue };

  // Material replacement; background and non-mesh drawables hidden.
  const replaced: { m: THREE.Mesh; mat: THREE.Material | THREE.Material[] }[] = [];
  const hidden: THREE.Object3D[] = [];
  const cache = new Map<THREE.Material, THREE.ShaderMaterial>();
  const toDepth = (mat: THREE.Material) => {
    let p = cache.get(mat);
    if (!p) {
      p = depthMaterial(mat, uRzValue, uTz);
      cache.set(mat, p);
    }
    return p;
  };
  scene3d.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh) {
      if (m.userData.background) {
        if (m.visible) {
          hidden.push(m);
          m.visible = false;
        }
        return;
      }
      replaced.push({ m, mat: m.material });
      m.material = Array.isArray(m.material) ? m.material.map(toDepth) : toDepth(m.material);
    } else if ((o as THREE.Line).isLine || (o as THREE.Points).isPoints || (o as THREE.Sprite).isSprite) {
      if (o.visible) {
        hidden.push(o);
        o.visible = false;
      }
    }
  });
  const sceneBackground = scene3d.background;
  scene3d.background = null;

  const target = new THREE.WebGLRenderTarget(width, height, {
    type: THREE.FloatType,
    format: THREE.RGBAFormat,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    generateMipmaps: false,
    depthBuffer: true,
  });
  const clearColor = renderer.getClearColor(new THREE.Color());
  const clearAlpha = renderer.getClearAlpha();
  const out = new Float32Array(width * height);
  try {
    renderer.setRenderTarget(target);
    renderer.setClearColor(0x000000, 0); // alpha 0 = pixel not covered
    renderer.clear(true, true, true);
    renderer.render(scene3d, camera3d);
    const band = new Float32Array(width * ROWS_PER_BAND * 4);
    const infinite = opts.infiniteDepth;
    for (let y0 = 0; y0 < height; y0 += ROWS_PER_BAND) {
      const n = Math.min(ROWS_PER_BAND, height - y0);
      renderer.readRenderTargetPixels(target, 0, y0, width, n, band);
      for (let j = 0; j < n; j++) {
        const glRow = y0 + j; // 0 = bottom of the image
        const topRow = height - 1 - glRow;
        const src = j * width * 4;
        const dst = topRow * width;
        for (let i = 0; i < width; i++) {
          const k = src + i * 4;
          out[dst + i] = band[k + 3] > 0.5 ? band[k] : infinite;
        }
      }
    }
  } finally {
    renderer.setRenderTarget(null);
    renderer.setClearColor(clearColor, clearAlpha);
    target.dispose();
    for (const { m, mat } of replaced) m.material = mat;
    for (const o of hidden) o.visible = true;
    for (const p of cache.values()) p.dispose();
    scene3d.background = sceneBackground;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Colour pass
// ---------------------------------------------------------------------------

function renderColor(
  renderer: THREE.WebGLRenderer,
  scene3d: THREE.Scene,
  camera3d: THREE.Camera,
  width: number,
  height: number,
): Uint8ClampedArray {
  configureOutput(renderer);
  renderer.setPixelRatio(1);
  const size = renderer.getSize(new THREE.Vector2());
  if (size.x !== width || size.y !== height) renderer.setSize(width, height, false);
  const gl = renderer.getContext();
  if (gl.drawingBufferWidth !== width || gl.drawingBufferHeight !== height) {
    throw new Error(
      `Render canvas limited to ${gl.drawingBufferWidth}x${gl.drawingBufferHeight} (requested ${width}x${height})`,
    );
  }
  renderer.setRenderTarget(null);
  renderer.render(scene3d, camera3d);
  const raw = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, raw);
  // Vertical flip (WebGL: first row = bottom) and opaque alpha.
  const out = new Uint8ClampedArray(width * height * 4);
  const stride = width * 4;
  for (let y = 0; y < height; y++) {
    out.set(raw.subarray((height - 1 - y) * stride, (height - y) * stride), y * stride);
  }
  for (let i = 3; i < out.length; i += 4) out[i] = 255;
  return out;
}

/**
 * Render a view offscreen. Colour is 8-bit sRGB (rows top to bottom); with opts.depth, depth is the OpenCV camera z
 * (R·X + t)_z in metres, background = opts.infiniteDepth.
 */
export function renderView(
  renderer: THREE.WebGLRenderer,
  scene3d: THREE.Scene,
  camera3d: THREE.Camera,
  width: number,
  height: number,
  opts?: RenderOptions,
): RenderResult {
  const color = renderColor(renderer, scene3d, camera3d, width, height);
  if (!opts?.depth) return { color };
  const depth = renderDepth(renderer, scene3d, camera3d, width, height, opts);
  return { color, depth };
}

/** Encode an 8-bit RGBA image (rows top to bottom) as PNG (no colour conversion: values written as is). */
export async function encodePng(rgba: Uint8ClampedArray, width: number, height: number): Promise<Blob> {
  const data = new ImageData(new Uint8ClampedArray(rgba), width, height);
  if (typeof OffscreenCanvas !== "undefined") {
    const c = new OffscreenCanvas(width, height);
    const g = c.getContext("2d", { colorSpace: "srgb" }) as OffscreenCanvasRenderingContext2D | null;
    if (!g) throw new Error("2D context unavailable for PNG encoding");
    g.putImageData(data, 0, 0);
    return c.convertToBlob({ type: "image/png" });
  }
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const g = c.getContext("2d", { colorSpace: "srgb" });
  if (!g) throw new Error("2D context unavailable for PNG encoding");
  g.putImageData(data, 0, 0);
  return new Promise((resolve, reject) =>
    c.toBlob((b) => (b ? resolve(b) : reject(new Error("PNG encoding failed"))), "image/png"),
  );
}

/** Float32 depth as little-endian bytes (protocol: POST /api/render/{job_id}, field "depth"). */
export function depthToLittleEndian(depth: Float32Array): ArrayBuffer {
  const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  if (littleEndian) return depth.buffer.slice(depth.byteOffset, depth.byteOffset + depth.byteLength) as ArrayBuffer;
  const dv = new DataView(new ArrayBuffer(depth.length * 4));
  for (let i = 0; i < depth.length; i++) dv.setFloat32(i * 4, depth[i], true);
  return dv.buffer;
}
