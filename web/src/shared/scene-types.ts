// Scene format (scenes/<id>/scene.json). Reference: scenes/FORMAT.md.
// TV frame: metres, origin at the centre of the active area, X right, Y up, Z towards the camera.
// The backdrop is behind the panel (Z < 0). Colours are encoded sRGB hex "#rrggbb".

export type Vec3 = [number, number, number];

export interface Material {
  color: string; // sRGB hex
  /** false = colour shown as is ("baked" flat colour), true = lit by the scene lights */
  lit?: boolean; // default true
  roughness?: number; // 0..1, default 0.9 (matte)
  metalness?: number; // 0..1, default 0
  emissive?: string; // hex, self-illumination (lamps, windows)
  emissive_intensity?: number; // default 1
  texture?: string; // path relative to the scene folder (sRGB image)
  repeat?: [number, number];
  opacity?: number; // 0..1
}

interface ObjectBase {
  id: string;
  name?: string;
  position: Vec3; // object centre
  rotation_deg?: Vec3; // Euler XYZ in degrees
  material?: Material;
  /** depth of field: false = always sharp (rare, e.g. test reference) */
  blur?: boolean;
}

export interface BoxObject extends ObjectBase {
  type: "box";
  size: Vec3; // width (X), height (Y), depth (Z)
}
export interface PlaneObject extends ObjectBase {
  type: "plane";
  size: [number, number]; // width, height; normal +Z before rotation
}
export interface CylinderObject extends ObjectBase {
  type: "cylinder";
  radius: number;
  radius_top?: number; // truncated cone
  height: number; // Y axis
  segments?: number;
}
export interface SphereObject extends ObjectBase {
  type: "sphere";
  radius: number;
}
export interface ImageObject extends ObjectBase {
  type: "image";
  src: string; // path relative to the scene folder
  size: [number, number];
}
export interface TextObject extends ObjectBase {
  type: "text";
  text: string;
  letter_height: number; // metres
  font?: string; // CSS family, default "Georgia, serif"
  weight?: number;
  color: string;
  background?: string; // hex or absent (transparent)
}
export interface GltfObject extends ObjectBase {
  type: "gltf";
  src: string | null; // .glb model (Pixal3D) relative to the scene folder; null until it exists
  scale?: number | Vec3;
  /** wanted height in metres: the model is rescaled to reach it (takes precedence over scale) */
  target_height_m?: number;
  /** shown while src is null or missing */
  fallback: PrimitiveObject | PrimitiveObject[];
  pixal3d?: { brief: string; faces?: number; texture?: number; resolution?: number };
}
export interface GroupObject extends ObjectBase {
  type: "group";
  children: SceneObject[];
}

export type PrimitiveObject = BoxObject | PlaneObject | CylinderObject | SphereObject | ImageObject | TextObject;
export type SceneObject = PrimitiveObject | GltfObject | GroupObject;

export interface Light {
  type: "ambient" | "hemisphere" | "directional" | "point";
  color: string;
  intensity: number;
  ground_color?: string; // hemisphere
  direction?: Vec3; // directional: direction the light travels TOWARDS
  position?: Vec3; // point
  range?: number;
}

export interface Background {
  type: "color" | "gradient";
  top: string;
  bottom?: string;
}

export interface BlenderSection {
  blend: string; // .blend file relative to the scene folder (built by `build`)
  build?: string; // script run inside Blender (blender/ on sys.path) that recreates the .blend
  loop_frames: number; // seamless loop length (1 = static)
  fps: number;
  relight: {
    key_light: string; // name of the key light object in the .blend
    world: boolean; // world (ambient) intensity/colour adjustable
    azimuth_range_deg?: [number, number]; // allowed key-light azimuth (0 = towards the camera, + towards +X)
    elevation_range_deg?: [number, number];
    color_temperature_range_k?: [number, number];
    intensity_range?: [number, number]; // multiplier range of the key / world light (default [0.5, 2.0])
  };
  /** camera-view preview rendered by Blender at the assumed pose of setup_assumptions (full camera frame, any
   * resolution with the same framing; the gallery draws its overlays on it) */
  preview?: string;
  status?: "blockout" | "draft" | "final";
  /** test-only inline objects read by the Blender engine (a scene without .blend or build renders an empty scene
   * with them): emissive spheres, emissive planes, world colour */
  test_points?: { position_tv: Vec3; radius: number; color?: string; strength?: number }[];
  test_planes?: { center_tv: Vec3; size: [number, number]; color?: string; strength?: number }[];
  world?: { color: string; strength: number };
}

export interface Scene {
  version: 1;
  id: string;
  name: string; // English
  brand: "cartes" | "fanfa" | "neutral";
  description: string; // English
  /** UI translations of name/description, e.g. {"fr": {"name": "...", "description": "..."}} */
  translations?: Record<string, { name?: string; description?: string }>;
  palette: Record<string, string>;
  background: Background;
  lights: Light[];
  /** where the backdrop's key light comes FROM (TV frame, unit vector towards the source): places the ring light */
  key_light: { direction: Vec3; color_temperature_k: number; description?: string };
  objects: SceneObject[];
  /** automatically checked constraints */
  constraints?: { min_lstar?: number };
  /** realistic version rendered by Blender (ARCHITECTURE.md §11-12); the fields above stay the gallery mockup */
  blender?: BlenderSection;
  notes?: string[];
}
