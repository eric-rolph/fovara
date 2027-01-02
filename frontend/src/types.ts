export interface HardwareInfo {
  mode?: "local" | "edge-webgpu";
  device: string;
  gpu_name: string;
  cuda_version: string | null;
  torch_version: string;
  vram_total_mb: number;
  vram_free_mb: number;
  vram_used_mb: number;
  supports_bf16: boolean;
  supports_fp16: boolean;
  platform_name: string;
  python_version: string;
  models_dir: string;
  outputs_dir: string;
  disk_free_gb?: number;
  available_devices?: { id: string; label: string }[];
  heif_available: boolean;
  raw_available?: boolean;
  kandinsky_available: boolean;
}

export interface ModelInfo {
  id: string;
  name: string;
  category: string;
  backend: string;
  scale: number;
  arch: string;
  description: string;
  best_for: string;
  license: string;
  supports_denoise_blend: boolean;
  companion_id: string | null;
  hidden_in_picker: boolean;
  min_vram_gb: number;
  tags: string[];
  installed: boolean;
  size_bytes: number;
  size_mb: number;
  is_custom: boolean;
  package_installed?: boolean;
  weights_cached?: boolean;
  sha256_pinned?: boolean;
  requires_terms_acceptance?: boolean;
  terms_notice?: string;
}

export interface SampleShowcase {
  after_url: string;
  heatmap_url: string;
  output_size: [number, number];
  total_ms: number;
  sharpness_gain_pct: number;
  model_id: string;
  method_en: string;
  method_zh: string;
}

export interface ImageRecord {
  id: string;
  name: string;
  url?: string;
  thumb_url?: string;
  width: number;
  height: number;
  has_alpha: boolean;
  bit_depth: number;
  original_format: string;
  is_sample: boolean;
  size_bytes: number;
  showcase?: SampleShowcase;
}

export interface FaceDetection {
  index: number;
  bbox: [number, number, number, number];
  score: number;
  detector: string;
}

export interface ImageDiagnostics {
  width: number;
  height: number;
  megapixels: number;
  jpeg_blockiness: number;
  noise_sigma: number;
  sharpness_score: number;
  is_grayscale: boolean;
  has_alpha: boolean;
  content_type: "photo" | "web_photo" | "art_anime" | "text_ui" | "scanned_vintage";
  faces: FaceDetection[];
  scratch_score: number;
  color_cast?: "neutral" | "warm" | "cool" | "magenta" | "green";
  haze_score?: number;
  dynamic_range?: number;
  auto_tone_recipe?: Record<string, number>;
  blur_profile?: {
    blur_type: "sharp" | "defocus" | "motion";
    defocus_radius: number;
    motion_angle_deg: number;
    motion_length_px: number;
    anisotropy: number;
    confidence: number;
  };
  recommended_pipeline: Partial<PipelineOptions>;
  reasons: string[];
}

export interface CropRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface PipelineOptions {
  model_id: string;
  scale_factor: number;
  target_width: number | null;
  target_height: number | null;
  dejpeg: boolean;
  use_fbcnn: boolean;
  fbcnn_quality: number;
  denoise_strength: number;
  scunet_denoise: boolean;
  face_restore: boolean;
  face_strength: number;
  enabled_face_indices: number[] | null;
  inpaint_auto: boolean;
  scratch_sensitivity: number;
  colorize: boolean;
  colorize_vibrance: number;
  creativity: number;
  crop: CropRect | null;
  rotate_deg: number;
  straighten_deg: number;
  flip_h: boolean;
  flip_v: boolean;
  lens_distortion: number;
  perspective_v: number;
  color_lock: number;
  deblur_mode: "off" | "auto" | "auto_motion" | "defocus" | "motion" | "ai";
  deblur_radius: number;
  deblur_angle: number;
  deblur_iterations: number;
  sharpen_amount: number;
  sharpen_radius: number;
  micro_detail: number;
  clarity: number;
  edge_masking: number;
  halo_guard: number;
  luminance_only: boolean;
  ai_deblur: boolean;
  subject_mask_only: boolean;
  subject_feather: number;
  bg_mode: "keep" | "remove" | "blur" | "solid" | "depth_bokeh";
  bg_blur_radius: number;
  bg_color: string;
  depth_focus: number;
  depth_aperture: number;
  film_grain: number;
  temperature: number;
  tint: number;
  dehaze: number;
  defringe: number;
  denoise_luma: number;
  denoise_chroma: number;
  auto_tone: boolean;
  exposure: number;
  contrast: number;
  shadows: number;
  highlights: number;
  vibrance: number;
  split_shadow_hue: number;
  split_shadow_sat: number;
  split_highlight_hue: number;
  split_highlight_sat: number;
  vignette: number;
  tone_curve: [number, number][] | null;
  tone_curve_r: [number, number][] | null;
  tone_curve_g: [number, number][] | null;
  tone_curve_b: [number, number][] | null;
  wheel_lift: [number, number, number];
  wheel_gamma: [number, number, number];
  wheel_gain: [number, number, number];
  local_masks: LocalMask[];
  halation: number;
  bloom: number;
  lut3d: CubeLutData | null;
  lut_strength: number;
  hsl_adjust: number[] | null;
  color_match_profile: ColorMatchProfile | null;
  color_match_strength: number;
  freq_skin_smooth: number;
  freq_texture_guard: number;
  relight_strength: number;
  relight_x: number;
  relight_y: number;
  relight_warmth: number;
  relight_mode: "studio" | "iclight";
  cutout_model: "fast" | "pro";
  portrait_teeth_whiten: number;
  portrait_eye_pop: number;
  portrait_undereye_lift: number;
  portrait_shine_matte: number;
  bypass_stages: string[];
}

export interface EnhanceMetrics {
  sharpness_before: number;
  sharpness_after: number;
  sharpness_gain_pct: number;
  mean_abs_diff: number;
  faces_restored: number;
  resolved_model_id?: string;
}

export interface EnhanceResult {
  image_id: string;
  input_size: [number, number];
  output_size: [number, number];
  total_ms: number;
  stage_timings_ms: Record<string, number>;
  metrics: EnhanceMetrics;
  notes: string[];
  result_url: string;
  baseline_url: string;
  heatmap_url: string;
}

export interface ArenaEntry {
  model_id: string;
  name: string;
  total_ms?: number;
  output_size?: [number, number];
  metrics?: EnhanceMetrics;
  image_url?: string;
  error?: string;
}

export interface ArenaResult {
  entries: ArenaEntry[];
  baseline_url: string;
  input_size: [number, number];
}

export interface JobRecord {
  id: string;
  kind: "enhance" | "arena" | "batch" | "download";
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  message: string;
  error: string | null;
  result: Record<string, unknown>;
  meta: Record<string, unknown>;
}

export interface Preset {
  name: string;
  builtin: boolean;
  description: string;
  options: Partial<PipelineOptions>;
}

export type ViewMode = "split" | "side_by_side" | "loupe" | "heatmap" | "enhanced" | "original";
export interface CubeLutData {
  name: string;
  size: number;
  data: number[];
}

export interface ColorMatchProfile {
  name: string;
  mean: [number, number, number];
  std: [number, number, number];
  cov?: number[]; // 9-float symmetric 3x3 CIE Lab covariance matrix for MKL transfer
}

export interface LocalMask {
  id: string;
  kind: "radial" | "linear";
  enabled: boolean;
  invert: boolean;
  x: number;
  y: number;
  rx: number;
  ry: number;
  angle: number;
  feather: number;
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  temperature: number;
  saturation: number;
}

export interface SamPromptPoint {
  x: number;
  y: number;
  label: 1 | 0;
}

export type ToolMode = "inspect" | "crop" | "paint_inpaint" | "paint_protect" | "eyedropper" | "refocus" | "local_mask";

export interface LookSnapshot {
  id: string;
  name: string;
  options: PipelineOptions;
}

export interface SessionImageItem {
  record: ImageRecord;
  edgeRecord?: ImageRecord;
  edgeResult?: EnhanceResult | null;
  edgeJobId?: string | null;
  savedOptions?: PipelineOptions;
  snapshots?: LookSnapshot[];
  diagnostics: ImageDiagnostics | null;
  result: EnhanceResult | null;
  jobId: string | null;
  status: "idle" | "running" | "done" | "error";
  error?: string;
}

export const DEFAULT_OPTIONS: PipelineOptions = {
  model_id: "auto",
  scale_factor: 4,
  target_width: null,
  target_height: null,
  dejpeg: false,
  use_fbcnn: false,
  fbcnn_quality: 0.5,
  denoise_strength: 0.25,
  scunet_denoise: false,
  face_restore: false,
  face_strength: 0.72,
  enabled_face_indices: null,
  inpaint_auto: false,
  scratch_sensitivity: 0.55,
  colorize: false,
  colorize_vibrance: 1.0,
  creativity: 4,
  crop: null,
  rotate_deg: 0,
  straighten_deg: 0,
  flip_h: false,
  flip_v: false,
  lens_distortion: 0.0,
  perspective_v: 0.0,
  color_lock: 0.4,
  deblur_mode: "off",
  deblur_radius: 1.4,
  deblur_angle: 0,
  deblur_iterations: 7,
  sharpen_amount: 0.12,
  sharpen_radius: 1.1,
  micro_detail: 0,
  clarity: 0,
  edge_masking: 0.015,
  halo_guard: 0.9,
  luminance_only: true,
  ai_deblur: false,
  subject_mask_only: false,
  subject_feather: 8,
  bg_mode: "keep",
  bg_blur_radius: 14,
  bg_color: "#ffffff",
  depth_focus: 0.75,
  depth_aperture: 0.55,
  film_grain: 0.0,
  temperature: 0.0,
  tint: 0.0,
  dehaze: 0.0,
  defringe: 0.0,
  denoise_luma: 0.0,
  denoise_chroma: 0.0,
  auto_tone: false,
  exposure: 0.0,
  contrast: 0.0,
  shadows: 0.0,
  highlights: 0.0,
  vibrance: 0.0,
  split_shadow_hue: 215,
  split_shadow_sat: 0.0,
  split_highlight_hue: 38,
  split_highlight_sat: 0.0,
  vignette: 0.0,
  tone_curve: null,
  tone_curve_r: null,
  tone_curve_g: null,
  tone_curve_b: null,
  wheel_lift: [0, 0, 0],
  wheel_gamma: [0, 0, 0],
  wheel_gain: [0, 0, 0],
  local_masks: [],
  halation: 0.0,
  bloom: 0.0,
  lut3d: null,
  lut_strength: 0.0,
  hsl_adjust: null,
  color_match_profile: null,
  color_match_strength: 0.0,
  freq_skin_smooth: 0.0,
  freq_texture_guard: 0.0,
  relight_strength: 0.0,
  relight_x: 0.45,
  relight_y: -0.45,
  relight_warmth: 0.25,
  relight_mode: "studio",
  cutout_model: "fast",
  portrait_teeth_whiten: 0.0,
  portrait_eye_pop: 0.0,
  portrait_undereye_lift: 0.0,
  portrait_shine_matte: 0.0,
  bypass_stages: [],
};
