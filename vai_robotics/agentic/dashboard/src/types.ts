import type { Dispatch, SetStateAction } from 'react'
export type HistoryMode =
  'independent' | 'sampled_observations' | 'codex_thread' | 'explicit_replay' | 'tool_transcript'

export type ResearchPolicy = 'saycan' | 'inner-monologue' | 'code-as-policies'
export type Value = string | boolean | number
export type Settings = Record<string, Value>
export type Control = { label: string } & (
  | { kind: 'number'; default: number; min: number; max: number; step: number }
  | { kind: 'select'; default: string; choices: Record<string, string> }
  | { kind: 'boolean'; default: boolean }
  | { kind: 'text'; default: string; max: number }
)
export type Variant = { preset: string; settings: Settings }
export interface Configuration {
  id: string
  preset: string
  revision: number
  source_revision?: string | null
  reference: string
  reference_model: string
  differences: string
  source: string
  model: string
  label: string
  changes: Settings
  parameters: Settings
  baseline: Settings
  scoring?: 'rank' | 'logprobs'
}

export interface Preset {
  id: string
  label: string
  study: 'baseline' | 'astranomy' | 'apple' | ResearchPolicy
  policy: 'direct' | 'agentic' | 'amp1' | ResearchPolicy
  controls?: Record<string, Control>
  reference?: string
  reference_model?: string
  reference_seed?: number
  reference_task?: string
  differences?: string
  observation_mode?: string
  history_mode: HistoryMode
  api_history_mode: HistoryMode
  condition?: string
  calibration?: boolean
  perception?: boolean
  depth?: boolean
  wrist_cameras?: string[]
  geometry?: string
  effort: string
  description: string
  control_hz?: number
  image_size?: [number, number]
  horizon?: [number, number]
  python?: boolean
  native?: boolean
  harness?: string
  revision?: string
  system_sha256?: string
  task_revision?: string
  reference_turns?: number
  limits?: Limits
  max_turns?: number
  inputs: string[]
  source: string
}
interface Limits {
  steps: number | null
  turns: number
}
interface LocalKernel {
  sha256: string
  sdk_bridge_sha256?: string
  sensor_requests_per_cell: number | null
}
export interface Catalog {
  local_kernel?: LocalKernel
  real_budget_max: number
  presets: Preset[]
  droid_presets: Preset[]
  tabletop_presets: Preset[]
  arm_presets: Preset[]
  studies: { id: Preset['study']; label: string; description: string; source: string }[]
  sg2_limits: Limits
}
export type Action =
  | { left: number[]; right: number[]; seconds: number }
  | {
      kind: string
      hand?: string
      values?: number[]
      pick?: string
      place?: string | number[]
      targets?: Record<string, number[]>
      seconds?: number
    }
export interface Plan {
  message: string
  assessment?: string
  actions: Action[]
  preview?: { ticks: number; seconds: number }
  clamped_steps?: number[]
}
export interface ToolCall {
  failed?: boolean
  interrupted?: string
  output_images?: { image: string; view: string; caption: string; path: string }[]
  elapsed_s?: number
  events?: {
    name: string
    arguments?: unknown
    result?: unknown
    error?: string
    caption?: string
    capture?: number
    depth?: { source: string; valid_depth_fraction: number }
  }[]
  id?: string
  name: string
  arguments?: Record<string, unknown>
  result?: string
  summary?: string
}
export interface Turn {
  perception?: {
    step: number
    image: string
    seconds: number
    text: string
    pick_yx: number[]
    place_yx: number[]
  }[]
  schema?: unknown
  decision?: {
    selected: string | null
    scoring: string
    candidates: { option: string; language: number; affordance: number; score: number }[]
  }
  feedback?: { mode: string; success?: boolean; achieved?: string[] }
  image_views?: string[]
  tool_calls?: ToolCall[]
  host_results?: unknown[]
  tool?: string
  context?: { image_steps?: number[]; image_views?: string[]; [key: string]: unknown }
  raw?: { input?: string; output?: string; thread_id?: string; resumed?: boolean; format?: string }
  images?: string[]
  control_step?: number
  motion_start?: number
  motion_end?: number
  waypoints?: unknown[]
  cloth_metrics?: Record<string, unknown>
  model_s?: number
  plan?: Plan | null
  actual?:
    | (
        | { fingertips: Record<string, number[]>; held: string[] }
        | {
            step: number
            q: number[]
            ee_pos: number[]
            ee_quat: number[]
            success: boolean
            truncated: boolean
          }
      )[]
    | null
  proposal?: unknown
  rejected?: string
  rejected_message?: string
}
export type InstructionVariant = 'default' | 'vague' | 'specific'
interface Environment {
  scene: 'arm' | 'shirt' | 'robolab' | 'tabletop'
  task_title?: string
  mode: 'sim' | 'real'
  sg2_table?: {
    frame: 'sg2_control'
    top_mm: number
    clearance_mm: number
    limit_mm: number
    fingertip_clearance_mm?: number
    fingertip_limit_mm?: number
    base_z_mm: number
  } | null
  task?: string | null
  seed?: number | null
  variant?: InstructionVariant | null
  task_instruction?: string | null
  task_revision?: string | null
}
export interface Trial extends Environment {
  example?: boolean
  configuration?: Configuration
  task_default?: boolean | null
  seed_count?: number | null
  seed_start?: number | null
  camera_views?: string[] | null
  amp1_condition?: string | null
  amp1_turn1_sha256?: string | null
  amp1_timing?: {
    model_median_s: number | null
    captures: number
    capture_s: number
    warm_capture_median_s: number | null
    processing_s: number
    preview_s: number
    planning_s: number
    execution_s: number
  } | null
  local_kernel?: LocalKernel | null
  limits?: Limits
  stop_reason?: string
  persistent?: boolean
  history_mode?: HistoryMode
  benchmark_success?: boolean | null
  id: string
  group: string
  session: string
  model: string
  created: string
  controller?: string | null
  preset: string | null
  study?: string | null
  instruction: string
  inputs?: string[] | null
  repeat?: number
  number?: number
  total?: number
  status: string
  rating: 'success' | 'failure' | null
  skill_s?: number | null
  error?: string
  model_s: number
  video_status?: 'encoding' | 'ready' | 'failed'
  video_error?: string
  motion_s: number
  full_s: number
  elapsed_s?: number
  turns: Turn[]
  spans: { step: number; start: number; end: number; motion_start: number }[]
  assessment?: string
  prompt?: string
  schema?: unknown
  amp1?: unknown
  astranomy?: unknown
}
export interface Live {
  configuration?: Configuration
  operation?: 'bringup' | 'reset'
  pose_target?: 'bringup' | 'worker_shutdown'
  stage?: string
  stop_reason?: string
  camera_views?: string[]
  tool_revision?: number
  limits?: Limits
  task?: string | null
  preset?: string | null
  persistent?: boolean
  history_mode?: HistoryMode
  id?: string
  group?: string
  phase?: string
  model?: string
  number?: number
  total?: number
  turn?: number
  step?: number
  executed?: number
  instruction?: string
  actions?: Action[]
  replies?: {
    tool?: string
    preview?: Plan['preview']
    message: string
    count: number
    rejected?: string
    assessment?: string
    model_s: number
  }[]
}
export interface State extends Environment {
  session: string
  busy: boolean
  supports_policies: boolean
  live: Live
  preset: string | null
  models: string[]
  inputs: string[]
  manual_inputs?: string[]
  default_inputs: string[]
  input_options: Record<string, Record<string, string>>
  limits: Limits
  real_enabled: boolean
  camera: string
  has_frame: boolean
  count: number
  gallery_cursor: string
  media_revision: number
  encoding_count: number
  wrist_bounds_mm: Record<string, Record<string, [number | null, number | null]>> | null
  error: string
}
type Setter<T> = Dispatch<SetStateAction<T>>
export interface LabContext {
  s: State
  records: Trial[]
  catalog: Catalog
  presets: Record<string, Preset>
  go: (path: string) => void
  post: (path: string, body: Record<string, unknown>) => Promise<State | undefined>
  posting: boolean
  offline: boolean
  openReview: (id: string, turn?: number) => void
  models: string[]
  setModels: Setter<string[]>
  setups: string[]
  setSetups: Setter<string[]>
  drafts: Record<string, Settings>
  setDrafts: Setter<Record<string, Settings>>
  savedOrder: Variant[]
  setSavedOrder: Setter<Variant[]>
  variants: Variant[]
  setVariants: Setter<Variant[]>
  budgets: Record<string, string>
  setBudgets: Setter<Record<string, string>>
  policy: string
  setPolicy: Setter<string>
  wristCameras: string[] | undefined
  setWristCameras: Setter<string[] | undefined>
  extraTasks: string[]
  setExtraTasks: Setter<string[]>
  model: string
  setModel: Setter<string>
  instruction: string
  setInstruction: Setter<string>
  seedCount: number
  setSeedCount: Setter<number>
  repeats: number
  setRepeats: Setter<number>
  setDialog: Setter<string>
  group: string
  setGroup: Setter<string>
  picked: string[]
  setPicked: Setter<string[]>
  select: (id: string) => void
  error: string
  setError: Setter<string>
}
