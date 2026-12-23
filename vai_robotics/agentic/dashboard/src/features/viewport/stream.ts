export interface SceneInfo {
  type: 'init'
  session: string
  mode: 'real' | 'sim'
  scene: 'arm' | 'shirt'
  hz: number
  joint_names: string[]
  faces: number[] | null
  table_z_m?: number
  uv: number[] | null
}
export interface Pose {
  type: 'pose'
  session: string
  seq: number
  t: number
  q: number[] | null
  vertices: number[] | null
}

// Interpolate the most recent measured poses only. Never predict future motion.
export class PoseBuffer {
  private end?: Pose
  private start?: Pose
  private received = 0
  private duration = 0
  readonly q: Float32Array
  readonly vertices: Float32Array
  constructor(readonly scene: SceneInfo) {
    this.q = new Float32Array(scene.joint_names.length)
    this.vertices = new Float32Array(((scene.uv?.length ?? 0) / 2) * 3)
  }
  push(pose: Pose, now: number) {
    if (pose.session !== this.scene.session || (this.end && pose.seq <= this.end.seq)) return false
    if (
      pose.q &&
      (pose.q.length !== this.q.length || (pose.vertices?.length ?? 0) !== this.vertices.length)
    )
      return false
    const previous = this.end
    const dt = previous ? (pose.t - previous.t) * 1000 : 0
    this.start = previous?.q && dt > 0 && dt < 250 ? previous : pose
    this.end = pose
    this.received = now
    this.duration = this.start === pose ? 0 : Math.min(dt, 100)
    return true
  }
  sample(now: number) {
    if (!this.start?.q || !this.end?.q) return false
    const t = this.duration ? Math.max(0, Math.min(1, (now - this.received) / this.duration)) : 1
    mix(this.q, this.start.q, this.end.q, t)
    if (this.start.vertices && this.end.vertices)
      mix(this.vertices, this.start.vertices, this.end.vertices, t)
    return t < 1
  }
}
function mix(out: Float32Array, a: number[], b: number[], t: number) {
  for (let i = 0; i < out.length; i++) out[i] = a[i] + t * (b[i] - a[i])
}

export function subscribe(onData: (message: SceneInfo | Pose) => void, disconnected: () => void) {
  let stopped = false
  let timer = 0
  let socket: WebSocket
  function connect() {
    const url = new URL('/api/joints', location.href)
    url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
    socket = new WebSocket(url)
    socket.onmessage = (event) => {
      if (!stopped) onData(JSON.parse(event.data))
    }
    socket.onclose = () => {
      if (stopped) return
      disconnected()
      timer = window.setTimeout(connect, 1500)
    }
  }
  connect()
  return () => {
    stopped = true
    clearTimeout(timer)
    socket.close()
  }
}
