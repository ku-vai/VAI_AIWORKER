import { loadRobot, robotFromBuffer } from './robot'
import { PoseBuffer, subscribe } from './stream'
import { disposeResources, studio } from './studio'
import { tabletop } from './tabletop'

export function mount(canvas: HTMLCanvasElement, status: (v: string) => void, fail: () => void) {
  let offline = false
  let raf = 0
  let lastPaint = 0
  let motion = false
  let state: PoseBuffer | undefined
  let table: ReturnType<typeof tabletop> = null
  let sceneName = ''
  const view = studio(canvas, draw)
  let robot: ReturnType<typeof robotFromBuffer> | undefined
  let stop: (() => void) | undefined
  function draw() {
    if (!offline && !raf) raf = requestAnimationFrame(render)
  }
  function render(now: number) {
    raf = 0
    if (now - lastPaint < 15) {
      draw()
      return
    }
    lastPaint = now
    const changed = motion
    if (motion && state && robot?.root.visible) {
      motion = state.sample(now)
      robot.move(state.q)
      table?.update(state.vertices)
      if (motion) draw()
    }
    view.render(changed)
  }
  function center() {
    view.center(sceneName === 'shirt')
    draw()
  }
  function clearPose(message: string) {
    if (robot) robot.root.visible = false
    if (table) table.group.visible = false
    motion = false
    status(message)
    draw()
  }
  function connect(buffer: ArrayBuffer) {
    if (offline) return
    const rig = robotFromBuffer(buffer)
    robot = rig
    rig.root.visible = false
    view.scene.add(rig.root)
    stop = subscribe(
      (message) => {
        if (message.type === 'init') {
          if (message.joint_names.join() !== rig.names.join()) {
            fail()
            return
          }
          if (table) {
            view.scene.remove(table.group)
            disposeResources(table.group)
          }
          state = new PoseBuffer(message)
          table = tabletop(message)
          if (table) view.scene.add(table.group)
          if (sceneName !== message.scene) {
            sceneName = message.scene
            center()
          }
          clearPose('관절 상태 수신 중…')
        } else if (state?.push(message, performance.now())) {
          if (!message.q) {
            clearPose('실물 관절 피드백 대기 중')
            return
          }
          if (!rig.root.visible) status('')
          rig.root.visible = true
          if (table) table.group.visible = true
          motion = true
          draw()
        }
      },
      () => clearPose('관절 스트림에 다시 연결하는 중…'),
    )
  }
  loadRobot()
    .then(connect)
    .catch(() => {
      if (!offline) fail()
    })
  canvas.addEventListener('webglcontextlost', fail)
  return {
    center,
    dispose() {
      offline = true
      canvas.removeEventListener('webglcontextlost', fail)
      stop?.()
      cancelAnimationFrame(raf)
      view.dispose()
    },
  }
}
