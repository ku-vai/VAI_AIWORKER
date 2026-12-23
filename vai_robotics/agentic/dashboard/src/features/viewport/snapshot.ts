import { loadRobot, robotFromBuffer } from './robot'
import { studio } from './studio'

// No live subscription. A preview pose never enters the measured joint stream.
export async function mountSnapshot(canvas: HTMLCanvasElement, names: string[]) {
  const rig = robotFromBuffer(await loadRobot())
  if (names.join() !== rig.names.join()) throw new Error('관절 순서가 일치하지 않습니다.')
  let frame = 0
  const draw = () => {
    if (!frame)
      frame = requestAnimationFrame(() => {
        frame = 0
        view.render(true)
      })
  }
  const view = studio(canvas, draw)
  view.scene.add(rig.root)
  view.center(false)
  return {
    move(q: number[]) {
      rig.move(Float32Array.from(q))
      draw()
    },
    dispose() {
      cancelAnimationFrame(frame)
      view.dispose()
    },
  }
}
