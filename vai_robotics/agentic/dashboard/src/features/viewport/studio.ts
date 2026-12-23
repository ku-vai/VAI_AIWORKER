import {
  Color,
  DirectionalLight,
  GridHelper,
  HemisphereLight,
  Mesh,
  MeshStandardMaterial,
  type Object3D,
  PCFShadowMap,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  WebGLRenderer,
} from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'

export function disposeResources(root: Object3D) {
  root.traverse((node) => {
    if (node instanceof DirectionalLight) node.shadow.dispose()
    if (!(node instanceof Mesh || node instanceof GridHelper)) return
    node.geometry.dispose()
    for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
      if (material instanceof MeshStandardMaterial) material.map?.dispose()
      material.dispose()
    }
  })
}

export function studio(canvas: HTMLCanvasElement, draw: () => void) {
  const renderer = new WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.6))
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = PCFShadowMap
  renderer.shadowMap.autoUpdate = false
  const scene = new Scene()
  scene.background = new Color(0x303649)
  const ground = new Mesh(new PlaneGeometry(40, 40), new MeshStandardMaterial({ color: 0x454c5f }))
  ground.receiveShadow = true
  const grid = new GridHelper(8, 40, 0x555e75, 0x515970)
  grid.rotation.x = Math.PI / 2
  grid.position.z = 0.0003
  const key = new DirectionalLight(0xfff6ea, 2.25)
  key.position.set(2, -1.5, 4)
  key.castShadow = true
  key.shadow.mapSize.set(1024, 1024)
  Object.assign(key.shadow.camera, {
    left: -1.25,
    right: 1.25,
    bottom: -1.25,
    top: 1.25,
    near: 0.1,
    far: 9,
  })
  key.shadow.normalBias = 0.002
  key.shadow.bias = -0.00015
  const rim = new DirectionalLight(0xc6dbff, 1.35)
  rim.position.set(-2, 1.7, 2.5)
  scene.add(ground, grid, new HemisphereLight(0xf0f5ff, 0x999dad, 1.7), key, rim)
  const eye = new PerspectiveCamera(36, 1, 0.025, 45)
  eye.up.set(0, 0, 1)
  const controls = new OrbitControls(eye, canvas)
  controls.minDistance = 0.32
  controls.maxDistance = 5.5
  controls.maxPolarAngle = Math.PI * 0.495
  controls.addEventListener('change', draw)
  const resize = new ResizeObserver(([entry]) => {
    const { width, height } = entry.contentRect
    if (!width || !height) return
    eye.aspect = width / height
    eye.updateProjectionMatrix()
    renderer.setSize(width, height, false)
    draw()
  })
  resize.observe(canvas)
  return {
    scene,
    center(shirt: boolean) {
      if (shirt) {
        eye.position.set(1.54, -1.01, 2.04)
        controls.target.set(0.27, 0, 1.14)
      } else {
        eye.position.set(2.19, -1.65, 1.86)
        controls.target.set(0.08, 0, 0.92)
      }
      controls.update()
    },
    render(changed: boolean) {
      if (changed) renderer.shadowMap.needsUpdate = true
      renderer.render(scene, eye)
    },
    dispose() {
      resize.disconnect()
      controls.removeEventListener('change', draw)
      controls.dispose()
      disposeResources(scene)
      renderer.dispose()
    },
  }
}
