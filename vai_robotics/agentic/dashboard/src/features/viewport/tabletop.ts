import {
  BackSide,
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  CanvasTexture,
  DynamicDrawUsage,
  Group,
  Mesh,
  MeshStandardMaterial,
  SRGBColorSpace,
} from 'three'
import type { SceneInfo } from './stream'

// Use the same UV coordinates and front/back colours as the MuJoCo camera.
function jersey() {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 1024
  const context = canvas.getContext('2d')
  if (!context) throw new Error('티셔츠 텍스처 초기화 실패')
  context.fillStyle = '#1979c5'
  context.fillRect(0, 0, 1024, 1024)
  context.fillStyle = '#0e3a75'
  context.fillRect(0, 0, 52, 420)
  context.fillRect(972, 0, 52, 420)
  context.fillRect(402, 0, 220, 62)
  context.fillStyle = '#1563af'
  context.fillRect(0, 966, 1024, 58)
  context.fillStyle = '#f7f2db'
  for (const x of [65, 92, 918, 945]) context.fillRect(x, 0, 14, 420)
  context.fillRect(402, 0, 220, 45)
  context.textAlign = 'center'
  context.font = 'bold 114px sans-serif'
  context.fillText('07', 512, 345)
  const map = new CanvasTexture(canvas)
  map.flipY = false
  map.colorSpace = SRGBColorSpace
  return map
}

export function tabletop({ faces, uv, table_z_m }: SceneInfo) {
  if (!faces || !uv) return null
  const group = new Group()
  function box(x: number, y: number, z: number, w: number, d: number, h: number, color: number) {
    const mesh = new Mesh(new BoxGeometry(w, d, h), new MeshStandardMaterial({ color }))
    mesh.position.set(x, y, z)
    mesh.receiveShadow = true
    group.add(mesh)
  }
  const z = table_z_m ?? 0.86
  box(0.443, 0, z - 0.032, 0.604, 0.968, 0.054, 0xc68d60)
  box(0.443, 0, z - 0.0025, 0.564, 0.824, 0.005, 0xcdd1d8)
  for (const x of [0.205, 0.675])
    for (const y of [-0.42, 0.42]) box(x, y, (z - 0.06) / 2, 0.05, 0.05, z - 0.05, 0x343946)

  const cloth = new BufferGeometry()
  const position = new BufferAttribute(new Float32Array((uv.length / 2) * 3), 3).setUsage(
    DynamicDrawUsage,
  )
  cloth.setAttribute('position', position)
  cloth.setAttribute('uv', new BufferAttribute(new Float32Array(uv), 2))
  cloth.setIndex(faces)
  for (const surface of [{ map: jersey() }, { color: 0x123765, side: BackSide }]) {
    const mesh = new Mesh(cloth, new MeshStandardMaterial(surface))
    mesh.frustumCulled = false
    mesh.receiveShadow = mesh.castShadow = true
    group.add(mesh)
  }
  return {
    group,
    update(vertices: Float32Array) {
      position.set(vertices)
      position.needsUpdate = true
      cloth.computeVertexNormals()
    },
  }
}
