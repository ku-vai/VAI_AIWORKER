import {
  BufferAttribute,
  BufferGeometry,
  Color,
  Group,
  Mesh,
  MeshStandardMaterial,
  type Object3D,
  SRGBColorSpace,
  Vector3,
} from 'three'

type Point = [number, number, number]
interface Transform {
  pos: Point
  quat: [number, number, number, number]
}
interface Joint {
  kind: 'slide' | 'hinge'
  index: number
  axis: Point
  pos: Point
  scale: number
  offset: number
}
interface Body extends Transform {
  parent: number
  name: string
  joint: Joint | null
  geoms: (Transform & { mesh: number; rgba: [number, number, number, number] })[]
}
interface Asset {
  version: number
  joint_names: string[]
  bodies: Body[]
  meshes: { position: number; normal: number; index: number; vertices: number; indices: number }[]
}

let download: Promise<ArrayBuffer> | undefined
export function loadRobot() {
  // Reuse the immutable mesh buffers when switching views or starting a new session.
  download ??= fetch('/api/sg2.bin')
    .then((res) => {
      if (!res.ok) throw new Error('SG2 모델을 불러올 수 없습니다.')
      return res.arrayBuffer()
    })
    .catch((error) => {
      download = undefined
      throw error
    })
  return download
}

function place(node: Object3D, pose: Transform) {
  node.position.fromArray(pose.pos)
  node.quaternion.fromArray(pose.quat)
}

export function robotFromBuffer(buffer: ArrayBuffer) {
  const length = new DataView(buffer).getUint32(0, true)
  const asset: Asset = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)))
  if (asset.version !== 1) throw new Error('지원하지 않는 SG2 모델입니다.')
  const base = 4 + length
  const geometries = asset.meshes.map((m) => {
    const geometry = new BufferGeometry()
    geometry.setAttribute(
      'position',
      new BufferAttribute(new Float32Array(buffer, base + m.position, 3 * m.vertices), 3),
    )
    geometry.setAttribute(
      'normal',
      new BufferAttribute(new Float32Array(buffer, base + m.normal, 3 * m.vertices), 3),
    )
    geometry.setIndex(new BufferAttribute(new Uint16Array(buffer, base + m.index, m.indices), 1))
    return geometry
  })
  const bodies = asset.bodies.map(() => new Group())
  const drives: ((q: Float32Array) => void)[] = []
  for (const [i, body] of asset.bodies.entries()) {
    const link = bodies[i]
    link.name = body.name
    place(link, body)
    if (body.parent >= 0) bodies[body.parent].add(link)
    const joint = body.joint
    if (joint) {
      const axis = new Vector3(...joint.axis)
      const pivot = new Vector3(...joint.pos)
      drives.push((q) => {
        const angle = q[joint.index] * joint.scale + joint.offset
        place(link, body)
        if (joint.kind === 'slide') link.translateOnAxis(axis, angle)
        else {
          link.translateOnAxis(pivot, 1)
          link.rotateOnAxis(axis, angle)
          link.translateOnAxis(pivot, -1)
        }
      })
    }
    for (const geom of body.geoms) {
      const [r, g, b] = geom.rgba
      const color = new Color().setRGB(r, g, b, SRGBColorSpace)
      const material = new MeshStandardMaterial({ color, metalness: 0.13, roughness: 0.54 })
      const mesh = new Mesh(geometries[geom.mesh], material)
      place(mesh, geom)
      mesh.castShadow = mesh.receiveShadow = true
      link.add(mesh)
    }
  }
  return {
    root: bodies[0],
    names: asset.joint_names,
    move(q: Float32Array) {
      for (const update of drives) update(q)
    },
  }
}
