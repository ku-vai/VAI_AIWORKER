import {
  actions,
  type Field,
  geometry,
  type NativeCatalog,
  type NvidiaPreset,
  planning,
  textHistory,
} from './nativeCatalog'

function nvidiaFields(p: NvidiaPreset, seeds: number[]): Field[] {
  const times = p.offsets.map((t) => (t ? `t−${t}` : 't')).join(', ')
  const images = { current: '현재 이미지', full: '전체 이미지', sampled: `${times} 이미지` }
  const fields: Field[] = [['관측', `${p.control_hz} Hz · 카메라 3대 · ${p.image_size.join(' × ')}`]]
  if (p.policy === 'orchestrated') {
    fields.push(['동작', `${actions[p.action]} · 최대 ${p.horizon[1]}스텝`], ['이력', '최근 결정 요약'])
  } else {
    const duration = p.horizon.join('~') + (p.policy === 'direct' ? '개씩' : '스텝 유지')
    const history = p.text === 'bounded' ? '최근 결정 요약' : textHistory[p.text]
    fields.push(
      ['동작', `${actions[p.action]} · ${duration}`],
      ['이력', p.policy === 'direct' ? times : `${images[p.visual]} · ${history}`],
      ['기하 정보', geometry[p.geometry]],
    )
    if (p.policy === 'agentic') {
      fields.push([
        '조건',
        [
          planning[p.planning],
          p.feedback ? '오차 제공' : '오차 제외',
          p.tools ? '도구 허용' : '도구 끔',
        ].join(' · '),
      ])
    }
  }
  fields.push(['시드', seeds.join(', ')])
  return fields
}

function nvidiaNote(p: NvidiaPreset, task: string) {
  if (p.instruction === 'video') return '과제에 맞는 demo/manifest.json이 필요합니다.'
  if (p.tools) return '모델의 도구 실행을 허용합니다.'
  if (p.policy === 'orchestrated') return 'Cosmos3 정책 서버가 필요합니다.'
  if (p.id === 'direct' && task === 'full120')
    return '전체에 3~15개씩 적용합니다. 초기 1~15 설정은 별도입니다.'
  if (p.policy === 'agentic' && !p.persistent)
    return '원문의 이력 비교용 23개 과제 목록이 없어 선택한 과제로 실행합니다.'
  return ''
}

export function nativeJob(data: NativeCatalog, id: string, task: string) {
  const tasks = task === 'full120' ? 120 : task === 'ablation30' ? 30 : 1
  if ('runs' in data) {
    const p = data.presets.find((item) => item.id === id) ?? data.presets[0]
    if (!p) return null
    const suite = p.benchmark === 'robolab'
    const fields: Field[] = [
      ['벤치마크', p.corpus || 'RoboLab · DROID'],
      ['도구 환경', p.harness],
    ]
    if (suite) fields.push(['반복', `과제당 ${data.runs}회 × ${p.variants}개 조건`])
    return {
      preset: p,
      job: suite ? task : 'default',
      fields,
      description: p.description,
      runs: p.episodes ?? tasks * data.runs * p.variants,
      note:
        'Apple의 ml-amp 샌드박스에서 모델이 작성한 Python 코드를 실행합니다.' +
        (suite
          ? ' RoboLab v0.3.1은 환경 생성 시 시드 0을 사용합니다. NVIDIA 실험과 버전 및 반복 방식이 다릅니다.'
          : ''),
    }
  }
  const p = data.presets.find((item) => item.id === id) ?? data.presets[0]
  if (!p) return null
  return {
    preset: p,
    job: task,
    fields: nvidiaFields(p, data.seeds),
    description: '',
    runs: tasks * data.seeds.length,
    note: `공개 RoboLab은 원문과 초기화 방식과 일부 입력이 다릅니다. ${nvidiaNote(p, task)}`,
  }
}
