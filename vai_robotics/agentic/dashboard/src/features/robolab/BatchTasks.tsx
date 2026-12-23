import { useState } from 'react'
import { Modal, taskDetails, taskName, toggle, useLab, variantLabels } from '../../shared'
import { batchPicker, taskPicker } from './robolab.styles'
import { useTaskCatalog } from './useTaskCatalog'
import { useTaskSearch } from './useTaskSearch'

export function BatchTasks({ close }: { close: () => void }) {
  const { s, extraTasks, setExtraTasks, repeats, setups, models } = useLab()
  const { catalog, issue } = useTaskCatalog()
  const { results, filters } = useTaskSearch(catalog?.tasks ?? [])
  const [draft, select] = useState(extraTasks)
  const variant = s.variant ?? 'default'
  const count = (draft.length + 1) * repeats * setups.length * models.length
  const blocked = !catalog?.available || draft.length >= 30
  return (
    <Modal
      size="medium"
      title="비교할 과제 선택"
      close={close}
      footer={
        <>
          <button type="button" className="link" onClick={() => select([])}>
            추가 과제 해제
          </button>
          <button
            type="button"
            className="primary"
            disabled={blocked}
            onClick={() => {
              setExtraTasks(draft)
              close()
            }}
          >
            과제 {draft.length + 1}개 적용
          </button>
        </>
      }
    >
      <div css={[taskPicker, batchPicker]}>
        <div className="row">
          <b>
            {taskName(s.task)} 외 {draft.length}개
          </b>
          <small>{taskDetails(s)}</small>
        </div>
        <p>
          현재 과제를 포함합니다. 추가 과제에는 각 과제의 {variantLabels[variant]} 지시를 사용합니다.
        </p>
        {issue || (catalog && !catalog.available) ? (
          <p role="alert" className="red">
            {issue || catalog?.reason}
          </p>
        ) : !catalog ? (
          <p role="status">과제 불러오는 중…</p>
        ) : (
          <>
            {filters}
            <fieldset className="task-list" aria-label="비교 과제 목록">
              {!results.length && <p className="empty">조건에 맞는 과제가 없습니다.</p>}
              {results.map((t) => {
                const fixed = s.task === t.id
                const text = t.instruction[variant]
                return (
                  <label key={t.id}>
                    <input
                      type="checkbox"
                      aria-label={t.id}
                      checked={fixed || draft.includes(t.id)}
                      disabled={fixed || !text}
                      onChange={() => select(toggle(draft, t.id))}
                    />
                    <span>
                      <b>
                        {taskName(t.id)} {fixed && <em>현재 과제</em>}
                      </b>
                      <small>{text || '선택한 지시 유형을 제공하지 않는 과제입니다.'}</small>
                    </span>
                  </label>
                )
              })}
            </fieldset>
          </>
        )}
        <small role="status" className={count > 30 ? 'red' : 'muted'}>
          총 {count}회 실행 예정{count > 30 && ' · 실행 전 조합을 30회 이하로 줄이세요.'}
        </small>
      </div>
    </Modal>
  )
}
