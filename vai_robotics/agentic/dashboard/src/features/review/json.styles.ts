import { css } from '@emotion/react'

export const jsonPane = css({
  '& .tree-links': {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 14,
    height: 28,
  },
  '& .tree-links button': {
    fontSize: 12,
  },
  '& .json-view': {
    margin: 0,
    padding: 13,
    borderRadius: 10,
    background: '#f7f8fb',
    border: '1px solid var(--line)',
    height: 'clamp(245px, 37dvh, 435px)',
    whiteSpace: 'pre-wrap',
    overflow: 'auto',
    overflowWrap: 'anywhere',
    font: '13px / 1.6 ui-monospace, monospace',
  },
  '& .json-view .json-formatter-row': {
    whiteSpace: 'pre-wrap',
    fontSize: 13,
  },
  '& .json-formatter-string': {
    whiteSpace: 'pre-wrap',
    overflowWrap: 'anywhere',
  },
  '& .tree-links:empty': { height: 0 },
  '& .tabs': { margin: '8px 0 5px', flexWrap: 'wrap' },
  minWidth: 0,
})
