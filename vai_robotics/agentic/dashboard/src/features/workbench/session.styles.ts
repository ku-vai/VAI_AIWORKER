import { css } from '@emotion/react'

export const switches = css({
  display: 'grid',
  gridTemplateColumns: '1fr 1fr',
  gap: 8,
  '&.thread-option': { gridTemplateColumns: '1fr', gap: 6 },
  '&.thread-option small': { fontSize: 12, lineHeight: 1.55, wordBreak: 'keep-all' },
  '& label': {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: 10,
    background: 'var(--soft)',
    borderRadius: 9,
    padding: 10,
    fontSize: 13,
    fontWeight: 500,
    cursor: 'pointer',
  },
  '& label:has(input:disabled)': { opacity: 0.64, cursor: 'default' },
  '& label:has(input:checked)': {
    background: 'var(--tint)',
    color: '#4e37b1',
  },
  '& input': {
    appearance: 'none',
    width: 33,
    height: 19,
    background: '#a1a8b6',
    padding: 3,
    margin: 0,
    borderRadius: 19,
    border: 'none',
    flexShrink: 0,
  },
  '& input:checked': {
    background: 'var(--violet)',
  },
  '& input:before': {
    content: '""',
    display: 'block',
    borderRadius: '50%',
    height: 13,
    width: 13,
    background: 'white',
  },
  '& input:checked:before': {
    transform: 'translateX(14px)',
  },
  '@media (max-width: 520px)': {
    gridTemplateColumns: '1fr',
  },
})
