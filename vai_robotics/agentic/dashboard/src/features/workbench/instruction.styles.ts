import { css } from '@emotion/react'

export const command = css({
  padding: '19px 21px 20px',
  display: 'flex',
  flexDirection: 'column',
  gap: 12,
  flex: 1,
  '& textarea': {
    flex: 1,
    resize: 'vertical',
    width: '100%',
    minHeight: 72,
    padding: '12px 14px',
    lineHeight: 1.6,
    background: '#fafbfc',
  },
  '& textarea:focus': {
    borderColor: '#9382f0',
    outline: '2px solid var(--tint)',
  },
  '& > .row label': {
    fontSize: 16,
    whiteSpace: 'nowrap',
  },
  '& > .row .chips': {
    gap: 6,
    flexWrap: 'wrap',
  },
  '& .chips button': {
    padding: '4px 10px',
    color: '#515b70',
    background: '#f6f7f9',
    fontSize: 12,
    fontWeight: 500,
    borderRadius: 24,
    borderColor: '#e6e9ef',
  },
  '& .chips button:enabled:hover': {
    color: 'var(--violet)',
    borderColor: '#ae9dfc',
    background: 'var(--tint)',
  },
  '@media (max-width: 1120px)': {
    padding: 16,
  },
  '@media (max-width: 940px)': {
    '& > .row .chips': {
      justifyContent: 'flex-end',
    },
    '& .chips button': {
      padding: '4px 7px',
      fontSize: 11,
    },
  },
  '@media (max-width: 800px)': {
    '& > .row .chips': {
      gap: 4,
    },
    '& > .row label': {
      fontSize: 14,
    },
  },
})

export const environmentInfo = css({
  display: 'grid',
  gridTemplateColumns: 'minmax(0,1fr)',
  gap: 9,
  borderBottom: '1px solid var(--line)',
  paddingBottom: 14,
  marginBottom: 2,
  '& > .row > div': { flexWrap: 'wrap', minWidth: 0, overflowWrap: 'anywhere' },
  '& > .row > button': { flexShrink: 0 },
  '& > .row small': { display: 'block', marginTop: 3, color: 'var(--gray)' },
  '& .task-chips': { flexWrap: 'wrap', gap: 6 },
  '& .task-chips button': {
    maxWidth: '100%',
    padding: '5px 9px',
    background: 'var(--tint)',
    color: 'var(--violet)',
    fontSize: 12,
    whiteSpace: 'normal',
    overflowWrap: 'anywhere',
    textAlign: 'left',
    border: 0,
  },
  '& .task-chips svg': { width: 13, height: 13, flexShrink: 0 },
})
