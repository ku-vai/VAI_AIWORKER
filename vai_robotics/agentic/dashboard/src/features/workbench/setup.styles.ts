import { css } from '@emotion/react'

export const setup = css({
  '& .launch svg': {
    width: 16,
    height: 16,
  },
  padding: 24,
  display: 'flex',
  flexDirection: 'column',
  gap: 20,
  minWidth: 0,
  '& > .row': {
    borderBottom: '1px solid #edf0f5',
    paddingBottom: 18,
  },
  '& > fieldset': {
    flex: 1,
    display: 'flex',
    flexDirection: 'column',
    gap: 14,
  },
  '&:has(.wrist-views)': {
    gap: 12,
    padding: 20,
    '& > .row': { paddingBottom: 12 },
    '& > fieldset': { gap: 10 },
    '& .notice': { margin: 0 },
    '& .box p': { marginBottom: 4 },
  },
  '& .quick': {
    overflow: 'auto',
    maxHeight: 330,
  },
  '& .quick .choice': {
    minHeight: 73,
  },
  '& .quick .choice .history': {
    display: 'inline-block',
    fontSize: 11,
    marginLeft: 7,
    fontWeight: 500,
    color: 'var(--gray)',
  },
  '& .quick .choice small': {
    wordBreak: 'keep-all',
  },
  '& .quick .choice > div': {
    minWidth: 0,
  },
  '& .policy-history': {
    display: 'grid',
    gap: 4,
    fontSize: 13,
    color: 'var(--violet)',
    '& small': { color: 'var(--gray)', fontSize: 12, lineHeight: 1.55, wordBreak: 'keep-all' },
  },
  '& .run-foot': {
    marginTop: 'auto',
  },
  '& .agent-budget': {
    display: 'grid',
    gridTemplateColumns: 'minmax(0,1fr) 90px',
    alignItems: 'center',
    gap: 14,
    '& label': { gap: 4, marginBottom: 0 },
    '& small': { fontWeight: 400, color: 'var(--gray)', lineHeight: 1.5, wordBreak: 'keep-all' },
    '& input': { minWidth: 0, width: '100%' },
    '& .budget-options': { gridColumn: '1 / -1', marginTop: -9, gap: 14, flexWrap: 'wrap' },
    '& .budget-options button': { fontSize: 12, padding: '3px 0' },
  },
  '& .hint': {
    fontSize: 13,
    color: 'var(--gray)',
    textAlign: 'center',
    margin: '4px 0 13px',
  },
  '& .hint.red': {
    color: 'var(--red)',
  },
  '& .launch': {
    width: '100%',
    minHeight: 50,
    fontSize: 16,
    borderRadius: 11,
  },
  '& .launch:disabled': {
    opacity: 0.64,
  },
  '@media (max-width: 1120px)': {
    padding: 18,
    gap: 15,
    '& > fieldset': {
      gap: 12,
    },
    '& .quick .choice': {
      minHeight: 60,
      padding: '10px 12px',
    },
  },
  '@media (max-width: 800px)': {
    '& .quick .choice': {
      padding: 12,
    },
  },
})

export const sessionInfo = css({
  display: 'grid',
  gap: 10,
  marginTop: 8,
  '& .wrist-views': {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 8,
    borderTop: '1px solid var(--line)',
    marginTop: 12,
    paddingTop: 8,
    '& legend': { fontSize: 12, color: 'var(--gray)', paddingRight: 8 },
    '& label': {
      display: 'inline-flex',
      alignItems: 'center',
      gap: 6,
      cursor: 'pointer',
      fontSize: 13,
      padding: '6px 10px',
      borderRadius: 8,
      border: '1px solid var(--line)',
      background: 'white',
    },
    '& label:has(input:checked)': { borderColor: '#c4bcff', color: 'var(--violet)' },
    '& input': { width: 15, height: 15, margin: 0, accentColor: 'var(--violet)' },
  },
  '& .sensors': {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 6,
    marginTop: 12,
    color: 'var(--gray)',
    fontSize: 13,
  },
  '& .sensors span': {
    borderRadius: 6,
    padding: '3px 7px',
    border: '1px solid var(--line)',
    background: 'white',
  },
})
