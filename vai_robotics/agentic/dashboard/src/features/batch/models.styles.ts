import { css } from '@emotion/react'

export const modelLine = css({
  '& .counter button:where(:disabled)': {
    opacity: 0.29,
  },
  display: 'flex',
  gap: 18,
  marginTop: 5,
  '& > div:first-child': {
    flex: 1,
    minWidth: 0,
  },
  '& b': {
    display: 'block',
    marginBottom: 8,
  },
  '& .select, & select, & .counter': {
    width: '100%',
    height: 43,
  },
  '& .select span': {
    overflow: 'hidden',
    textOverflow: 'ellipsis',
    whiteSpace: 'nowrap',
  },
  '& .counter': {
    display: 'flex',
    alignItems: 'center',
    gap: 4,
    padding: 2,
    border: '1px solid var(--line)',
    borderRadius: 9,
  },
  '& .counter span': {
    minWidth: 25,
    textAlign: 'center',
    fontWeight: 600,
  },
  '@media (max-width: 1120px)': {
    gap: 12,
  },
  '@media (max-width: 520px)': {
    '& .counter button.icon': {
      width: 28,
    },
  },
})
