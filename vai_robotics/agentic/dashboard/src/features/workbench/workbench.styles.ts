import { css } from '@emotion/react'

export const workspace = css({
  display: 'grid',
  gridTemplateColumns: 'minmax(0, 1.7fr) minmax(380px, 1fr)',
  gap: 22,
  '& .scene-column': {
    display: 'flex',
    flexDirection: 'column',
    gap: 18,
    minWidth: 0,
  },
  '&[data-chat=true] .page-head, &[data-chat=true] .running': { margin: 0 },
  '&[data-chat=true] .running span': { minWidth: 0, overflowWrap: 'anywhere' },
  '&[data-chat=true] .stop': { flexShrink: 0 },
  '@media (min-width: 801px)': {
    '&[data-chat=true]': {
      gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1.05fr)',
      alignItems: 'start',
      gap: 20,
    },
    '&[data-chat=true] > .live-thread': {
      height: 'max(440px, calc(100dvh - 108px))',
      position: 'sticky',
      top: 16,
    },
    '&[data-chat=true] > .scene-column': { position: 'sticky', top: 16, gap: 14 },
    '&[data-supervising=true] > .scene-column, &[data-supervising=true] > .live-thread': { top: 92 },
    '&[data-chat=true] .screen:not(:fullscreen)': { maxHeight: 'max(265px, calc(100dvh - 330px))' },
  },
  '@media (max-width: 1120px)': {
    gap: 16,
  },
  '@media (max-width: 940px)': {
    gridTemplateColumns: 'minmax(0, 1.4fr) minmax(330px, 1fr)',
  },
  '@media (max-width: 800px)': {
    gridTemplateColumns: 'minmax(0, 1fr)',
    '& .scene-column': {
      gap: 15,
    },
  },
})

export const batchLink = css({
  width: '100%',
  marginTop: 18,
  background: 'var(--tint)',
  color: 'var(--violet)',
  borderColor: '#d9d3ff',
  padding: '15px 20px',
})
