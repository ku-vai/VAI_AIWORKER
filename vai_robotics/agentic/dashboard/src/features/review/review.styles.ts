import { css } from '@emotion/react'

export const reviewHeader = css({
  marginBottom: 18,
  flexWrap: 'wrap',
  '& > span': {
    fontSize: 13,
    color: 'var(--gray)',
  },
})

export const reviewGrid = css({
  display: 'grid',
  gap: 22,
  gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)',
  '@media (max-width: 860px)': {
    gridTemplateColumns: 'minmax(0, 1fr)',
  },
})

export const scrollChat = css({
  display: 'flex',
  flexDirection: 'column',
  minWidth: 0,
  gap: 12,
  '& .turn-nav, & .turn-nav .inline': { gap: 6, flexWrap: 'wrap' },
  '& .turn-nav select': { fontSize: 13, padding: '7px', maxWidth: 165 },
  '& .turn-nav .icon': { width: 31, height: 31 },
  '& .scroll-chat': {
    height: 'clamp(310px, calc(92dvh - 288px), 690px)',
    overscrollBehavior: 'contain',
    overflow: 'auto',
    paddingRight: 5,
    scrollbarGutter: 'stable',
  },
  '& .reply[data-expanded="true"]': { background: 'white', borderColor: '#c4bbfe', borderRadius: 14 },
  '& .reply.active': { borderColor: 'var(--violet)' },
  '& .reply > .row': { flexWrap: 'wrap', gap: 6 },
  '& .captures': { maxHeight: '23dvh', marginBottom: 12 },
  '& .captures span': { bottom: 3, right: 3, fontSize: 10, padding: '2px 4px' },
  '@media (max-width: 860px)': {
    '& .turn-nav': { position: 'sticky', top: -16, zIndex: 1, background: 'white', paddingBlock: 8 },
    '& .scroll-chat': { height: 'auto', overflow: 'visible', paddingRight: 0 },
    '& .reply': { scrollMarginTop: 60, padding: 10 },
  },
})

export const ratings = css({
  '& [aria-pressed="true"]': {
    color: 'var(--violet)',
    background: 'var(--tint)',
    borderColor: '#b9acff',
  },
  '@media (max-width: 860px)': {
    '& button': {
      padding: 8,
      fontSize: 12,
    },
  },
})
