import { css } from '@emotion/react'

export const comparisonHead = css({
  marginBottom: 20,
  '& select': {
    maxWidth: '48%',
  },
  '& h2': {
    overflowWrap: 'anywhere',
  },
  '@media (max-width: 580px)': {
    alignItems: 'stretch',
    flexDirection: 'column',
    '& select': {
      maxWidth: '100%',
    },
  },
})

export const statsPanel = css({
  '& .legend span': {
    display: 'flex',
    alignItems: 'center',
    gap: 6,
    fontSize: 12,
  },
  '& .legend span:before': {
    content: '""',
    width: 9,
    height: 9,
    borderRadius: 3,
    background: '#7363e3',
  },
  '& .legend .skill:before': { background: '#e59a35' },
  '& .legend span:last-child:before': {
    background: '#1aba9a',
  },
  '& .table-wrap': {
    overflowX: 'auto',
    margin: '17px 0',
  },
  '& table': {
    borderCollapse: 'collapse',
    width: '100%',
    fontSize: 13,
    whiteSpace: 'nowrap',
  },
  '& th, & td': {
    padding: 13,
    textAlign: 'left',
    borderBottom: '1px solid var(--line)',
  },
  '& th': {
    background: '#f7f8fb',
    fontSize: 12,
    fontWeight: 550,
    color: '#575f70',
  },
  '& td small': {
    maxWidth: 220,
    whiteSpace: 'nowrap',
    textOverflow: 'ellipsis',
    overflow: 'hidden',
    fontSize: 12,
  },
  '& .bar-chart': {
    width: 120,
    display: 'block',
    marginBottom: 3,
    background: 'var(--soft)',
    borderRadius: 3,
  },
  '@media (max-width: 580px)': {
    '& .legend': {
      gap: 6,
    },
    '& .legend span': {
      fontSize: 11,
    },
  },
})

export const pairedPanel = css({
  display: 'grid',
  gridTemplateColumns: 'minmax(0, 1fr)',
  gap: 14,
  margin: '18px 0',
  wordBreak: 'keep-all',
  '& .row': { flexWrap: 'wrap', gap: 12 },
  '& .row > b, & small': { fontSize: 13, color: 'var(--gray)' },
  '& .counts, & .changes': { display: 'flex', flexWrap: 'wrap', gap: '8px 20px', fontSize: 13 },
  '& .changes': {
    background: 'var(--soft)',
    borderRadius: 9,
    padding: '12px 14px',
    overflowWrap: 'anywhere',
  },
  '& .changes b': { marginRight: 5 },
  '& .counts b': { marginLeft: 4, fontSize: 17, fontVariantNumeric: 'tabular-nums' },
  '& select': { width: 'auto', minWidth: 'min(205px, 100%)', maxWidth: '100%' },
  '@media (max-width: 580px)': {
    '& select': { width: '100%' },
    '& .counts': { width: '100%', display: 'grid', gridTemplateColumns: '1fr 1fr' },
  },
})

export const comparisonPlayer = css({
  '& .videos': {
    display: 'grid',
    gap: 15,
    gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
  },
  '& .videos.two': {
    gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
  },
  '& .videos .screen': {
    borderRadius: 'var(--radius) var(--radius) 0 0',
  },
  '& .video-results': { display: 'grid', justifyItems: 'end', gap: 5 },
  '& .videos button': {
    width: '100%',
    textAlign: 'left',
    padding: 14,
    overflowWrap: 'anywhere',
  },
  '& .playback-tools': {
    marginBottom: 14,
  },
  '@media (max-width: 910px)': {
    '& .videos': {
      gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
    },
  },
  '@media (max-width: 580px)': {
    '& .videos, & .videos.two': {
      gridTemplateColumns: 'minmax(0, 1fr)',
    },
    '& .subheading': {
      flexWrap: 'wrap',
    },
  },
})

export const resultFilters = css({
  flexWrap: 'wrap',
  marginBottom: 18,
  '& select': { width: 'auto', maxWidth: '100%', minWidth: 175 },
  '@media (max-width: 580px)': { '& select': { width: '100%' } },
})
