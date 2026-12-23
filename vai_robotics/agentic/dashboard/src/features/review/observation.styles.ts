import { css } from '@emotion/react'

export const captures = css({
  '& span': {
    position: 'absolute',
    bottom: 8,
    right: 8,
    color: 'white',
    background: '#14191fc9',
    fontSize: 11,
    padding: '3px 7px',
    letterSpacing: '0.01em',
    borderRadius: 5,
  },
  display: 'grid',
  gap: 7,
  gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
  margin: '12px 0 18px',
  maxHeight: '32dvh',
  overflow: 'auto',
  '&.single': {
    gridTemplateColumns: 'minmax(0, 320px)',
  },
  '&[data-multiview=true]:not(.single)': {
    '& a': { minWidth: 0, display: 'flex', flexDirection: 'column', gap: 4 },
    '& img': { height: 'clamp(100px, 14dvh, 160px)', objectFit: 'contain' },
    '& span': {
      position: 'static',
      alignSelf: 'center',
      fontSize: 11,
      color: 'var(--gray)',
      background: 'none',
      padding: 0,
    },
    '&[data-count="2"]': { gridTemplateColumns: 'repeat(2,minmax(0,1fr))' },
  },
  '& a': {
    position: 'relative',
  },
  '& img': {
    display: 'block',
    width: '100%',
    borderRadius: 9,
    maxHeight: 180,
    objectFit: 'contain',
    background: '#1f2231',
  },
  '@media (max-width: 860px)': {
    gap: 4,
    '& span': {
      bottom: 2,
      right: 2,
      padding: '1px 3px',
      fontSize: 10,
    },
  },
})

export const stacked = css({
  '& .thread-info': {
    fontSize: 13,
    lineHeight: 1.5,
    background: '#f0f5ff',
    color: '#244a89',
    borderRadius: 8,
    padding: '8px 11px',
    overflowWrap: 'anywhere',
    '& small': { display: 'block', color: 'inherit', fontSize: 11 },
  },
  display: 'grid',
  gridTemplateColumns: 'minmax(0,1fr)',
  gap: 16,
  marginTop: 12,
  '& .io-intro, & .chips': {
    display: 'flex',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 5,
    fontSize: 12,
  },
  '& .io-intro': {
    color: 'var(--gray)',
    justifyContent: 'space-between',
    borderTop: '1px solid var(--line)',
    paddingTop: 12,
  },
  '& .inputs': { fontSize: 13, marginBottom: 12 },
  '& .inputs p': { margin: '0 0 8px', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' },
  '& .inputs b': { color: 'var(--violet)', marginRight: 4 },
  '& .chips span': { color: '#514488', borderRadius: 6, background: '#f1effe', padding: '4px 7px' },
  '& .note': { display: 'block', color: 'var(--gray)', fontSize: 12, lineHeight: 1.55, marginTop: 6 },
  '& .json-pane b': { fontSize: 14 },

  '& .tabs button': { padding: '6px 5px', fontSize: 12 },
  '& .json-view': { minHeight: 95, height: 'auto', maxHeight: 'clamp(140px,22dvh,280px)', fontSize: 12 },
})
export const inspector = css({
  display: 'flex',
  flexDirection: 'column',
  flex: 1,
  minHeight: 0,
  '& .contents': {
    flex: '1 1 0',
    minHeight: 0,
    height: 0,
    overflowY: 'auto',
    overscrollBehavior: 'contain',
    padding: '12px 16px 18px',
  },
  '& .contents > .muted': { fontSize: 12, marginTop: 4 },
  '& .captures': { gap: 4, maxHeight: 130, marginBottom: 8 },
  '& .captures[data-multiview=true]': { maxHeight: 'none' },
  '& .captures.single': { gridTemplateColumns: 'minmax(0, 216px)' },
  '& .captures span': { bottom: 2, right: 2, fontSize: 10, padding: '1px 3px' },
})

export const previewBox = css({
  margin: '5px 0 9px',
  minWidth: 0,
  '& > small': { color: 'var(--gray)', fontSize: 12 },
  '& .captures[data-preview=true]': {
    gridTemplateColumns: 'repeat(3,minmax(0,1fr))',
    margin: '6px 0 0',
    gap: 6,
    maxHeight: 'min(36dvh,350px)',
    overflowY: 'auto',
    alignItems: 'start',
    '&[data-count="1"]': { gridTemplateColumns: 'minmax(0,275px)' },
    '&[data-count="2"]': { gridTemplateColumns: 'repeat(2,minmax(0,245px))' },
    '& a': { minWidth: 0, display: 'block', borderRadius: 8 },
    '& img': { aspectRatio: '16 / 9', borderRadius: 8, height: 'auto', objectFit: 'contain' },
    '& span': { bottom: 4, right: 4, fontSize: 11, padding: '1px 5px' },
    '& a:hover': { boxShadow: 'inset 0 0 0 2px var(--violet)', opacity: 0.9 },
    '@media (max-width: 520px)': {
      gap: 4,
      '& span': { bottom: 1, right: 1, fontSize: 9, padding: '1px 3px' },
    },
  },
})
