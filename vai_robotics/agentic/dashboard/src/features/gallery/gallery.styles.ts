import { css } from '@emotion/react'

export const filters = css({
  display: 'flex',
  gap: 10,
  '& .search': {
    position: 'relative',
    flex: 1,
  },
  '& .search svg': {
    color: 'var(--gray)',
    position: 'absolute',
    left: 13,
    top: 13,
  },
  '& .search input': {
    width: '100%',
    paddingLeft: 39,
  },
  '& select': {
    maxWidth: '25%',
  },
  '@media (max-width: 810px)': {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)',
    '& select': {
      maxWidth: '100%',
    },
    '& input, & select': {
      fontSize: 13,
    },
  },
})

export const galleryNote = css({
  margin: '18px 0',
  '@media (max-width: 535px)': {
    '& .muted': {
      fontSize: 12,
    },
  },
})

export const moreButton = css({
  margin: '25px auto',
  display: 'flex',
})

export const selectionBar = css({
  position: 'fixed',
  bottom: 24,
  left: '50%',
  transform: 'translateX(-50%)',
  '& button': {
    whiteSpace: 'nowrap',
    padding: '13px 24px',
    boxShadow: '0 5px 20px #29246144',
  },
})
