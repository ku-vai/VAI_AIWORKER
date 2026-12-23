import { css } from '@emotion/react'

export const cards = css({
  display: 'grid',
  gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
  gap: 18,
  '& .card': {
    overflow: 'hidden',
    position: 'relative',
  },
  '& .card-open, & .card-open:enabled:hover': {
    display: 'block',
    background: 'white',
    color: 'inherit',
    width: '100%',
    border: 0,
    padding: 0,
    textAlign: 'left',
  },
  '& .card:hover': {
    boxShadow: '0 4px 15px #1e284610',
  },
  '& .card .thumb': {
    position: 'relative',
    display: 'grid',
    placeItems: 'center',
    aspectRatio: '16 / 9',
    overflow: 'hidden',
    color: 'white',
    background: '#303544',
  },
  '& .thumb img': {
    objectFit: 'cover',
    width: '100%',
    height: '100%',
    position: 'absolute',
  },
  '& .card .time': {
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
  '& .card .hover-play': {
    position: 'absolute',
    opacity: 0,
    display: 'grid',
    placeItems: 'center',
    width: 44,
    height: 44,
    background: '#22283bc7',
    borderRadius: '50%',
    transition: 'opacity 0.18s',
  },
  '& .card-open:hover .hover-play': {
    opacity: 1,
  },
  '& .card-text': {
    padding: '14px 16px 16px',
  },
  '& .card-text small': { wordBreak: 'keep-all' },
  '& .card-text .benchmark': { margin: '6px 0 4px', fontSize: 13, color: 'var(--gray)' },
  '& .card-text .benchmark > span:first-of-type': {
    whiteSpace: 'nowrap',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
  },
  '& .card-text strong': {
    overflow: 'hidden',
    whiteSpace: 'nowrap',
    textOverflow: 'ellipsis',
    fontSize: 15,
  },
  '& .card-text > span': {
    display: 'block',
    margin: '6px 0 2px',
  },
  '& .card-text small, & .card-text > span': {
    fontSize: 12,
    fontWeight: 400,
    color: 'var(--gray)',
  },
  '& .card-text time': {
    whiteSpace: 'nowrap',
  },
  '& .icon.card-select': {
    position: 'absolute',
    top: 10,
    left: 10,
    width: 23,
    height: 23,
    background: '#2123387f',
    border: '1.5px solid white',
    color: 'transparent',
    borderRadius: 6,
  },
  '& .card.picked': {
    outline: '2px solid var(--violet)',
  },
  '& .icon.card-select[aria-pressed="true"]': {
    background: 'var(--violet)',
    color: 'white',
  },
  '@media (max-width: 1080px)': {
    gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
    gap: 14,
  },
  '@media (max-width: 810px)': {
    gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
    gap: 12,
  },
  '@media (max-width: 535px)': {
    '& .card-text': {
      padding: 10,
    },
    '& .card-text .row': {
      gap: 3,
    },
    '& .card-text strong': {
      fontSize: 13,
    },
    '& .card-text small, & .card-text > span': {
      fontSize: 11,
    },
    '& .card-text time': {
      display: 'none',
    },
    '& .card-text .badge': {
      padding: '2px 4px',
      fontSize: 10,
    },
  },
})
