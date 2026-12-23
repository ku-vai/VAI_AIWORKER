import { css } from '@emotion/react'

export const library = css({
  '& .library-body': {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) minmax(315px, 33%)',
    gap: 22,
    alignItems: 'start',
  },
  '& .library-body p, & .explanation p': {
    marginTop: 8,
    color: 'var(--gray)',
    fontSize: 13,
  },
  '& .library-body .stack p': {
    margin: 0,
  },
  '& .library-body fieldset': {
    marginTop: 20,
  },
  '& .library-body aside': {
    position: 'sticky',
    top: 18,
  },
  '& .selected-list': {
    maxHeight: 210,
    overflow: 'auto',
  },
  '& .selected-list button': {
    width: '100%',
    padding: '6px 4px',
    textAlign: 'left',
  },
  '& .explanation': {
    padding: '7px 12px',
  },
  '@media (max-width: 900px)': {
    '& .library-body': {
      gridTemplateColumns: 'minmax(0, 1fr)',
    },
    '& .library-body aside': {
      position: 'static',
    },
  },
  '@media (max-width: 630px)': {
    '& .tabs': {
      display: 'grid',
      gridTemplateColumns: 'repeat(2, 1fr)',
    },
    '& .row .muted': {
      fontSize: 11,
    },
  },
})

export const study = css({
  marginTop: 24,
  '& h3': {
    letterSpacing: '-0.02em',
  },
  '& .study-items': {
    display: 'grid',
    gap: 9,
    marginTop: 12,
  },
  '& .study-items small': {
    lineHeight: 1.65,
  },
  '& .effort': {
    color: 'var(--gray)',
    fontWeight: 450,
    fontSize: 11,
    paddingLeft: 5,
    letterSpacing: 0,
  },
  '@media (max-width: 630px)': {
    '& .choice': {
      gap: 9,
    },
    '& .picon': {
      width: 30,
      height: 30,
    },
    '& .picon svg': {
      width: 18,
      height: 18,
    },
  },
})
