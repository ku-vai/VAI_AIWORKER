import { css } from '@emotion/react'

export const camera = css({
  overflow: 'hidden',
  '& .screen': {
    borderRadius: 0,
  },
  '& .video-label, & .fullscreen': {
    position: 'absolute',
    top: 16,
    background: '#131924b8',
    color: 'white',
    backdropFilter: 'blur(10px)',
    border: '1px solid #ffffff21',
  },
  '& .video-label': {
    left: 16,
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    font: '600 11px / 1.4 system-ui',
    letterSpacing: '0.045em',
    borderRadius: 7,
    padding: '6px 10px',
  },
  '& .video-label .dot': {
    background: '#4ce5b1',
    width: 6,
    height: 6,
  },
  '& .fullscreen': {
    right: 16,
  },
  '& .fullscreen:enabled:hover': {
    background: '#131924da',
  },
  '& .camera-foot': {
    padding: '14px 20px',
    fontWeight: 550,
    fontSize: 13,
    flexWrap: 'wrap',
  },
  '& .camera-foot .safe svg': {
    color: 'var(--green)',
    width: 16,
    height: 16,
  },
  '& .camera-foot .replay': {
    color: 'var(--violet)',
  },
  '@media (max-width: 1120px)': {
    '& .camera-foot': {
      padding: '12px 15px',
    },
  },
  '@media (max-width: 800px)': {
    '& .camera-foot': {
      fontSize: 12,
      gap: 4,
    },
    '& .camera-foot .inline': {
      gap: 6,
    },
    '& .camera-foot .muted, & .camera-foot .link': {
      fontSize: 12,
    },
    '& .video-label, & .fullscreen': {
      top: 9,
    },
    '& .video-label': {
      left: 10,
    },
    '& .fullscreen': {
      right: 10,
    },
  },
})
