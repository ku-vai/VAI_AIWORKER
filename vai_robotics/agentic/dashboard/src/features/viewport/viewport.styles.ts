import { css } from '@emotion/react'
export const viewport = css({
  position: 'absolute',
  inset: 0,
  display: 'grid',
  placeItems: 'center',
  '& canvas': {
    position: 'absolute',
    inset: 0,
    width: '100%',
    height: '100%',
    cursor: 'grab',
    touchAction: 'none',
  },
  '& canvas:active': { cursor: 'grabbing' },
  '& [role="status"]': {
    position: 'relative',
    background: '#151b2cd9',
    color: 'white',
    padding: '9px 14px',
    borderRadius: 10,
  },
  '& .home-view': {
    position: 'absolute',
    right: 58,
    top: 16,
    color: 'white',
    background: '#131924b8',
    border: '1px solid #ffffff21',
  },
  '& .home-view:enabled:hover': { background: '#131924da' },
  '& .video-label': { pointerEvents: 'none' },
  '@media (max-width:800px)': { '& .home-view': { right: 50, top: 9 } },
})
