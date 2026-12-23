import { css } from '@emotion/react'

export const layout = css({
  '.wrap': {
    width: 'min(1224px, 92%)',
    marginInline: 'auto',
  },
  '.top': {
    background: 'white',
    borderBottom: '1px solid var(--line)',
  },
  '.top > .row': {
    height: 72,
    justifyContent: 'start',
    gap: 'clamp(20px, 4vw, 64px)',
  },
  '.brand': {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    fontSize: 26,
    letterSpacing: '-0.06em',
    fontWeight: 750,
    lineHeight: 1,
  },
  '.brand svg, .loading svg': {
    color: 'var(--violet)',
  },
  '.loading': {
    height: '100dvh',
    display: 'grid',
    placeContent: 'center',
    justifyItems: 'center',
    gap: 14,
    color: 'var(--gray)',
  },
  '.top nav': {
    display: 'flex',
    height: '100%',
    gap: 21,
  },
  '.top nav a': {
    display: 'flex',
    alignItems: 'center',
    gap: 7,
    fontWeight: 550,
    position: 'relative',
    color: 'var(--gray)',
    paddingInline: 3,
    whiteSpace: 'nowrap',
  },
  '.top nav a:hover, .top nav a[aria-current="page"]': {
    color: 'var(--violet)',
  },
  '.top nav a[aria-current="page"]:after': {
    content: '""',
    height: 3,
    position: 'absolute',
    inset: 'auto 0 0',
    borderRadius: 2,
    background: 'var(--violet)',
  },
  '.server': {
    marginLeft: 'auto',
    fontSize: 13,
    gap: 8,
    color: 'var(--gray)',
  },
  '.server b': {
    fontSize: 13,
    letterSpacing: '0.01em',
  },
  '.dot': {
    display: 'inline-block',
    width: 7,
    height: 7,
    background: '#12b886',
    boxShadow: '0 0 0 3px #12b88616',
    borderRadius: '50%',
    flex: 'none',
  },
  '.divider': {
    display: 'inline-block',
    width: 1,
    height: 15,
    background: 'var(--line)',
    marginInline: 6,
  },
  'main.wrap': {
    padding: '32px 0 96px',
  },
  '@media (min-width: 801px)': {
    'main.wrap:has(.workspace[data-chat=true])': {
      width: 'min(1920px, calc(100% - 48px))',
      paddingTop: 16,
    },
    'body:has(.workspace[data-chat=true]) .top .wrap': { width: 'min(1920px, calc(100% - 48px))' },
  },
  '.page-head': {
    marginBottom: 22,
  },
  '.heading': {
    gap: 15,
  },
  '.session': {
    background: '#eaeef4',
    borderRadius: 7,
    fontSize: 12,
    color: '#5d6679',
    padding: '4px 9px',
    fontVariantNumeric: 'tabular-nums',
    letterSpacing: 0,
  },
  '.subheading': {
    margin: '32px 0 16px',
  },
  '.subheading h2': {
    fontSize: 20,
  },
  '.running, .notice, .warning': {
    margin: '0 0 18px',
    color: '#5b489e',
    padding: '12px 18px',
    borderRadius: 12,
    background: '#eeebff',
  },
  '.warning': {
    background: '#fff7e6',
    color: '#834d13',
  },
  '.stop, .danger': {
    color: 'var(--red)',
    background: '#fff2f3',
    borderColor: '#fec6cb',
  },
  '.stop:enabled:hover': {
    background: '#ffe5e9',
  },
  dialog: {
    border: 'none',
    boxShadow: '0 18px 70px #0d142c38',
    borderRadius: 19,
    padding: 0,
    color: 'inherit',
    width: 'min(560px, 94vw)',
    maxWidth: 'none',
    maxHeight: 'none',
  },
  'dialog::backdrop': {
    background: '#19203970',
    backdropFilter: 'blur(6px)',
  },
  'dialog.medium': {
    width: 'min(686px, 94vw)',
  },
  'dialog.wide': {
    width: 'min(1140px, 95vw)',
  },
  '.modal': {
    display: 'flex',
    flexDirection: 'column',
    maxHeight: '92dvh',
  },
  '.modal > header, .modal > footer': {
    padding: '18px 24px',
    flex: 'none',
  },
  '.modal > header': {
    borderBottom: '1px solid var(--line)',
  },
  '.modal > header h2': {
    overflowWrap: 'anywhere',
    maxHeight: 75,
    overflow: 'auto',
  },
  '.modal > footer': {
    borderTop: '1px solid var(--line)',
    flexWrap: 'wrap',
  },
  '.modal-content': {
    padding: '22px 24px',
    overflow: 'auto',
    overscrollBehavior: 'contain',
  },
  '@media (max-width: 1110px)': {
    '.wrap': {
      width: '94%',
    },
    '.top > .row': {
      gap: 30,
    },
    '.top nav': {
      gap: 14,
    },
    '.top nav a': {
      fontSize: 13,
      gap: 5,
    },
  },
  '@media (max-width: 940px)': {
    '.top > .row': {
      flexWrap: 'wrap',
      height: 'auto',
      paddingTop: 15,
      gap: 10,
    },
    '.top nav': {
      width: '100%',
      order: 3,
      justifyContent: 'space-between',
      overflowX: 'auto',
      height: 44,
      gap: 5,
    },
    '.brand': {
      fontSize: 23,
    },
    '.brand svg': {
      width: 27,
      height: 27,
    },
    'main.wrap': {
      paddingTop: 22,
    },
    '.page-head': {
      marginBottom: 16,
    },
    '.padded': {
      padding: 17,
    },
  },
  '@media (max-width: 620px)': {
    '.wrap': {
      width: '92%',
    },
    '.top nav a': {
      fontSize: 12,
      whiteSpace: 'nowrap',
      padding: 0,
    },
    '.top nav .lucide': {
      display: 'none',
    },
    '.server, .server b': {
      fontSize: 11,
    },
    '.server': {
      gap: 5,
    },
    h1: {
      fontSize: 23,
    },
    'h2, .subheading h2': {
      fontSize: 17,
    },
    '.subheading': {
      marginTop: 23,
    },
    '.heading': {
      gap: 8,
    },
    '.session': {
      fontSize: 11,
      padding: '3px 6px',
    },
    '.page-head button, .page-head .button': {
      padding: '8px 10px',
      fontSize: 13,
    },
    '.page-head .inline': {
      gap: 6,
    },
    '.optional': {
      display: 'none',
    },
    '.modal-content': {
      padding: 16,
    },
    '.modal > header, .modal > footer': {
      padding: '14px 16px',
    },
    '.tabs button': {
      fontSize: 12,
      paddingInline: 7,
    },
    '.choice': {
      padding: 11,
      gap: 10,
      fontSize: 14,
    },
    '.choice small': {
      fontSize: 12,
    },
    '.modal > footer .muted': {
      fontSize: 12,
    },
    '.divider': {
      marginInline: 3,
    },
  },
})
