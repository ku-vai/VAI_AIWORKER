import { css } from '@emotion/react'

export const base = css({
  ':root': {
    '--bg': '#f6f7fa',
    '--ink': '#1c2130',
    '--soft': '#f2f4f8',
    '--line': '#e0e3eb',
    '--gray': '#666e81',
    '--violet': '#6048e9',
    '--tint': '#f5f3ff',
    '--red': '#bb3547',
    '--green': '#098364',
    '--radius': '16px',
    font: '14px / 1.55 Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", "Apple SD Gothic Neo", "Noto Sans CJK KR", sans-serif',
    fontVariantNumeric: 'tabular-nums',
    letterSpacing: '-0.018em',
    background: 'var(--bg)',
    color: 'var(--ink)',
  },
  '*': {
    boxSizing: 'border-box',
  },
  'body, fieldset, h1, h2, h3, p': {
    margin: 0,
  },
  'body:has(dialog[open])': {
    overflow: 'hidden',
  },
  a: {
    color: 'inherit',
    textDecoration: 'none',
  },
  'button, textarea, input, select, .button': {
    font: 'inherit',
    letterSpacing: 'inherit',
    color: 'inherit',
    border: '1px solid var(--line)',
    borderRadius: 9,
    background: '#fff',
    padding: '9px 13px',
    maxWidth: '100%',
  },
  'button, .button, select, summary, input[type="checkbox"]': {
    cursor: 'pointer',
  },
  fieldset: {
    border: 0,
    minWidth: 0,
    padding: 0,
  },
  'button, .button': {
    fontWeight: 550,
    display: 'inline-flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
    transition: 'background 0.15s, border-color 0.15s, box-shadow 0.15s',
  },
  'button.icon': {
    width: 34,
    height: 34,
    padding: 0,
    flex: 'none',
  },
  ':focus-visible': {
    outline: '3px solid #8b7df677',
    outlineOffset: 2,
  },
  select: {
    textOverflow: 'ellipsis',
    minWidth: 0,
    paddingRight: 26,
    appearance: 'none',
    backgroundImage:
      'linear-gradient(45deg, transparent 50%, #696e80 50%, #696e80 66%, transparent 67%), linear-gradient(-45deg, transparent 50%, #696e80 50%, #696e80 66%, transparent 67%)',
    backgroundSize: '6px 6px',
    backgroundRepeat: 'no-repeat',
    backgroundPosition: 'calc(100% - 16px) 55%, calc(100% - 11px) 55%',
  },
  label: {
    fontWeight: 600,
  },
  'label > select': {
    display: 'block',
    width: '100%',
    marginTop: 7,
    fontWeight: 400,
  },
  '.lucide': {
    width: 17,
    height: 17,
    strokeWidth: 1.85,
    flexShrink: 0,
  },
  'b, strong': {
    fontWeight: 600,
  },
  'h1, h2, h3': {
    fontWeight: 650,
    lineHeight: 1.36,
    letterSpacing: '-0.046em',
  },
  h1: {
    fontSize: 28,
  },
  h2: {
    fontSize: 19,
  },
  h3: {
    fontSize: 16,
  },
  em: {
    fontSize: 13,
    display: 'inline-block',
    lineHeight: 1.5,
    padding: '1px 6px',
    color: 'var(--violet)',
    fontStyle: 'normal',
    background: '#eeebff',
    borderRadius: 6,
    verticalAlign: 'middle',
  },
  p: {
    overflowWrap: 'anywhere',
    wordBreak: 'keep-all',
  },
  '.muted, small': {
    color: 'var(--gray)',
    fontWeight: 400,
    fontSize: 13,
  },
  small: {
    display: 'block',
  },
  '.red': {
    color: 'var(--red)',
  },
  '.row, .inline': {
    display: 'flex',
    alignItems: 'center',
    gap: 10,
  },
  '.row': {
    justifyContent: 'space-between',
  },
  '.stack': {
    display: 'flex',
    flexDirection: 'column',
    gap: 16,
  },
  '.tight': {
    gap: 9,
  },
  '.panel': {
    background: 'white',
    borderRadius: 'var(--radius)',
    border: '1px solid var(--line)',
    boxShadow: '0 2px 4px #20244604',
  },
  '.padded': {
    padding: 24,
    minWidth: 0,
  },
  '.box, dl': {
    background: '#f7f8fb',
    border: '1px solid #eaecf2',
    padding: '14px 16px',
    borderRadius: 11,
    margin: 0,
  },
  '.box p': {
    marginTop: 8,
    fontSize: 13,
    color: 'var(--gray)',
  },
  dl: {
    display: 'grid',
    gridTemplateColumns: '92px minmax(0, 1fr)',
    gap: 8,
    fontSize: 13,
  },
  dt: {
    color: 'var(--gray)',
  },
  dd: {
    margin: 0,
    overflowWrap: 'anywhere',
  },
})
