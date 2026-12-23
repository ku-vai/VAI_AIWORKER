import { css } from '@emotion/react'

export const thread = css({
  display: 'flex',
  flexDirection: 'column',
  gap: 12,
  overflowWrap: 'anywhere',
  '& + .thread': {
    marginTop: 24,
  },
  '& .question': {
    alignSelf: 'flex-end',
    background: 'var(--violet)',
    color: 'white',
    padding: '11px 15px',
    borderRadius: '14px 14px 3px 14px',
    maxWidth: '92%',
    whiteSpace: 'pre-wrap',
  },
  '& .reply': {
    background: '#f6f7fa',
    border: '1px solid transparent',
    padding: '12px 14px',
    borderRadius: '14px 14px 14px 3px',
  },
  '& .reply.active': {
    background: 'var(--tint)',
    borderColor: '#c4bbfe',
  },
  '& .reply .row small': {
    fontSize: 12,
  },
  '& .reply .link': {
    whiteSpace: 'nowrap',
  },
  '& .reply p': {
    margin: '5px 0',
    whiteSpace: 'pre-line',
  },
  '& .reply summary': {
    fontSize: 13,
    color: 'var(--gray)',
    cursor: 'pointer',
  },
  '& .reply code': {
    fontSize: 12,
    background: '#dedaf9',
    color: '#433184',
    borderRadius: 5,
    padding: '3px 6px',
  },
})

export const actionList = css({
  paddingLeft: 24,
  listStyle: 'decimal',
  fontSize: 13,
  maxHeight: 300,
  overflow: 'auto',
  '& li': {
    marginTop: 9,
  },
})
