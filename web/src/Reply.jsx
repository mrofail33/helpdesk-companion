import { useState } from 'react'
import Markdown from 'react-markdown'
import { sendFeedback } from './api.js'

// Turn [1] markers into links, leaving code such as items[1] alone.
function linkCitations(answer, citations) {
  const urls = Object.fromEntries(citations.map((c) => [c.n, c.url]))
  return answer
    .split(/(```[\s\S]*?```|`[^`]*`)/)
    .map((part, i) =>
      i % 2 ? part : part.replace(/\[(\d+)\]/g, (marker, n) => (urls[n] ? `[\\[${n}\\]](${urls[n]})` : marker)),
    )
    .join('')
}

const ExternalLink = ({ href, children }) => (
  <a href={href} target="_blank" rel="noreferrer">
    {children}
  </a>
)

export default function Reply({ reply }) {
  if (!reply.answered) {
    return (
      <div className="handoff">
        <p>{reply.answer}</p>
        <a className="button" href={reply.handoff_url} target="_blank" rel="noreferrer">
          Contact support
        </a>
      </div>
    )
  }
  return (
    <>
      <div className="answer">
        <Markdown components={{ a: ExternalLink }}>{linkCitations(reply.answer, reply.citations)}</Markdown>
      </div>
      <ul className="sources" aria-label="Sources">
        {reply.citations.map((c) => (
          <li key={c.n}>
            <span>[{c.n}]</span> <ExternalLink href={c.url}>{c.heading}</ExternalLink>
          </li>
        ))}
      </ul>
      <Feedback queryId={reply.query_id} />
    </>
  )
}

function Feedback({ queryId }) {
  const [state, setState] = useState('idle') // idle | noting | sent | failed
  const [note, setNote] = useState('')

  async function send(vote) {
    setState('sent')
    try {
      await sendFeedback(queryId, vote, note.trim() || null)
    } catch {
      setState('failed')
    }
  }

  if (state === 'sent') return <p className="feedback">Thanks for the feedback.</p>
  if (state === 'noting') {
    return (
      <form
        className="feedback"
        onSubmit={(event) => {
          event.preventDefault()
          send(-1)
        }}
      >
        <input
          aria-label="What was wrong? (optional)"
          placeholder="What was wrong? (optional)"
          value={note}
          onChange={(event) => setNote(event.target.value)}
          maxLength={1000}
          autoFocus
        />
        <button type="submit">Send</button>
      </form>
    )
  }
  return (
    <p className="feedback">
      {state === 'failed' ? 'That didn’t send. Did this help?' : 'Did this help?'}
      <button type="button" onClick={() => send(1)}>
        Yes
      </button>
      <button type="button" onClick={() => setState('noting')}>
        No
      </button>
    </p>
  )
}
