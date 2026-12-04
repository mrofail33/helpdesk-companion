import { useEffect, useRef, useState } from 'react'
import { ask } from './api.js'
import Reply from './Reply.jsx'

const EXAMPLES = [
  'How do I roll back a bad deploy?',
  'How long does a free Postgres database last?',
  'How do I add a wildcard custom domain?',
]

export default function App() {
  const [turns, setTurns] = useState([])
  const [draft, setDraft] = useState('')
  const lastTurn = useRef(null)
  const input = useRef(null)
  const busy = turns.at(-1)?.status === 'loading'

  useEffect(() => {
    lastTurn.current?.scrollIntoView({ block: 'start' })
  }, [turns.length])

  async function submit(question) {
    question = question.trim()
    if (question.length < 3 || busy) return
    const id = crypto.randomUUID()
    const update = (change) =>
      setTurns((all) => all.map((turn) => (turn.id === id ? { ...turn, ...change } : turn)))

    setDraft('')
    setTurns((all) => [...all, { id, question, status: 'loading' }])
    input.current?.focus()
    try {
      update({ status: 'done', reply: await ask(question) })
    } catch {
      update({ status: 'failed' })
    }
  }

  return (
    <div className="app">
      <header>
        <h1>Helpdesk Companion</h1>
        <p>Answers come only from Render&rsquo;s public help articles. Not affiliated with Render.</p>
      </header>

      <main aria-live="polite">
        {turns.length === 0 && (
          <section className="examples">
            <h2>Try asking</h2>
            {EXAMPLES.map((question) => (
              <button key={question} type="button" onClick={() => submit(question)}>
                {question}
              </button>
            ))}
          </section>
        )}
        {turns.map((turn, i) => (
          <article key={turn.id} ref={i === turns.length - 1 ? lastTurn : null}>
            <h2 className="question">{turn.question}</h2>
            {turn.status === 'loading' && <Loading />}
            {turn.status === 'failed' && (
              <p className="error" role="alert">
                The server didn&rsquo;t respond.{' '}
                <button type="button" className="link" disabled={busy} onClick={() => submit(turn.question)}>
                  Ask again
                </button>
              </p>
            )}
            {turn.status === 'done' && <Reply reply={turn.reply} />}
          </article>
        ))}
      </main>

      <form
        onSubmit={(event) => {
          event.preventDefault()
          submit(draft)
        }}
      >
        <label htmlFor="question" className="visually-hidden">
          Your question
        </label>
        <input
          id="question"
          ref={input}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="Ask about deploying on Render"
          minLength={3}
          maxLength={500}
          autoComplete="off"
          autoFocus
        />
        <button type="submit" disabled={busy || draft.trim().length < 3}>
          Ask
        </button>
      </form>
    </div>
  )
}

function Loading() {
  const [slow, setSlow] = useState(false)
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 6000)
    return () => clearTimeout(timer)
  }, [])
  return (
    <p className="loading">
      {slow ? 'Still working. The server may be waking up, which takes about a minute.' : 'Searching the help articles…'}
    </p>
  )
}
