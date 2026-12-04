// Scores the running API against a question set (gold.jsonl by default).
//
//   node eval/run_eval.mjs                   all metrics (needs GROQ_API_KEY for the judge)
//   node eval/run_eval.mjs --retrieval-only  hit@3 and threshold sweep, no LLM calls
//
// Add --holdout to score holdout.jsonl, which is not used for tuning.
//
// LLM results are cached in eval/.cache, so a re-run only pays for what changed.
// Groq's free tier allows 8K tokens/min and 200K/day, so an uncached run is slow.

import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { setTimeout as sleep } from 'node:timers/promises'

const API = process.env.API_URL ?? 'http://127.0.0.1:8000'
const GROQ = process.env.GROQ_BASE_URL ?? 'https://api.groq.com'
const TARGETS = { 'hit@3': 0.85, groundedness: 0.95, fallback_accuracy: 0.8 }
const questionSet = process.argv.includes('--holdout') ? 'holdout' : 'gold'
const retrievalOnly = process.argv.includes('--retrieval-only')

const file = (path) => new URL(path, import.meta.url)
const cachePath = file('.cache/llm.json')
const cache = existsSync(cachePath) ? JSON.parse(readFileSync(cachePath, 'utf8')) : {}

async function cached(keyParts, produce) {
  const key = createHash('sha256').update(JSON.stringify(keyParts)).digest('hex')
  if (!(key in cache)) {
    cache[key] = await produce()
    mkdirSync(file('.cache/'), { recursive: true })
    writeFileSync(cachePath, JSON.stringify(cache))
  }
  return cache[key]
}

const postJson = (url, body, headers = {}) =>
  fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    body: JSON.stringify(body),
  })

async function api(path, body) {
  const response = await postJson(API + path, body)
  if (!response.ok) throw new Error(`${path} returned ${response.status}: ${await response.text()}`)
  return response.json()
}

// A rate limit also ends in a handoff. Counting that as a correct fallback would
// inflate the score, so wait and retry, and give up loudly rather than record it.
async function ask(question) {
  for (let attempt = 0; attempt < 8; attempt++) {
    const reply = await api('/ask', { question, include_context: true })
    if (reply.outcome !== 'llm_error') return reply
    console.error('  Rate limited, retrying in 30s')
    await sleep(30_000)
  }
  throw new Error('Still rate limited. Check the daily limit, then re-run to resume.')
}

// One claim per sentence or list item. Lead-ins such as "Follow these steps:" claim nothing.
function splitClaims(answer) {
  return answer
    // A code block belongs to the sentence that introduces it.
    .replace(/:?\s*```\w*\n([\s\S]*?)```/g, (_, code) => ` \`${code.trim().replace(/\s+/g, ' ')}\`.`)
    .split('\n')
    .flatMap((line) => line.split(/(?<=[.!?](?:\s?\[\d+\])*)\s+(?=[A-Z])/))
    .map((claim) => claim.replace(/\[\d+\]/g, '').replace(/^\s*(?:[-*]|\d+\.)\s+/, '').trim())
    .filter((claim) => /[a-z]{2}/i.test(claim) && !claim.endsWith(':'))
}

async function judge(model, claims, evidence) {
  const body = {
    model,
    temperature: 0,
    reasoning_effort: 'low',
    max_completion_tokens: 1024,
    messages: [
      {
        role: 'system',
        content:
          'You check claims against source text. For each numbered claim, decide whether the source ' +
          'text states it or directly implies it. A claim that the source text does not cover something ' +
          'is supported if that is true. Judge only from the source text. Return JSON: ' +
          '{"supported": [true or false for each claim, in order]}.',
      },
      {
        role: 'user',
        content:
          `Source text:\n\n${evidence}\n\nClaims:\n` +
          claims.map((claim, i) => `${i + 1}. ${claim}`).join('\n') +
          `\n\nReturn exactly ${claims.length} booleans.`,
      },
    ],
    response_format: {
      type: 'json_schema',
      json_schema: {
        name: 'verdict',
        strict: true,
        schema: {
          type: 'object',
          properties: { supported: { type: 'array', items: { type: 'boolean' } } },
          required: ['supported'],
          additionalProperties: false,
        },
      },
    },
  }
  return cached(['judge', GROQ, body], async () => {
    for (let attempt = 0; attempt < 8; attempt++) {
      const response = await postJson(`${GROQ}/openai/v1/chat/completions`, body, {
        Authorization: `Bearer ${process.env.GROQ_API_KEY}`,
      })
      if (response.status === 429) {
        const seconds = Number(response.headers.get('retry-after')) || 30
        if (seconds > 120) throw new Error('Daily Groq limit reached. Re-run tomorrow to resume.')
        await sleep(seconds * 1000)
        continue
      }
      if (!response.ok) throw new Error(`Judge returned ${response.status}: ${await response.text()}`)
      const { supported } = JSON.parse((await response.json()).choices[0].message.content)
      if (supported.length === claims.length) return supported
      body.temperature = 0.5 // Wrong count: sample a different reply.
    }
    throw new Error('The judge gave no usable verdict after 8 tries.')
  })
}

const gold = readFileSync(file(`${questionSet}.jsonl`), 'utf8').trim().split('\n').map((line) => JSON.parse(line))
const health = await (await fetch(`${API}/healthz`)).json()
const promptSource = ['generate', 'retrieve'].map((name) => readFileSync(file(`../app/${name}.py`), 'utf8'))

if (!retrievalOnly && !process.env.GROQ_API_KEY) {
  console.error('Set GROQ_API_KEY, or pass --retrieval-only.')
  process.exit(2)
}

const rows = []
for (const { question, expected_source_url: expected } of gold) {
  const hits = await api('/search', { question })
  const row = {
    question,
    expected,
    score: hits[0].score,
    hit: hits.slice(0, 3).some((hit) => hit.source_url === expected),
  }
  if (!retrievalOnly) {
    const context = hits.map((hit) => hit.body)
    row.reply = await cached(['ask', API, health, promptSource, question, context], () => ask(question))
    if (row.reply.answered) {
      row.cited = row.reply.citations.some((c) => c.url === expected)
      row.claims = splitClaims(row.reply.answer)
      row.supported = row.claims.length ? await judge(health.model, row.claims, row.reply.context) : []
    }
    console.error(`${rows.length + 1}/${gold.length} ${row.reply.outcome.padEnd(12)} ${question}`)
  }
  rows.push(row)
}

const share = (list, test) => (list.length ? list.filter(test).length / list.length : 0)
const percent = (x) => `${(x * 100).toFixed(1)}%`
const answerable = rows.filter((row) => row.expected)
const unanswerable = rows.filter((row) => !row.expected)

const scores = { 'hit@3': share(answerable, (row) => row.hit) }
if (!retrievalOnly) {
  scores.groundedness = share(rows.flatMap((row) => row.supported ?? []), Boolean)
  scores.fallback_accuracy = share(unanswerable, (row) => !row.reply.answered)
}

console.log(`\nQuestions: ${questionSet}   Model: ${health.model}   Threshold: ${health.threshold}\n`)
for (const [name, value] of Object.entries(scores)) {
  const pass = value >= TARGETS[name]
  console.log(`${pass ? 'PASS' : 'FAIL'}  ${name.padEnd(18)} ${percent(value).padStart(6)}  (target ${percent(TARGETS[name])})`)
}
if (!retrievalOnly) {
  // The judge sees every article the model saw, so it can't notice a wrong citation. This does.
  const answered = answerable.filter((row) => row.reply.answered)
  console.log(`      citation_accuracy  ${percent(share(answered, (row) => row.cited)).padStart(6)}  (answers citing the expected article)`)
  // Not a target, but it catches a bot that scores well by refusing everything.
  console.log(`      answer_rate        ${percent(share(answerable, (row) => row.reply.answered)).padStart(6)}  (answerable questions answered)`)
}

console.log('\nThreshold   answerable kept   unanswerable stopped before the LLM')
for (let t = 0.2; t < 0.56; t += 0.05) {
  const kept = answerable.filter((row) => row.score >= t).length
  const stopped = unanswerable.filter((row) => row.score < t).length
  console.log(`${t.toFixed(2).padStart(9)}   ${`${kept}/${answerable.length}`.padStart(15)}   ${`${stopped}/${unanswerable.length}`.padStart(7)}`)
}

const problems = rows.flatMap((row) => [
  ...(row.expected && !row.hit ? [`retrieval miss (top score ${row.score.toFixed(2)}): ${row.question}`] : []),
  ...(row.reply && row.expected && !row.reply.answered ? [`not answered (${row.reply.outcome}, top score ${row.score.toFixed(2)}): ${row.question}`] : []),
  ...(row.reply && !row.expected && row.reply.answered ? [`should have fallen back: ${row.question}`] : []),
  ...(row.supported ?? []).flatMap((ok, i) => (ok ? [] : [`unsupported claim: "${row.claims[i]}" (${row.question})`])),
])
if (problems.length) console.log(`\nTo look at:\n  ${problems.join('\n  ')}`)

process.exitCode = Object.entries(scores).some(([name, value]) => value < TARGETS[name]) ? 1 : 0
