async function post(path, body) {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  // The API's own 503 carries a handoff to show. A proxy's 503 is HTML and is a real failure.
  const isHandoff = response.status === 503 && response.headers.get('content-type')?.includes('json')
  if (!response.ok && !isHandoff) throw new Error(`${path} returned ${response.status}`)
  return response
}

export const ask = async (question) => (await post('/ask', { question })).json()

export const sendFeedback = (query_id, vote, note) => post('/feedback', { query_id, vote, note })
