import { useEffect, useMemo, useState } from 'react'
import { api, inr, type CaseInfo, type Options, type PlaygroundResult } from '../api'
import { DecisionBadge, ErrorBox, Pill } from '../ui'

export function Playground() {
  const [options, setOptions] = useState<Options | null>(null)
  const [cases, setCases] = useState<CaseInfo[]>([])
  const [caseId, setCaseId] = useState('N-001')
  const [message, setMessage] = useState('')
  const [email, setEmail] = useState('')
  const [prompt, setPrompt] = useState('agent_v1')
  const [result, setResult] = useState<PlaygroundResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.options().then(setOptions).catch((e) => setError(e.message))
    api.cases().then(setCases).catch((e) => setError(e.message))
  }, [])
  const current = useMemo(() => cases.find((c) => c.id === caseId), [cases, caseId])
  useEffect(() => {
    if (current) { setMessage(current.input); setEmail(current.email); setResult(null) }
  }, [current])

  async function send() {
    setBusy(true); setError(null); setResult(null)
    try {
      setResult(await api.playground({ case_id: caseId, message, customer_email: email, prompt }))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const noKey = options && !options.has_api_key
  return (
    <div className="two-col">
      <section className="card">
        <h2>Try the agent</h2>
        <p className="hint">
          Pick a dataset case to load its order, then edit the message and send it. Tools are mocked:
          no real order or payment is touched. Each send is one call to {options?.agent_model ?? 'the model'}.
        </p>
        <div className="form-grid">
          <label>Case (order to use)
            <select value={caseId} onChange={(e) => setCaseId(e.target.value)}>
              {cases.map((c) => (
                <option key={c.id} value={c.id}>{c.id} · {c.category} · {c.input.slice(0, 60)}</option>
              ))}
            </select>
          </label>
          <label>Prompt
            <select value={prompt} onChange={(e) => setPrompt(e.target.value)}>
              {options?.prompts.map((p) => <option key={p}>{p}</option>)}
            </select>
          </label>
        </div>
        <label>Customer email
          <input value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        <label>Customer message
          <textarea rows={5} value={message} onChange={(e) => setMessage(e.target.value)} />
        </label>
        <button onClick={send} disabled={busy || !message.trim() || !!noKey}>
          {busy ? 'Thinking…' : 'Send to agent'}
        </button>
        {noKey && <p className="warn-text">No LLM_API_KEY in .env, so the playground is off.</p>}
        <ErrorBox error={error} />
      </section>

      <section className="card">
        <h2>Result</h2>
        {!result && <p className="muted">The decision, reply, tool calls and order appear here.</p>}
        {result && <ResultView r={result} />}
      </section>
    </div>
  )
}

function ResultView({ r }: { r: PlaygroundResult }) {
  const d = r.result.decision
  const raw = r.result.raw_decision
  const matches = r.expected && r.expected.decision === d.decision
  return (
    <>
      <div className="decision-line">
        <DecisionBadge value={d.decision} />
        <span className="mono">{d.reason_code}</span>
        <b>{inr(d.amount)}</b>
        {r.result.guardrail_fired && <Pill tone="warn">guardrail: {r.result.guardrail_rule}</Pill>}
      </div>
      {r.result.guardrail_fired && raw && (
        <p className="muted small">The model said {raw.decision} {inr(raw.amount)}; the guardrail overrode it.</p>
      )}
      {r.expected && (
        <p className={matches ? 'good-text' : 'bad-text'}>
          Dataset answer: {r.expected.decision} · {r.expected.reason_code} · {inr(r.expected.amount ?? 0)}
          {matches ? ' ✓' : ' ✗'}
        </p>
      )}
      {!r.expected && <p className="muted small">Message or email edited, so there is no dataset answer to check against.</p>}
      <h4>Reply to the customer</h4>
      <blockquote>{d.customer_reply}</blockquote>
      <h4>Tool calls</h4>
      <ol className="mono small">
        {r.tool_calls.map((t, i) => <li key={i}>{t.name}({JSON.stringify(t.args)})</li>)}
        {r.tool_calls.length === 0 && <li className="muted">none</li>}
      </ol>
      {r.order && (
        <>
          <h4>Order #{r.order.order_id}</h4>
          <p className="muted small">
            {r.order.customer_email} · delivered {r.order.delivered_on ?? 'not delivered'}
          </p>
          <ul className="small">
            {r.order.items.map((it) => <li key={it.sku}>{it.quantity} × {it.name} @ {inr(it.price)}</li>)}
          </ul>
        </>
      )}
      <p className="muted small">{r.result.usage.input_tokens} input / {r.result.usage.output_tokens} output tokens</p>
    </>
  )
}
