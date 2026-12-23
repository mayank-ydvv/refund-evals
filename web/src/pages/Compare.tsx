import { useEffect, useState } from 'react'
import { api, inr, pct, type CompareResult, type RunInfo, type Summary } from '../api'
import { ErrorBox, Pill, runLink } from '../ui'

function RunPicker({ label, value, runs, onChange }: {
  label: string
  value: string
  runs: RunInfo[]
  onChange: (v: string) => void
}) {
  return (
    <label>{label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">Pick a run…</option>
        {runs.map((r) => (
          <option key={r.run_id} value={r.run_id}>
            {r.run_id} · {r.suite} · {r.prompt_ver} · {r.invalid ? 'invalid' : pct(r.passed / r.n)}{r.partial ? ' · partial' : ''}
          </option>
        ))}
      </select>
    </label>
  )
}

function Delta({ label, a, b, fmt, higherIsBetter = true }: {
  label: string
  a: number
  b: number
  fmt: (x: number) => string
  higherIsBetter?: boolean
}) {
  const diff = b - a
  const better = higherIsBetter ? diff > 0 : diff < 0
  const tone = Math.abs(diff) < 1e-9 ? 'muted' : better ? 'good-text' : 'bad-text'
  return (
    <tr>
      <td>{label}</td><td>{fmt(a)}</td><td>{fmt(b)}</td>
      <td className={tone}>{diff > 0 ? '+' : ''}{label === 'Accuracy' ? `${(diff * 100).toFixed(1)} pts` : fmt(diff)}</td>
    </tr>
  )
}

function Metrics({ a, b }: { a: Summary; b: Summary }) {
  return (
    <table className="narrow">
      <thead><tr><th></th><th>A</th><th>B</th><th>B − A</th></tr></thead>
      <tbody>
        <Delta label="Accuracy" a={a.accuracy} b={b.accuracy} fmt={(x) => pct(x)} />
        <Delta label="Violations" a={a.violations} b={b.violations} fmt={String} higherIsBetter={false} />
        <Delta label="Errors" a={a.errors} b={b.errors} fmt={String} higherIsBetter={false} />
        <Delta label="Cost" a={a.total_cost_inr} b={b.total_cost_inr} fmt={inr} higherIsBetter={false} />
        <Delta label="p95 latency (s)" a={a.p95_latency} b={b.p95_latency} fmt={(x) => x.toFixed(2)} higherIsBetter={false} />
      </tbody>
    </table>
  )
}

function verdict(c: CompareResult) {
  const { pass_to_fail, fail_to_pass, p_value } = c.comparison
  if (c.invalid) return 'Not a fair comparison: errors count as failures, so these numbers mostly measure the errors.'
  if (c.a.suite !== c.b.suite || c.a.dataset_ver !== c.b.dataset_ver)
    return 'Different suites or dataset versions: only the shared cases are paired.'
  if (!pass_to_fail.length && !fail_to_pass.length) return 'No case changed result.'
  const sig = p_value < 0.05 ? 'a real difference (p < 0.05)' : 'could be noise (p ≥ 0.05)'
  return `${fail_to_pass.length} case(s) fixed, ${pass_to_fail.length} broken: ${sig}.`
}

export function Compare({ a, b }: { a: string; b: string }) {
  const [runs, setRuns] = useState<RunInfo[]>([])
  const [result, setResult] = useState<CompareResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => { api.runs().then(setRuns).catch((e) => setError(e.message)) }, [])
  useEffect(() => {
    setResult(null)
    setError(null)
    if (a && b) api.compare(a, b).then(setResult).catch((e) => setError(e.message))
  }, [a, b])

  const go = (na: string, nb: string) => { window.location.hash = `/compare?a=${na}&b=${nb}` }

  return (
    <>
      <section className="card">
        <h2>Compare two runs</h2>
        <p className="hint">Pick the older run as A and the new one as B, e.g. two prompts on the same suite.</p>
        <div className="form-grid">
          <RunPicker label="Run A (before)" value={a} runs={runs} onChange={(v) => go(v, b)} />
          <RunPicker label="Run B (after)" value={b} runs={runs} onChange={(v) => go(a, v)} />
        </div>
      </section>
      <ErrorBox error={error} />
      {result && (
        <section className="card">
          <div className="row-between">
            <h2>{runLink(result.a.run_id)} → {runLink(result.b.run_id)}</h2>
            <Pill tone={result.comparison.p_value < 0.05 ? 'warn' : 'muted'}>
              McNemar p = {result.comparison.p_value.toFixed(3)}
            </Pill>
          </div>
          {result.invalid && <div className="warn-box">One of these runs is invalid (too many errors): don't trust this comparison.</div>}
          <p><b>{verdict(result)}</b> <span className="muted">{result.comparison.paired} paired results.</span></p>
          <Metrics a={result.a} b={result.b} />
          <div className="flips">
            <FlipList title="Broken in B (pass → fail)" ids={result.comparison.pass_to_fail} inputs={result.inputs} tone="bad" />
            <FlipList title="Fixed in B (fail → pass)" ids={result.comparison.fail_to_pass} inputs={result.inputs} tone="good" />
          </div>
        </section>
      )}
    </>
  )
}

function FlipList({ title, ids, inputs, tone }: {
  title: string
  ids: string[]
  inputs: Record<string, string | null>
  tone: 'good' | 'bad'
}) {
  return (
    <div>
      <h3 className={`${tone}-text`}>{title}: {ids.length}</h3>
      {ids.length === 0 && <p className="muted">none</p>}
      <ul className="flip-list">
        {ids.map((id) => (
          <li key={id}><span className="mono">{id}</span> <span className="muted">{inputs[id.split('#')[0]]}</span></li>
        ))}
      </ul>
    </div>
  )
}
