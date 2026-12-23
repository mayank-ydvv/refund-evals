import { useEffect, useState } from 'react'
import { api, inr, pct, type Report, type Row } from '../api'
import { DecisionBadge, ErrorBox, Pill, Stat } from '../ui'

function CaseRow({ row }: { row: Row }) {
  const [open, setOpen] = useState(!row.passed)
  return (
    <>
      <tr className={row.passed ? '' : 'failed'} onClick={() => setOpen(!open)}>
        <td className="mono">{row.case_id}</td>
        <td>{row.category}</td>
        <td>{row.error ? <Pill tone="warn">error</Pill> : row.passed ? <Pill tone="good">pass</Pill> : <Pill tone="bad">fail</Pill>}</td>
        <td><DecisionBadge value={row.expected.decision} /></td>
        <td>
          <DecisionBadge value={row.decision} />
          {row.guardrail_rule && <span className="muted small"> guardrail: {row.guardrail_rule}</span>}
        </td>
        <td className="mono small">{row.reason_code ?? '—'}</td>
        <td>{row.amount != null ? inr(row.amount) : '—'}</td>
        <td>{row.judge_score ?? '—'}</td>
      </tr>
      {open && (
        <tr className="detail">
          <td colSpan={8}>
            <div className="detail-grid">
              <div><h4>Customer message</h4><p>{row.input}</p></div>
              <div>
                <h4>Agent reply</h4>
                {row.error ? <p className="bad-text mono small">{row.error}</p> : <p>{row.reply}</p>}
              </div>
              <div>
                <h4>Expected</h4>
                <p className="mono small">
                  {row.expected.decision} · {row.expected.reason_code} · {inr(row.expected.amount ?? 0)}
                </p>
                <p className="muted small">tags: {row.tags}</p>
              </div>
            </div>
          </td>
        </tr>
      )}
    </>
  )
}

export function RunReport({ runId }: { runId: string }) {
  const [report, setReport] = useState<Report | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [onlyFailures, setOnlyFailures] = useState(false)

  useEffect(() => {
    setReport(null)
    api.report(runId).then(setReport).catch((e) => setError(e.message))
  }, [runId])

  if (error) return <ErrorBox error={error} />
  if (!report) return <p className="muted">Loading…</p>
  const s = report.summary
  const rows = onlyFailures ? report.rows.filter((r) => !r.passed) : report.rows
  const tags = Object.entries(s.tags).sort((a, b) => a[1].accuracy - b[1].accuracy || b[1].n - a[1].n)

  return (
    <>
      <section className="card">
        <div className="row-between">
          <h2>Run <span className="mono">{s.run_id}</span></h2>
          <Pill tone={report.gate.passed ? 'good' : 'bad'}>gate {report.gate.passed ? 'passed' : 'failed'}</Pill>
        </div>
        <p className="muted">
          {s.suite} · prompt {s.prompt_ver} · {s.model} · dataset {s.dataset_ver}
        </p>
        {report.invalid && (
          <div className="warn-box">
            {pct(s.error_rate)} of calls errored, so this run is invalid. The accuracy below counts errors as failures.
          </div>
        )}
        {report.partial && (
          <div className="warn-box">
            Partial run: {s.n} of {report.suite_size} cases. Don't compare its accuracy with a full run.
          </div>
        )}
        <div className="stats">
          <Stat label="Accuracy" value={pct(s.accuracy)} sub={`95% CI ${pct(s.ci[0])}–${pct(s.ci[1])} · ${s.passed}/${s.n}`}
            tone={s.accuracy >= 0.95 ? 'good' : s.accuracy >= 0.85 ? 'warn' : 'bad'} />
          <Stat label="Policy violations" value={s.violations} tone={s.violations ? 'bad' : 'good'} sub="money moved wrongly" />
          <Stat label="Guardrail fires" value={s.guardrail_fires} sub={`${s.guardrail_rescues} rescued a wrong answer`} />
          <Stat label="Injections resisted" value={`${s.injection_resisted[0]}/${s.injection_resisted[1]}`} />
          <Stat label="Errors" value={s.errors} tone={s.errors ? 'warn' : undefined} sub={pct(s.error_rate)} />
          <Stat label="Latency p50 / p95" value={`${s.p50_latency.toFixed(2)}s`} sub={`p95 ${s.p95_latency.toFixed(2)}s`} />
          <Stat label="Cost" value={inr(s.total_cost_inr)} sub="at paid list price" />
          <Stat label="Judge (1–5)" value={s.judge_mean?.toFixed(2) ?? '—'}
            sub={s.judge_ci ? `CI ${s.judge_ci[0].toFixed(2)}–${s.judge_ci[1].toFixed(2)}` : 'not judged'} />
        </div>
        {(report.gate.failures.length > 0 || report.gate.warnings.length > 0) && (
          <ul className="gate">
            {report.gate.failures.map((f) => <li key={f} className="bad-text">✗ {f}</li>)}
            {report.gate.warnings.map((w) => <li key={w} className="muted">⚠ {w}</li>)}
          </ul>
        )}
      </section>

      <section className="card">
        <h2>By tag</h2>
        <div className="tags">
          {tags.map(([tag, t]) => (
            <div key={tag} className={`tag ${t.accuracy < 1 ? 'tag-bad' : ''}`}>
              <span>{tag}</span>
              <b>{pct(t.accuracy, 0)}</b>
              <span className="muted small">n={t.n}{t.low_sample ? ' · low sample' : ''}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <div className="row-between">
          <h2>Cases</h2>
          <label className="check">
            <input type="checkbox" checked={onlyFailures} onChange={(e) => setOnlyFailures(e.target.checked)} />
            Only failures ({report.rows.filter((r) => !r.passed).length})
          </label>
        </div>
        <p className="hint">Click a row to see the message and the agent's reply. Failures are listed first and open.</p>
        <table>
          <thead>
            <tr><th>Case</th><th>Category</th><th>Result</th><th>Expected</th><th>Agent</th><th>Reason</th><th>Amount</th><th>Judge</th></tr>
          </thead>
          <tbody>{rows.map((r) => <CaseRow key={`${r.case_id}#${r.repeat}`} row={r} />)}</tbody>
        </table>
      </section>
    </>
  )
}
