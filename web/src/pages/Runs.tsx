import { useCallback, useEffect, useState } from 'react'
import { api, pct, type Job, type Options, type RunInfo, type RunRequest } from '../api'
import { ErrorBox, Pill, runLink } from '../ui'

const SUITE_HINT: Record<string, string> = {
  smoke: '15 cases · about 1 min',
  main: '80 cases · about 6 min',
  holdout: '20 cases · about 2 min',
}

function NewRun({ options, job, onStarted }: { options: Options; job: Job | null; onStarted: () => void }) {
  const [req, setReq] = useState<RunRequest>({ suite: 'smoke', prompt: 'agent_v1', llm: 'oracle', judge: false })
  const [error, setError] = useState<string | null>(null)
  const running = job?.status === 'running'
  const set = <K extends keyof RunRequest>(k: K, v: RunRequest[K]) => setReq({ ...req, [k]: v })

  async function start() {
    setError(null)
    try {
      await api.start(req)
      onStarted()
    } catch (e) {
      setError((e as Error).message)
    }
  }

  return (
    <section className="card">
      <h2>New eval run</h2>
      <div className="form-grid">
        <label>Suite
          <select value={req.suite} onChange={(e) => set('suite', e.target.value)}>
            {options.suites.map((s) => <option key={s} value={s}>{s} — {SUITE_HINT[s]}</option>)}
          </select>
        </label>
        <label>Prompt
          <select value={req.prompt} onChange={(e) => set('prompt', e.target.value)}>
            {options.prompts.map((p) => <option key={p}>{p}</option>)}
          </select>
        </label>
        <label>Model
          <select value={req.llm} onChange={(e) => set('llm', e.target.value as RunRequest['llm'])}>
            <option value="oracle">Oracle (free, instant: checks the pipeline)</option>
            <option value="real" disabled={!options.has_api_key}>
              Real: {options.agent_model}{options.has_api_key ? '' : ' (no API key in .env)'}
            </option>
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={req.judge} onChange={(e) => set('judge', e.target.checked)} />
          Grade replies with the LLM judge ({options.judge_model})
        </label>
      </div>
      <p className="hint">
        Real runs use the free Gemini quota. One run at a time; a run stops by itself if many calls fail.
      </p>
      <button onClick={start} disabled={running}>{running ? 'A run is in progress…' : 'Start run'}</button>
      <ErrorBox error={error} />
    </section>
  )
}

function Progress({ job, onStop }: { job: Job; onStop: () => void }) {
  const share = job.total ? job.done / job.total : 0
  const tone = job.status === 'done' ? 'good' : job.status === 'running' ? undefined : 'bad'
  return (
    <section className="card">
      <div className="row-between">
        <h2>Run {runLink(job.run_id)}</h2>
        <Pill tone={tone}>{job.status}</Pill>
      </div>
      <p className="muted">
        {job.request.suite} · {job.request.prompt} · {job.request.llm === 'real' ? 'real model' : 'oracle'}
        {job.request.judge ? ' · judged' : ''}
      </p>
      <div className="bar"><div style={{ width: pct(share, 0) }} /></div>
      <p>
        {job.done}/{job.total} done · {job.passed} passed · {job.errors} errors
      </p>
      {job.message && <p className={job.status === 'done' ? 'muted' : 'warn-text'}>{job.message}</p>}
      {job.status === 'running'
        ? <button className="secondary" onClick={onStop}>Stop</button>
        : <a className="button" href={`#/runs/${job.run_id}`}>Open report</a>}
    </section>
  )
}

function RunsTable({ runs }: { runs: RunInfo[] }) {
  const [picked, setPicked] = useState<string[]>([])
  const toggle = (id: string) =>
    setPicked(picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id].slice(-2))
  return (
    <section className="card">
      <div className="row-between">
        <h2>Past runs</h2>
        <a
          className={`button ${picked.length === 2 ? '' : 'disabled'}`}
          href={picked.length === 2 ? `#/compare?a=${picked[0]}&b=${picked[1]}` : undefined}
        >
          Compare selected ({picked.length}/2)
        </a>
      </div>
      <table>
        <thead>
          <tr><th></th><th>Run</th><th>When</th><th>Suite</th><th>Prompt</th><th>Model</th><th>Accuracy</th><th>Errors</th></tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.run_id}>
              <td><input type="checkbox" checked={picked.includes(r.run_id)} onChange={() => toggle(r.run_id)} /></td>
              <td>{runLink(r.run_id)}</td>
              <td className="muted">{new Date(r.created_at).toLocaleString()}</td>
              <td>{r.suite}</td>
              <td>{r.prompt_ver}</td>
              <td className="muted">{r.model}</td>
              <td>
                {r.invalid
                  ? <Pill tone="warn">invalid</Pill>
                  : <>{pct(r.passed / r.n)} <span className="muted">({r.passed}/{r.n})</span></>}
                {r.partial && <> <Pill tone="warn">{`partial ${r.n}/${r.suite_size}`}</Pill></>}
              </td>
              <td className={r.errors ? 'bad-text' : 'muted'}>{r.errors}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {runs.length === 0 && <p className="muted">No runs yet. Start one above.</p>}
      <p className="hint">“Invalid” = more than 5% of calls errored (usually the API quota), so the accuracy means nothing. “Partial” = the run was stopped early or covered only one tag.</p>
    </section>
  )
}

export function Runs() {
  const [options, setOptions] = useState<Options | null>(null)
  const [runs, setRuns] = useState<RunInfo[]>([])
  const [job, setJob] = useState<Job | null>(null)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [j, r] = await Promise.all([api.job(), api.runs()])
      setJob(j)
      setRuns(r)
    } catch (e) {
      setError((e as Error).message)
    }
  }, [])

  useEffect(() => {
    api.options().then(setOptions).catch((e) => setError(e.message))
    refresh()
  }, [refresh])

  useEffect(() => {
    if (job?.status !== 'running') return
    const t = setInterval(refresh, 1000)
    return () => clearInterval(t)
  }, [job?.status, refresh])

  return (
    <>
      <ErrorBox error={error} />
      {options && <NewRun options={options} job={job} onStarted={refresh} />}
      {job && <Progress job={job} onStop={() => api.stop().then(refresh)} />}
      <RunsTable runs={runs} />
    </>
  )
}
