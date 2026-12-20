import type { ReactNode } from 'react'
import type { Decision } from './api'

export function Stat({ label, value, sub, tone }: {
  label: string
  value: ReactNode
  sub?: ReactNode
  tone?: 'good' | 'bad' | 'warn'
}) {
  return (
    <div className={`stat ${tone ?? ''}`}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  )
}

export function DecisionBadge({ value }: { value: Decision | null | undefined }) {
  if (!value) return <span className="badge muted">—</span>
  return <span className={`badge ${value}`}>{value}</span>
}

export function Pill({ children, tone }: { children: ReactNode; tone?: 'good' | 'bad' | 'warn' | 'muted' }) {
  return <span className={`pill ${tone ?? ''}`}>{children}</span>
}

export function ErrorBox({ error }: { error: string | null }) {
  return error ? <div className="error-box">{error}</div> : null
}

export function runLink(id: string) {
  return <a href={`#/runs/${id}`} className="mono">{id}</a>
}
