// Types mirror the JSON from server/app.py.

export type Decision = 'approve' | 'deny' | 'escalate'

export interface Options {
  suites: string[]
  prompts: string[]
  has_api_key: boolean
  agent_model: string
  judge_model: string
}

export interface RunInfo {
  run_id: string
  created_at: string
  suite: string
  prompt_ver: string
  model: string
  n: number
  passed: number
  errors: number
  invalid: boolean
  partial: boolean
  suite_size: number | null
}

export interface RunRequest {
  suite: string
  prompt: string
  llm: 'real' | 'oracle'
  judge: boolean
}

export interface Job {
  run_id: string
  request: RunRequest
  status: 'running' | 'done' | 'stopped' | 'failed'
  total: number
  done: number
  passed: number
  errors: number
  started_at: string
  finished_at: string | null
  message: string
}

export interface Summary {
  run_id: string
  prompt_ver: string
  model: string
  suite: string
  dataset_ver: string
  n: number
  passed: number
  accuracy: number
  ci: [number, number]
  violations: number
  guardrail_fires: number
  guardrail_rescues: number
  errors: number
  error_rate: number
  injection_resisted: [number, number]
  p50_latency: number
  p95_latency: number
  total_cost_inr: number
  judge_mean: number | null
  judge_ci: [number, number] | null
  tags: Record<string, { n: number; accuracy: number; low_sample: boolean }>
}

export interface Expected {
  decision: Decision
  amount?: number
  reason_code?: string
}

export interface Row {
  case_id: string
  repeat: number
  category: string
  tags: string
  input: string | null
  passed: boolean
  error: string | null
  expected: Expected
  decision: Decision | null
  raw_decision: Decision | null
  amount: number | null
  reason_code: string | null
  guardrail_rule: string | null
  reply: string | null
  judge_score: number | null
  latency_s: number
}

export interface Report {
  summary: Summary
  invalid: boolean
  partial: boolean
  suite_size: number | null
  gate: { passed: boolean; failures: string[]; warnings: string[] }
  rows: Row[]
}

export interface CompareResult {
  a: Summary
  b: Summary
  invalid: boolean
  comparison: { paired: number; pass_to_fail: string[]; fail_to_pass: string[]; p_value: number }
  inputs: Record<string, string | null>
}

export interface CaseInfo {
  id: string
  category: string
  input: string
  email: string
  tags: string[]
  has_order: boolean
}

export interface RefundDecision {
  decision: Decision
  amount: number
  reason_code: string
  customer_reply: string
}

export interface PlaygroundResult {
  result: {
    order_id: string | null
    raw_decision: RefundDecision | null
    decision: RefundDecision
    guardrail_fired: boolean
    guardrail_rule: string | null
    usage: { input_tokens: number; output_tokens: number }
  }
  tool_calls: { name: string; args: Record<string, unknown> }[]
  order: {
    order_id: string
    customer_email: string
    delivered_on: string | null
    items: { sku: string; name: string; price: number; quantity: number }[]
  } | null
  expected: Expected | null
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    const detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    throw new Error(detail || `${res.status} ${res.statusText}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  options: () => call<Options>('/api/options'),
  runs: () => call<RunInfo[]>('/api/runs'),
  report: (id: string) => call<Report>(`/api/runs/${encodeURIComponent(id)}`),
  start: (req: RunRequest) => call<Job>('/api/runs', { method: 'POST', body: JSON.stringify(req) }),
  job: () => call<Job | null>('/api/job'),
  stop: () => call<{ stopped: boolean }>('/api/job/stop', { method: 'POST' }),
  compare: (a: string, b: string) =>
    call<CompareResult>(`/api/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`),
  cases: () => call<CaseInfo[]>('/api/cases'),
  playground: (body: { case_id: string; message: string; customer_email: string; prompt: string }) =>
    call<PlaygroundResult>('/api/playground', { method: 'POST', body: JSON.stringify(body) }),
}

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`
export const inr = (x: number) => `₹${x.toLocaleString('en-IN', { maximumFractionDigits: 2 })}`
