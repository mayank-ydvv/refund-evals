import { useEffect, useState } from 'react'
import { Runs } from './pages/Runs'
import { RunReport } from './pages/RunReport'
import { Compare } from './pages/Compare'
import { Playground } from './pages/Playground'

// Hash routes: #/ (runs), #/runs/<id>, #/compare?a=&b=, #/playground
function useHash(): string {
  const [hash, setHash] = useState(window.location.hash.slice(1) || '/')
  useEffect(() => {
    const on = () => setHash(window.location.hash.slice(1) || '/')
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  return hash
}

const NAV = [
  { href: '#/', label: 'Runs', match: (p: string) => p === '/' || p.startsWith('/runs') },
  { href: '#/compare', label: 'Compare', match: (p: string) => p.startsWith('/compare') },
  { href: '#/playground', label: 'Playground', match: (p: string) => p.startsWith('/playground') },
]

export default function App() {
  const hash = useHash()
  const [path, query = ''] = hash.split('?')
  const params = new URLSearchParams(query)

  let page
  if (path.startsWith('/runs/')) page = <RunReport runId={decodeURIComponent(path.slice(6))} />
  else if (path === '/compare') page = <Compare a={params.get('a') ?? ''} b={params.get('b') ?? ''} />
  else if (path === '/playground') page = <Playground />
  else page = <Runs />

  return (
    <>
      <header className="topbar">
        <a href="#/" className="brand">Refund evals</a>
        <nav>
          {NAV.map((n) => (
            <a key={n.href} href={n.href} className={n.match(path) ? 'active' : ''}>{n.label}</a>
          ))}
        </nav>
      </header>
      <main>{page}</main>
    </>
  )
}
