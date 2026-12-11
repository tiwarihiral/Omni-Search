import { useEffect, useState } from 'react'
import { api } from './api.js'
import SearchView from './SearchView.jsx'
import LibraryView from './LibraryView.jsx'
import AnalyticsView from './AnalyticsView.jsx'

const TABS = [
  ['search', 'Search'],
  ['library', 'Library'],
  ['analytics', 'Analytics'],
]

export default function App() {
  const [tab, setTab] = useState('search')
  const [stats, setStats] = useState(null)

  const refreshStats = () => api.stats().then(setStats).catch(() => setStats(null))
  useEffect(() => { refreshStats() }, [])

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden>◎</span> OmniSearch
        </div>
        <nav role="tablist">
          {TABS.map(([id, label]) => (
            <button key={id} role="tab" aria-selected={tab === id}
              className={tab === id ? 'tab active' : 'tab'} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
        <div className="engine-info" title={stats ? JSON.stringify(stats.models) : ''}>
          {stats
            ? `${stats.documents} docs · ${Object.values(stats.chunks_by_modality).reduce((a, b) => a + b, 0)} chunks`
            : 'API offline'}
        </div>
      </header>
      <main>
        {tab === 'search' && <SearchView stats={stats} />}
        {tab === 'library' && <LibraryView onChange={refreshStats} />}
        {tab === 'analytics' && <AnalyticsView />}
      </main>
    </div>
  )
}
