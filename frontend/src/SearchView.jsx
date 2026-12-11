import { useRef, useState } from 'react'
import { api, userId } from './api.js'

const MODALITIES = ['text', 'pdf', 'image', 'audio']
const EXAMPLES = [
  'Find the image showing a red car near a building',
  'Where does this document discuss database indexing?',
  'how do I make lookups in a big table faster',
  'combining keyword and semantic search',
]

export function ModalityTag({ m }) {
  return <span className={`tag tag-${m}`}><span className="dot" aria-hidden />{m}</span>
}

function Highlight({ text, terms }) {
  if (!terms?.length) return text
  const re = new RegExp(`\\b(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})`, 'gi')
  return text.split(re).map((part, i) => (i % 2 ? <mark key={i}>{part}</mark> : part))
}

function Signals({ signals }) {
  const names = { bm25: 'BM25', dense: 'Dense', clip: 'CLIP', rerank: 'Rerank' }
  return (
    <div className="signals">
      {Object.entries(signals).map(([k, v]) => (
        <span key={k} className="signal" title={`${names[k] ?? k} score ${v.score}`}>
          {names[k] ?? k}{v.rank ? ` #${v.rank}` : ''} <b>{v.score}</b>
        </span>
      ))}
    </div>
  )
}

function Result({ r, rank, queryId, vote, onVote }) {
  const open = () => api.click({ chunk_id: r.chunk_id, rank, query_id: queryId, user_id: userId() })
  return (
    <li className={`result result-${r.modality}`}>
      {r.modality === 'image' && r.media_url && (
        <a href={r.media_url} target="_blank" rel="noreferrer" onClick={open} className="thumb">
          <img src={r.media_url} alt={r.title} loading="lazy" />
        </a>
      )}
      <div className="result-body">
        <div className="result-head">
          <span className="rank">{rank}</span>
          <ModalityTag m={r.modality} />
          <a className="title" href={r.media_url ?? '#'} target="_blank" rel="noreferrer" onClick={open}>
            {r.title}
          </a>
        </div>
        <div className="citation">{r.citation}</div>
        {r.modality === 'audio' && r.media_url && (
          <audio controls preload="none" src={r.media_url} onPlay={open} />
        )}
        <p className="snippet"><Highlight text={r.snippet} terms={r.highlight_terms} /></p>
        <div className="result-foot">
          <Signals signals={r.signals} />
          <div className="votes" role="group" aria-label="Relevance feedback">
            <button className={vote === 1 ? 'vote on' : 'vote'} aria-pressed={vote === 1}
              onClick={() => onVote(r.chunk_id, vote === 1 ? 0 : 1)} title="Relevant">▲ Relevant</button>
            <button className={vote === -1 ? 'vote on neg' : 'vote'} aria-pressed={vote === -1}
              onClick={() => onVote(r.chunk_id, vote === -1 ? 0 : -1)} title="Not relevant">▼ Not relevant</button>
          </div>
        </div>
      </div>
    </li>
  )
}

export default function SearchView({ stats }) {
  const [query, setQuery] = useState('')
  const [mods, setMods] = useState([])
  const [mode, setMode] = useState('hybrid')
  const [rerank, setRerank] = useState(true)
  const [personalize, setPersonalize] = useState(true)
  const [data, setData] = useState(null)
  const [votes, setVotes] = useState({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const fileRef = useRef()

  const run = async (q = query) => {
    if (!q.trim()) return
    setBusy(true)
    setError(null)
    try {
      setData(await api.search({ query: q, k: 10, modalities: mods, mode, rerank, user_id: userId(), personalize }))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  const byImage = async (file) => {
    if (!file) return
    setBusy(true)
    setError(null)
    try {
      setData(await api.searchByImage(file))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
      fileRef.current.value = ''
    }
  }

  const vote = async (chunkId, label) => {
    setVotes((v) => ({ ...v, [chunkId]: label }))
    try {
      await api.feedback({ user_id: userId(), chunk_id: chunkId, label, query_id: data?.query_id })
    } catch (e) {
      setError(e.message)
    }
  }

  const toggle = (m) => setMods((cur) => (cur.includes(m) ? cur.filter((x) => x !== m) : [...cur, m]))

  return (
    <section className="search">
      <form className="searchbar" onSubmit={(e) => { e.preventDefault(); run() }}>
        <input value={query} onChange={(e) => setQuery(e.target.value)} autoFocus aria-label="Search query"
          placeholder="Ask anything: “Find the image showing a red car near a building”" />
        <button type="submit" className="primary" disabled={busy}>{busy ? 'Searching…' : 'Search'}</button>
        <button type="button" className="secondary" onClick={() => fileRef.current.click()}
          disabled={!stats?.models?.clip} title={stats?.models?.clip ? 'Find visually similar images' : 'Needs the CLIP model'}>
          Search by image
        </button>
        <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => byImage(e.target.files[0])} />
      </form>

      <div className="controls">
        <div className="chips" role="group" aria-label="Filter by type">
          {MODALITIES.map((m) => (
            <button key={m} className={mods.includes(m) ? 'chip on' : 'chip'} aria-pressed={mods.includes(m)}
              onClick={() => toggle(m)}>{m}</button>
          ))}
        </div>
        <label>Retrieval
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="hybrid">Hybrid (BM25 + vectors)</option>
            <option value="bm25">BM25 only</option>
            <option value="dense">Vectors only</option>
          </select>
        </label>
        <label><input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} /> Rerank</label>
        <label><input type="checkbox" checked={personalize} onChange={(e) => setPersonalize(e.target.checked)} /> Personalize</label>
      </div>

      {error && <div className="error" role="alert">{error}</div>}

      {!data && (
        <div className="examples">
          <span>Try:</span>
          {EXAMPLES.map((q) => (
            <button key={q} className="link" onClick={() => { setQuery(q); run(q) }}>{q}</button>
          ))}
        </div>
      )}

      {data && (
        <>
          <div className="meta">
            {data.results.length} results · {data.timings_ms.total} ms
            {Object.entries(data.timings_ms).filter(([k]) => k !== 'total').map(([k, v]) => (
              <span key={k} className="timing">{k} {v} ms</span>
            ))}
          </div>
          {data.results.length === 0 ? (
            <div className="empty">No results for “{data.query}”. This query is logged as a zero-result query in Analytics.</div>
          ) : (
            <ol className="results">
              {data.results.map((r, i) => (
                <Result key={r.chunk_id} r={r} rank={i + 1} queryId={data.query_id}
                  vote={votes[r.chunk_id] ?? 0} onVote={vote} />
              ))}
            </ol>
          )}
        </>
      )}
    </section>
  )
}
