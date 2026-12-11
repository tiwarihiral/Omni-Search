import { useEffect, useState } from 'react'
import { api } from './api.js'

function Tile({ label, value, sub }) {
  return (
    <div className="tile">
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}</div>
      {sub && <div className="tile-sub">{sub}</div>}
    </div>
  )
}

const pct = (x) => (x == null ? '—' : `${(x * 100).toFixed(1)}%`)

/** Single-series bar chart with per-bar hover tooltip and a table view. */
function BarChart({ title, rows, x, y, unit = '' }) {
  const [hover, setHover] = useState(null)
  const [asTable, setAsTable] = useState(false)
  const W = 560, H = 200, P = { l: 40, r: 8, t: 10, b: 26 }
  const max = Math.max(1, ...rows.map((r) => r[y]))
  const step = (W - P.l - P.r) / Math.max(rows.length, 1)
  const bw = Math.min(40, step - 2)
  const sy = (v) => H - P.b - (v / max) * (H - P.t - P.b)
  const ticks = [0, max / 2, max].map((t) => Math.round(t * 10) / 10)

  return (
    <figure className="chart">
      <figcaption>
        <span>{title}</span>
        <button className="link" onClick={() => setAsTable(!asTable)}>{asTable ? 'Chart' : 'Table'}</button>
      </figcaption>
      {!rows.length ? <div className="muted">No data in this window.</div> : asTable ? (
        <table className="table compact">
          <thead><tr><th>{x}</th><th className="num">{y}</th></tr></thead>
          <tbody>{rows.map((r) => <tr key={r[x]}><td>{r[x]}</td><td className="num">{r[y]}{unit}</td></tr>)}</tbody>
        </table>
      ) : (
        <div className="chart-wrap">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title}>
            {ticks.map((t) => (
              <g key={t}>
                <line x1={P.l} x2={W - P.r} y1={sy(t)} y2={sy(t)} className="grid" />
                <text x={P.l - 6} y={sy(t) + 4} textAnchor="end" className="axis">{t}</text>
              </g>
            ))}
            {rows.map((r, i) => {
              const cx = P.l + i * step + step / 2
              const top = sy(r[y])
              const h = H - P.b - top
              return (
                <g key={r[x]} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                  <rect x={cx - step / 2} y={P.t} width={step} height={H - P.t - P.b} fill="transparent" />
                  {h > 0 && (
                    <path className="bar" d={`M${cx - bw / 2},${H - P.b} V${top + Math.min(4, h)}
                      Q${cx - bw / 2},${top} ${cx - bw / 2 + Math.min(4, h)},${top} H${cx + bw / 2 - Math.min(4, h)}
                      Q${cx + bw / 2},${top} ${cx + bw / 2},${top + Math.min(4, h)} V${H - P.b} Z`}
                      opacity={hover == null || hover === i ? 1 : 0.55} />
                  )}
                  {(rows.length <= 10 || i % Math.ceil(rows.length / 8) === 0) && (
                    <text x={cx} y={H - 8} textAnchor="middle" className="axis">{String(r[x]).slice(5)}</text>
                  )}
                </g>
              )
            })}
          </svg>
          {hover != null && (
            <div className="tooltip" style={{ left: `${((P.l + hover * step + step / 2) / W) * 100}%` }}>
              <b>{rows[hover][x]}</b><br />{rows[hover][y]}{unit}
            </div>
          )}
        </div>
      )}
    </figure>
  )
}

function Evaluation({ ev }) {
  if (!ev?.available) {
    return <p className="muted">No evaluation report yet. Run <code>python scripts/evaluate.py</code> in <code>backend/</code>.</p>
  }
  const cols = ['P@1', 'P@5', 'R@10', 'NDCG@5', 'NDCG@10', 'MRR', 'mean_latency_ms']
  const best = Object.fromEntries(cols.slice(0, -1).map((c) => [c, Math.max(...Object.values(ev.configs).map((m) => m[c]))]))
  return (
    <>
      <table className="table">
        <thead><tr><th>Configuration</th>{cols.map((c) => <th key={c} className="num">{c === 'mean_latency_ms' ? 'Latency (ms)' : c}</th>)}</tr></thead>
        <tbody>
          {Object.entries(ev.configs).map(([name, m]) => (
            <tr key={name}>
              <td>{name}</td>
              {cols.map((c) => (
                <td key={c} className={`num ${best[c] === m[c] ? 'best' : ''}`}>
                  {c === 'mean_latency_ms' ? m[c].toFixed(1) : m[c].toFixed(3)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">
        Models: {ev.models.text_embedder} · CLIP {ev.models.clip ?? 'off'} · reranker {ev.models.reranker}.
        Generated {new Date(ev.generated_at * 1000).toLocaleString()}. Bold marks the best value per column.
      </p>
    </>
  )
}

export default function AnalyticsView() {
  const [days, setDays] = useState(7)
  const [a, setA] = useState(null)
  const [ev, setEv] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    api.analytics(days).then(setA).catch((e) => setError(e.message))
    api.evaluation().then(setEv).catch(() => {})
  }, [days])

  if (error) return <div className="error">{error}</div>
  if (!a) return <div className="muted">Loading…</div>

  return (
    <section className="analytics">
      <div className="controls">
        <label>Window
          <select value={days} onChange={(e) => setDays(+e.target.value)}>
            <option value={1}>Last 24 hours</option>
            <option value={7}>Last 7 days</option>
            <option value={30}>Last 30 days</option>
          </select>
        </label>
      </div>

      <div className="tiles">
        <Tile label="Queries" value={a.total_queries} sub={`${a.unique_queries} unique · ${a.unique_users} users`} />
        <Tile label="Zero-result rate" value={pct(a.zero_result_rate)} />
        <Tile label="Latency p50 / p95" value={`${Math.round(a.latency_ms.p50)} / ${Math.round(a.latency_ms.p95)}`} sub="milliseconds" />
        <Tile label="Click-through rate" value={pct(a.click_through_rate)}
          sub={a.mean_click_rank ? `mean click rank ${a.mean_click_rank}` : 'no clicks yet'} />
        <Tile label="Feedback satisfaction" value={pct(a.feedback.satisfaction)}
          sub={`${a.feedback.positive} relevant · ${a.feedback.negative} not relevant`} />
      </div>

      <div className="grid2">
        <BarChart title="Queries per day" rows={a.trend} x="day" y="queries" />
        <BarChart title="Median latency per day (ms)" rows={a.trend} x="day" y="p50_ms" unit=" ms" />
      </div>

      <div className="grid2">
        <div>
          <h3>Top queries</h3>
          <table className="table compact">
            <tbody>{a.top_queries.map((q) => <tr key={q.query}><td>{q.query}</td><td className="num">{q.count}</td></tr>)}</tbody>
          </table>
        </div>
        <div>
          <h3>Zero-result queries</h3>
          <p className="muted small">Content gaps: what users want that the index cannot answer.</p>
          <table className="table compact">
            <tbody>
              {a.zero_result_queries.map((q) => <tr key={q.query}><td>{q.query}</td><td className="num">{q.count}</td></tr>)}
              {!a.zero_result_queries.length && <tr><td className="muted">None</td></tr>}
            </tbody>
          </table>
        </div>
      </div>

      <h3>Latency by retrieval mode</h3>
      <table className="table compact">
        <thead><tr><th>Mode</th><th className="num">Queries</th><th className="num">p50 ms</th><th className="num">p95 ms</th></tr></thead>
        <tbody>{Object.entries(a.latency_by_mode).map(([m, v]) => (
          <tr key={m}><td>{m}</td><td className="num">{v.count}</td><td className="num">{v.p50}</td><td className="num">{v.p95}</td></tr>
        ))}</tbody>
      </table>

      <h3>Offline retrieval evaluation</h3>
      <Evaluation ev={ev} />
    </section>
  )
}
