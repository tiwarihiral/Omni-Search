import { useEffect, useState } from 'react'
import { api } from './api.js'
import { ModalityTag } from './SearchView.jsx'

export default function LibraryView({ onChange }) {
  const [docs, setDocs] = useState([])
  const [busy, setBusy] = useState(false)
  const [report, setReport] = useState(null)
  const [drag, setDrag] = useState(false)

  const load = () => api.documents().then(setDocs).catch(() => setDocs([]))
  useEffect(() => { load() }, [])

  const upload = async (files) => {
    if (!files?.length) return
    setBusy(true)
    try {
      setReport(await api.upload(files))
      await load()
      onChange?.()
    } catch (e) {
      setReport({ ingested: [], failed: [{ file: '(upload)', error: e.message }] })
    } finally {
      setBusy(false)
    }
  }

  const remove = async (id) => {
    await api.remove(id)
    await load()
    onChange?.()
  }

  return (
    <section className="library">
      <label className={drag ? 'dropzone over' : 'dropzone'}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files) }}>
        <input type="file" multiple hidden onChange={(e) => upload(e.target.files)}
          accept=".txt,.md,.pdf,.png,.jpg,.jpeg,.webp,.gif,.bmp,.wav,.mp3,.m4a,.flac,.ogg" />
        <strong>{busy ? 'Indexing…' : 'Drop files here or click to upload'}</strong>
        <span>Text, Markdown, PDF, images and audio (transcribed with Whisper)</span>
      </label>

      {report && (
        <div className="upload-report">
          {report.ingested.map((d) => <div key={d.id}>Indexed <b>{d.title}</b> ({d.modality}, {d.chunks} chunks)</div>)}
          {report.failed.map((f) => <div key={f.file} className="error">{f.file}: {f.error}</div>)}
        </div>
      )}

      <table className="table">
        <thead>
          <tr><th>Title</th><th>Type</th><th className="num">Chunks</th><th>Details</th><th>Added</th><th /></tr>
        </thead>
        <tbody>
          {docs.map((d) => (
            <tr key={d.id}>
              <td>{d.media_path ? <a href={`/media/${d.media_path}`} target="_blank" rel="noreferrer">{d.title}</a> : d.title}</td>
              <td><ModalityTag m={d.modality} /></td>
              <td className="num">{d.chunks}</td>
              <td className="muted">
                {d.meta.pages && `${d.meta.pages} pages`}
                {d.meta.width && `${d.meta.width}×${d.meta.height}`}
                {d.meta.duration_sec != null && `${Math.round(d.meta.duration_sec)} s · ${d.meta.transcript_source}`}
                {d.meta.words && `${d.meta.words} words`}
              </td>
              <td className="muted">{new Date(d.created_at * 1000).toLocaleString()}</td>
              <td><button className="link danger" onClick={() => remove(d.id)}>Delete</button></td>
            </tr>
          ))}
          {!docs.length && <tr><td colSpan={6} className="muted">Nothing indexed yet.</td></tr>}
        </tbody>
      </table>
    </section>
  )
}
