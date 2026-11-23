import { bytes, count } from '../lib/format.js'
import { hrefFor } from '../lib/route.js'
import { useStore, entryRoute } from '../store.js'

/**
 * Every snapshot open in this tab. Each row is a link to that snapshot's page,
 * so switching is just navigating, and Back goes to the one before.
 */
export default function Sidebar({ onAdd, onRemove }) {
  const snapshots = useStore((s) => s.snapshots)
  const activeId = useStore((s) => s.activeId)
  return (
    <aside className="sidebar" aria-label="Open snapshots">
      <div className="sb-head">
        <span>Open snapshots</span>
        <span className="n num">{snapshots.length}</span>
      </div>
      <ul>
        {snapshots.map((e) => (
          <li key={e.id} className={e.id === activeId ? 'on' : ''}>
            <a href={hrefFor(entryRoute(e))} title={e.name} aria-current={e.id === activeId ? 'page' : undefined}>
              <span className="nm">{e.title ?? e.name}</span>
              <span className="sub mono">{e.exampleId ? `example · ${e.name}` : `${bytes(e.bytes)} · ${loadedAt(e.loadedAt)}`}</span>
              <span className="meta num">{summary(e.model)}</span>
            </a>
            <button className="x" onClick={() => onRemove(e.id)} title="Close this snapshot" aria-label={`Close ${e.title ?? e.name}`}>
              <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M6 6l12 12M18 6L6 18" /></svg>
            </button>
          </li>
        ))}
      </ul>
      <button className="btn sb-add" onClick={onAdd}>+ Open snapshot</button>
    </aside>
  )
}

/** `21.1 GiB reserved · 2 OOM`: enough to tell two snapshots apart. */
function summary(model) {
  const ds = model.devices
  const reserved = ds.reduce((n, d) => n + d.stats.reserved, 0)
  const ooms = ds.reduce((n, d) => n + d.timeline.oomEvents.length, 0)
  const events = ds.reduce((n, d) => n + d.timeline.events.length, 0)
  const out = [reserved > 0 ? `${bytes(reserved)} reserved` : 'nothing reserved']
  if (ds.length > 1) { out.push(`${ds.length} GPUs`) }
  if (ooms > 0) {
    out.push(`${ooms} OOM`)
  } else if (events > 0) {
    out.push(`${count(events)} events`)
  }
  return out.join(' · ')
}

function loadedAt(t) {
  return new Date(t).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })
}
