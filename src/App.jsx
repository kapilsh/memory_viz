import { useCallback, useEffect, useRef, useState } from 'react'

import { bytes } from './lib/format.js'
import { useStore, useDevice, useView, entryRoute, TABS } from './store.js'
import { followSystem } from './lib/theme.js'
import { useRoute, navigate } from './lib/route.js'
import { sampleById } from './samples.js'
import Overview from './components/Overview.jsx'
import Segments from './components/Segments.jsx'
import Allocations from './components/Allocations.jsx'
import Structure from './components/Structure.jsx'
import History from './components/History.jsx'
import SamplePicker from './components/SamplePicker.jsx'
import Sidebar from './components/Sidebar.jsx'

// Example fetches in flight, so a re-run effect (StrictMode, or the list
// changing under it) does not fetch the same file twice.
const fetching = new Map()

function openExample(sample, tab) {
  if (!fetching.has(sample.id)) {
    const job = (async () => {
      const { add } = useStore.getState()
      try {
        useStore.setState({ loading: sample.title, error: null })
        const res = await fetch(`${import.meta.env.BASE_URL}samples/${sample.file}`)
        if (!res.ok) { throw new Error(`the server returned ${res.status}`) }
        const buffer = await res.arrayBuffer()
        // Land on the view this example is interesting in, unless the link said.
        await add({ name: sample.file, buffer }, { exampleId: sample.id, title: sample.title, tab: tab ?? sample.look })
      } catch (err) {
        useStore.setState({ loading: null, error: `${sample.title}: ${err.message}` })
      } finally {
        fetching.delete(sample.id)
      }
    })()
    fetching.set(sample.id, job)
  }
}

export default function App() {
  const { model, fileName, fileBytes, parseMs, error, loading, tab, snapshots, activeId } = useStore()
  const add = useStore((s) => s.add)
  const remove = useStore((s) => s.remove)
  const activate = useStore((s) => s.activate)
  const setTab = useStore((s) => s.setTab)
  const dismissError = useStore((s) => s.dismissError)
  const theme = useStore((s) => s.theme)
  const setTheme = useStore((s) => s.setTheme)
  const toggleTheme = useStore((s) => s.toggleTheme)
  useEffect(() => followSystem((t) => setTheme(t)), [setTheme])
  const route = useRoute()
  const device = useDevice()
  const view = useView()
  const input = useRef(null)
  const [sidebarOpen, setSidebarOpen] = useState(
    () => typeof matchMedia !== 'function' || matchMedia('(min-width: 900px)').matches,
  )
  const showSidebar = sidebarOpen && snapshots.length > 0
  const active = !!model && !!device && (route.page === 'example' || route.page === 'snapshot')

  // The URL says which snapshot is shown; the store follows it. An example
  // that is not open yet is fetched; a file id that is not open (the page was
  // reloaded, and files are not kept) goes back to the start.
  useEffect(() => {
    if (route.page === 'example') {
      const sample = sampleById(route.id)
      if (!sample) { navigate('#/examples', { replace: true }); return }
      const have = snapshots.find((e) => e.exampleId === sample.id)
      if (!have) { activate(null); openExample(sample, route.tab); return }
      activate(have.id)
    } else if (route.page === 'snapshot') {
      const have = snapshots.find((e) => e.id === route.id)
      if (!have) { navigate('#/', { replace: true }); return }
      activate(have.id)
    } else {
      activate(null)
      return
    }
    if (route.tab && TABS.includes(route.tab)) { setTab(route.tab) }
  }, [route, snapshots, activate, setTab])

  // ...and the URL follows the tab, rewriting the entry rather than adding
  // one, so Back leaves the snapshot instead of walking its tabs.
  useEffect(() => {
    const e = useStore.getState().snapshots.find((x) => x.id === activeId)
    if (e) { navigate(entryRoute(e, tab), { replace: true }) }
  }, [activeId, tab])

  useEffect(() => {
    document.title = active ? `${fileName} — memory viz` : 'memory viz — see what your PyTorch memory snapshot is holding'
  }, [active, fileName])

  // Views that are one graph or one table fit the window and scroll inside
  // themselves; the rest scroll the page. (The timeline sizes its chart to the
  // window itself and keeps the page scroll for what is pinned under it.)
  const fit = active && (tab === 'structure' || tab === 'allocations' || tab === 'history')

  /** Read every file given, then show the last one that parsed. */
  const openFiles = useCallback(async (files) => {
    let last = null
    for (const f of files) {
      const id = await add(f)
      if (id) { last = id }
    }
    if (last) { navigate({ page: 'snapshot', id: last }) }
  }, [add])

  const close = useCallback((id) => {
    const list = useStore.getState().snapshots
    const i = list.findIndex((e) => e.id === id)
    const wasActive = useStore.getState().activeId === id
    remove(id)
    if (!wasActive) { return }
    // Show its neighbour, or the start page when it was the last one.
    const next = list[i + 1] ?? list[i - 1]
    navigate(next ? entryRoute(next) : '#/', { replace: true })
  }, [remove])

  // Dropping files anywhere on the page opens them, so catch it on the
  // window rather than only on the drop zone.
  const [over, setOver] = useState(false)
  useEffect(() => {
    const onOver = (e) => { e.preventDefault(); setOver(true) }
    const onLeave = (e) => { if (e.relatedTarget === null) { setOver(false) } }
    const onDrop = (e) => {
      e.preventDefault()
      setOver(false)
      const fs = [...(e.dataTransfer?.files ?? [])]
      if (fs.length) { openFiles(fs) }
    }
    window.addEventListener('dragover', onOver)
    window.addEventListener('dragleave', onLeave)
    window.addEventListener('drop', onDrop)
    return () => {
      window.removeEventListener('dragover', onOver)
      window.removeEventListener('dragleave', onLeave)
      window.removeEventListener('drop', onDrop)
    }
  }, [openFiles])

  const pick = useCallback((e) => {
    const fs = [...(e.target.files ?? [])]
    if (fs.length) { openFiles(fs) }
    e.target.value = '' // let the same file be re-picked
  }, [openFiles])
  const choose = () => input.current?.click()

  return (
    <div className={`app${fit ? ' fit' : ''}`}>
      <header className="top">
        {snapshots.length > 0 && (
          <button
            className={`btn icon sb-toggle${sidebarOpen ? ' on' : ''}`}
            onClick={() => setSidebarOpen((o) => !o)}
            title={sidebarOpen ? 'Hide open snapshots' : 'Show open snapshots'}
            aria-label={sidebarOpen ? 'Hide open snapshots' : 'Show open snapshots'}
            aria-expanded={sidebarOpen}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
              <rect x="3" y="4" width="18" height="16" rx="2" /><path d="M9 4v16" />
            </svg>
          </button>
        )}
        <a className="brand" href="#/">
          <Mark />
          memory<span>viz</span>
        </a>
        <div className="tagline">see what your PyTorch memory snapshot is actually holding</div>
        <div className="spacer" />
        {active && (
          <div className="filebar">
            <span className="name mono">{fileName}</span>
            <span>{bytes(fileBytes)} · parsed in {parseMs.toFixed(0)} ms</span>
          </div>
        )}
        <nav className="toplinks">
          <a className={`btn${route.page === 'examples' ? ' on' : ''}`} href="#/examples">Examples</a>
          <button className="btn" onClick={choose}>Open snapshot</button>
          <ThemeToggle theme={theme} onToggle={toggleTheme} />
        </nav>
      </header>

      <input
        ref={input}
        type="file"
        multiple
        accept=".pickle,.pkl,.json,application/octet-stream,application/json"
        onChange={pick}
        style={{ display: 'none' }}
      />

      <div className={`body${showSidebar ? ' with-sidebar' : ''}`}>
        {showSidebar && <Sidebar onAdd={choose} onRemove={close} />}

        <div className="main">
          {error && (
            <div className="err">
              <button className="x" onClick={dismissError} aria-label="Dismiss">×</button>
              <b>Could not open that snapshot.</b> {error}
              {route.page === 'example' && <> <a href="#/examples">Back to the examples</a>.</>}
            </div>
          )}

          {loading && <div className="card loading">Reading {loading}…</div>}

          {!loading && route.page === 'home' && <DropZone over={over} onPick={choose} />}

          {!loading && route.page === 'examples' && <Examples />}

          {!loading && active && (
            <>
              <div className="tabs">
                {TABS.map((t) => (
                  <button key={t} className={t === tab ? 'on' : ''} onClick={() => setTab(t)}>
                    {t}
                  </button>
                ))}
                {model.devices.length > 1 && <DevicePicker model={model} />}
              </div>

              {device.pools.length > 0 && <PoolPicker device={device} />}

              <main className="view">
                {tab === 'overview' && <Overview device={view} model={model} />}
                {tab === 'segments' && <Segments device={view} />}
                {tab === 'structure' && <Structure device={view} />}
                {tab === 'allocations' && <Allocations device={view} />}
                {tab === 'history' && <History device={view} />}
              </main>
            </>
          )}

          <footer>
            <span className="spacer" style={{ flex: 1 }} />
            <a href="https://github.com/kapilsh/memory_viz">source</a>
            <a href="https://www.kapilsharma.dev/">kapilsharma.dev</a>
          </footer>
        </div>
      </div>
    </div>
  )
}

function Examples() {
  return (
    <section className="examples">
      <h2>Example snapshots</h2>
      <p className="sub">
        Real captures (one labelled synthetic), each showing one kind of memory problem or one
        awkward snapshot. Every example has its own link, so you can share the one you are looking at.
      </p>
      <SamplePicker />
    </section>
  )
}

/**
 * The wordmark's glyph: three segment rows, part live and part stranded -- the
 * segment map at 20px. Drawn inline rather than loaded from public/favicon.svg
 * so it scales with the type around it; the two are the same artwork, so a
 * change to one belongs in the other.
 */
function ThemeToggle({ theme, onToggle }) {
  const next = theme === 'light' ? 'dark' : 'light'
  return (
    <button
      className="btn theme-toggle"
      onClick={onToggle}
      title={`Switch to ${next} mode`}
      aria-label={`Switch to ${next} mode`}
    >
      {theme === 'light' ? (
        // moon
        <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
          <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z" />
        </svg>
      ) : (
        // sun
        <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2.5v2.5M12 19v2.5M2.5 12H5M19 12h2.5M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M5.3 18.7l1.8-1.8M16.9 7.1l1.8-1.8" />
        </svg>
      )}
    </button>
  )
}

function Mark() {
  return (
    <svg className="mark" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <g fill="var(--blk-free)">
        <rect x="6" y="7" width="20" height="4.5" rx="1.6" />
        <rect x="6" y="13.75" width="20" height="4.5" rx="1.6" />
        <rect x="6" y="20.5" width="20" height="4.5" rx="1.6" />
      </g>
      <g fill="var(--brand)">
        <rect x="6" y="7" width="13.5" height="4.5" rx="1.6" />
        <rect x="21" y="7" width="5" height="4.5" rx="1.6" />
        <rect x="6" y="13.75" width="4.5" height="4.5" rx="1.6" />
        <rect x="12.5" y="13.75" width="3" height="4.5" rx="1.5" />
        <rect x="17.5" y="13.75" width="2.5" height="4.5" rx="1.25" />
        <rect x="6" y="20.5" width="9.5" height="4.5" rx="1.6" />
      </g>
    </svg>
  )
}

function DevicePicker({ model }) {
  const device = useStore((s) => s.device)
  const setDevice = useStore((s) => s.setDevice)
  return (
    <div className="devpick">
      {model.devices.map((d) => (
        <button key={d.id} className={d.id === device ? 'on' : ''} onClick={() => setDevice(d.id)}>
          cuda:{d.id} · {bytes(d.stats.reserved)}
        </button>
      ))}
    </div>
  )
}

/**
 * Only drawn when the device has a private pool. Every view below follows the
 * choice, so "is this graph pool fragmented" is the same question as "is this
 * device", asked of a smaller set of segments.
 */
function PoolPicker({ device }) {
  const pool = useStore((s) => s.pool)
  const setPool = useStore((s) => s.setPool)
  return (
    <div className="poolpick">
      <span className="lbl">pool</span>
      <button className={pool == null ? 'on' : ''} onClick={() => setPool(null)}>
        all · {bytes(device.stats.reserved)}
      </button>
      {device.pools.map((p) => (
        <button
          key={p.key}
          className={`${p.key === pool ? 'on' : ''} k-${p.kind}`}
          onClick={() => setPool(p.key)}
          title={`${p.origin}\n${p.evidence}`}
        >
          <i />{p.label} <span className="mono">({p.poolId.join(', ')})</span> · {bytes(p.stats.reserved)}
        </button>
      ))}
    </div>
  )
}

function DropZone({ over, onPick }) {
  return (
    <>
      <div className={`drop ${over ? 'over' : ''}`}>
        <h2>Drop a memory snapshot</h2>
        <p>
          The <code>.pickle</code> written by <code>torch.cuda.memory._dump_snapshot()</code>, or the same snapshot saved as JSON.
          It is read in your browser — nothing is uploaded, and nothing in it is executed.
        </p>
        <button className="btn primary" onClick={onPick}>Choose a file</button>
        <div className="how">
          <h3>Recording one</h3>
          <pre>
<span className="c"># before the part you want to see</span>{'\n'}
torch.cuda.memory.<span className="k">_record_memory_history</span>(max_entries=100_000){'\n'}
{'\n'}
<span className="c"># ... run your model, or catch the OOM ...</span>{'\n'}
{'\n'}
torch.cuda.memory.<span className="k">_dump_snapshot</span>(<span className="k">"snap.pickle"</span>){'\n'}
torch.cuda.memory.<span className="k">_record_memory_history</span>(enabled=None)
          </pre>
        </div>
      </div>

      <p className="or">
        No snapshot to hand? <a href="#/examples">Open one of the examples</a>.
      </p>
    </>
  )
}
