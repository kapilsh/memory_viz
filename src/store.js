import { create } from 'zustand'

import { decodeSnapshot } from './lib/decode.js'
import { parseSnapshot } from './lib/snapshot.js'
import { applyTheme, initialTheme } from './lib/theme.js'

// The timeline lives on the overview; an old #/…/timeline link lands there.
export const TABS = ['overview', 'history', 'segments', 'allocations', 'structure']

// What each open snapshot remembers about how it was being looked at, so
// switching away and back lands where you left it.
const VIEW_KEYS = ['tab', 'device', 'pool', 'selectedBlock', 'expandedBlame', 'historyAt']
const blankView = (model, tab = 'overview') => ({
  tab: TABS.includes(tab) ? tab : 'overview',
  device: model?.devices[0]?.id ?? 0,
  pool: null, // pool key within the device, or null for all of it
  selectedBlock: null, // {segment, block} from the segment map
  expandedBlame: null, // frame key whose stack is open
  historyAt: null, // event the history view is at, or null for the snapshot
})
const NO_SNAPSHOT = { activeId: null, model: null, fileName: null, fileBytes: 0, parseMs: 0, ...blankView(null) }

const newId = () => Math.random().toString(36).slice(2, 8)
const tick = () => new Promise((r) => setTimeout(r, 0))

/** Where an open snapshot lives: examples by name (shareable), files by id. */
export function entryRoute(e, tab) {
  return e.exampleId
    ? { page: 'example', id: e.exampleId, ...(tab ? { tab } : {}) }
    : { page: 'snapshot', id: e.id, ...(tab ? { tab } : {}) }
}

export const useStore = create((set, get) => ({
  // Every snapshot opened in this tab, in the order it was opened:
  // {id, name, title, exampleId, bytes, parseMs, loadedAt, model, view}.
  snapshots: [],
  // The active one, spread out flat so the views can keep reading `model`,
  // `tab`, `device` and the rest without knowing there are others.
  ...NO_SNAPSHOT,
  loading: null, // name of what is being read, or null
  error: null,
  theme: initialTheme(), // 'light' | 'dark'

  setTab: (tab) => set({ tab }),
  /** remember: a choice made with the toggle, as opposed to following the system. */
  setTheme: (theme, remember = false) => { applyTheme(theme, remember); set({ theme }) },
  toggleTheme: () => get().setTheme(get().theme === 'light' ? 'dark' : 'light', true),
  setDevice: (device) => set({ device, pool: null, selectedBlock: null, expandedBlame: null, historyAt: null }),
  setPool: (pool) => set({ pool, selectedBlock: null, expandedBlame: null, historyAt: null }),
  setHistoryAt: (historyAt) => set({ historyAt }),
  /** Open the allocator's state as it stood after event i. */
  showHistory: (i) => set({ tab: 'history', historyAt: i }),
  selectBlock: (sel) => set({ selectedBlock: sel }),
  toggleBlame: (key) => set({ expandedBlame: get().expandedBlame === key ? null : key }),
  dismissError: () => set({ error: null }),

  /** Show snapshot `id`, or none (null), keeping the view of the one left. */
  activate: (id) => {
    const s = get()
    if (s.activeId === id) { return }
    const snapshots = stash(s)
    const next = snapshots.find((e) => e.id === id)
    set(next
      ? {
          snapshots, activeId: next.id, model: next.model,
          fileName: next.name, fileBytes: next.bytes, parseMs: next.parseMs, ...next.view,
        }
      : { snapshots, ...NO_SNAPSHOT })
  },

  /**
   * Read and parse a snapshot and add it to the open list. Returns its id, or
   * null if it could not be read. Does not switch to it: the caller navigates.
   *
   * @param {File|{name:string, buffer:ArrayBuffer}} file
   * @param {{exampleId?: string, title?: string, tab?: string}} [as]
   */
  add: async (file, as = {}) => {
    set({ loading: as.title ?? file.name, error: null })
    await tick() // let "Reading…" paint before the parse blocks the thread
    try {
      const buffer = file.buffer ?? await file.arrayBuffer()
      const t0 = performance.now()
      const model = parseSnapshot(decodeSnapshot(buffer))
      const entry = {
        id: as.exampleId ? `ex-${as.exampleId}` : newId(),
        name: file.name,
        title: as.title ?? null,
        exampleId: as.exampleId ?? null,
        bytes: buffer.byteLength,
        parseMs: performance.now() - t0,
        loadedAt: Date.now(),
        model,
        view: blankView(model, as.tab),
      }
      set((s) => ({ snapshots: [...s.snapshots.filter((e) => e.id !== entry.id), entry], loading: null }))
      return entry.id
    } catch (err) {
      set({ loading: null, error: `${file.name}: ${err.message ?? String(err)}` })
      return null
    }
  },

  /** Close snapshot `id`, dropping its parsed model. */
  remove: (id) => {
    const s = get()
    const snapshots = stash(s).filter((e) => e.id !== id)
    set(s.activeId === id ? { snapshots, ...NO_SNAPSHOT } : { snapshots })
  },
}))

/** The snapshot list with the active entry's current view written back into it. */
function stash(s) {
  if (!s.activeId) { return s.snapshots }
  const view = Object.fromEntries(VIEW_KEYS.map((k) => [k, s[k]]))
  return s.snapshots.map((e) => (e.id === s.activeId ? { ...e, view } : e))
}

/** The device the user is looking at, or the first one if that id is gone. */
export function useDevice() {
  return useStore((s) => {
    if (!s.model) { return null }
    return s.model.devices.find((d) => d.id === s.device) ?? s.model.devices[0] ?? null
  })
}

/**
 * What the views render: the whole device, or one pool of it. A pool is
 * shaped like a device, so no view needs to know which it was handed.
 */
export function useView() {
  const device = useDevice()
  const pool = useStore((s) => s.pool)
  if (!device || pool == null) { return device }
  return device.pools.find((p) => p.key === pool) ?? device
}
