// Timeline frames are drawn in a worker, so zooming and panning a trace of
// millions of events never holds up the page: the main thread sends a view
// and later paints the pixels that come back.
//
// Each caller gets a lane. A lane has at most one frame in flight; asking for
// another while one is drawing replaces whatever was queued, so a burst of
// wheel events costs one draw per frame the worker can actually produce, and
// the frame shown always catches up to the last view asked for.
//
// Where there is no worker (an old browser, a test under node, a worker that
// failed to start), the same frame is drawn on the main thread instead.

import { rasterize } from './allocTimeline.js'

let worker = null
let broken = false
let nextReq = 1
const pending = new Map() // req -> callback

// Models, colour arrays and overlay series are sent to the worker once each
// and named by id after that; when the page lets one go, so does the worker.
let nextId = 1
const ids = new WeakMap()
const known = new Set()
const released = typeof FinalizationRegistry === 'function'
  ? new FinalizationRegistry((id) => {
    if (known.delete(id)) { worker?.postMessage({ type: 'drop', id }) }
  })
  : null
function idOf(x) {
  let v = ids.get(x)
  if (v === undefined) {
    v = nextId++
    ids.set(x, v)
    released?.register(x, v)
  }
  return v
}

function getWorker() {
  if (worker || broken) { return worker }
  if (typeof Worker !== 'function') {
    broken = true
    return null
  }
  try {
    worker = new Worker(new URL('./rasterWorker.js', import.meta.url), { type: 'module' })
  } catch {
    broken = true
    return null
  }
  worker.onmessage = (e) => {
    const done = pending.get(e.data.req)
    pending.delete(e.data.req)
    done?.(e.data)
  }
  worker.onerror = () => {
    // Fall back for good, and redraw whatever was waiting on the main thread.
    broken = true
    worker.terminate()
    worker = null
    known.clear()
    const waiting = [...pending.values()]
    pending.clear()
    for (const done of waiting) { done(null) }
  }
  return worker
}

// What rasterize reads from a model; `src` (the events) stays on the page.
const modelFields = (m) => ({
  n: m.n, count: m.count, base: m.base,
  start: m.start, end: m.end, size: m.size, totals: m.totals, addAt: m.addAt, removeAt: m.removeAt,
})

/**
 * @param {string} name tells lanes apart in the worker's scratch storage
 * @returns {{ draw(m, o, done: (frame) => void): void, open(): void, dispose(): void }}
 *   `o` is rasterize's options without `buf`; `frame` has pix, ids, sample,
 *   stackTop and overlayMax.
 */
export function rasterLane(name) {
  let busy = false
  let queued = null
  let local = null // scratch for drawing on the main thread
  let live = true

  const here = (job) => {
    local = rasterize(job.m, { ...job.o, buf: local })
    job.done(local)
  }

  const run = (job) => {
    const w = getWorker()
    if (!w) {
      here(job)
      return
    }
    const put = []
    const send = (x, value) => {
      const id = idOf(x)
      if (!known.has(id)) {
        put.push([id, value(x)])
        known.add(id)
      }
      return id
    }
    const model = send(job.m, modelFields)
    const colors = send(job.o.colors, (c) => c)
    const overlay = job.o.overlay ? send(job.o.overlay, (o) => o) : 0
    const req = nextReq++
    busy = true
    pending.set(req, (r) => {
      busy = false
      if (live) {
        if (r && !r.error) {
          job.done(r)
        } else {
          // The worker died, or lost data it was sent: draw this one here.
          known.delete(model); known.delete(colors); known.delete(overlay)
          here(job)
        }
      }
      if (queued && live) {
        const next = queued
        queued = null
        run(next)
      }
    })
    const { x0, x1, width, height, yMax } = job.o
    w.postMessage({ type: 'draw', req, put, model, colors, overlay, lane: name, x0, x1, width, height, yMax })
  }

  return {
    draw(m, o, done) {
      const job = { m, o, done }
      if (busy) { queued = job } else { run(job) }
    },
    // Mounting opens a lane and unmounting disposes it; a disposed lane drops
    // frames that arrive late. React may do both twice in development.
    open() { live = true },
    dispose() {
      live = false
      queued = null
    },
  }
}
