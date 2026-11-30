import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

import { unpickle } from '../src/lib/unpickle.js'
import { parseSnapshot } from '../src/lib/snapshot.js'
import { buildAllocModel, rangeMax, rasterize, slotColors, stacksOf } from '../src/lib/allocTimeline.js'
import { rasterLane } from '../src/lib/rasterClient.js'

const here = dirname(fileURLToPath(import.meta.url))
const SAMPLES = join(here, '..', 'public', 'samples')

const seg = (address, totalSize, blocks = []) => ({ address, totalSize, stream: 0, blocks, frames: [] })
const blk = (address, size, active = true) => ({ address, size, requestedSize: size, active, frames: [] })

/**
 * The stack after event i the slow way: live slots in slot order, each with
 * the offset of everything live below it. What the rasteriser must agree with.
 */
function stackAt(m, i) {
  const out = []
  let off = 0
  for (let s = 0; s < m.count; s++) {
    if (m.start[s] <= i && m.end[s] > i && m.size[s] > 0) {
      out.push({ s, lo: off, hi: off + m.size[s] })
      off += m.size[s]
    }
  }
  return out
}

/** Pixel ids by brute force, for the events the rasteriser chose per column. */
function checkRaster(m, opts) {
  const colors = slotColors(m, 'alloc')
  const buf = rasterize(m, { ...opts, colors })
  const { width: W, height: H, yMax } = opts
  for (let c = 0; c < W; c++) {
    const i = buf.sample[c]
    if (i < 0) { continue }
    const stack = stackAt(m, i)
    for (let r = 0; r < H; r++) {
      const v = (r + 0.5) * yMax / H
      const hit = stack.find((b) => v >= b.lo && v < b.hi)
      const got = buf.ids[(H - 1 - r) * W + c]
      assert.equal(got, hit ? hit.s + 1 : 0, `column ${c} (event ${i}) row ${r}`)
    }
  }
  return buf
}

test('frees out of order close the gap, and the picture matches a brute-force stack', () => {
  const ev = [
    { action: 'alloc', addr: 1, size: 100 },
    { action: 'alloc', addr: 2, size: 50 },
    { action: 'alloc', addr: 3, size: 25 },
    { action: 'free_requested', addr: 1, size: 100 },
    { action: 'free_completed', addr: 1, size: 100 }, // bottom freed: 2 and 3 slide down
    { action: 'alloc', addr: 1, size: 10 },
    { action: 'free_completed', addr: 3, size: 25 },
  ]
  const m = buildAllocModel(ev, [], 'blocks')
  assert.deepEqual([...m.totals], [100, 150, 175, 175, 75, 85, 60])
  assert.equal(m.peak, 175)
  for (const [x0, x1, width] of [[0, 7, 7], [0, 7, 40], [0, 7, 3], [2.5, 5.5, 11]]) {
    checkRaster(m, { x0, x1, width, height: 64, yMax: 200 })
  }
})

test('a ring-buffer trace is rebuilt from the frees it lost the alloc for and the snapshot', () => {
  const ev = [
    { action: 'free_completed', addr: 9, size: 40 }, // allocated before the trace
    { action: 'alloc', addr: 1, size: 10 },
    { action: 'free_completed', addr: 8, size: 30 },
  ]
  const segments = [seg(0, 1000, [blk(1, 10), blk(500, 200), blk(700, 300, false)])]
  const m = buildAllocModel(ev, segments, 'blocks')
  // 200 alive throughout (snapshot only), 40 and 30 alive from the start.
  assert.equal(m.base, 270)
  assert.deepEqual([...m.totals], [230, 240, 210])
  // Bottom of the stack never moves: the snapshot-only block, then the free
  // that comes last, then the one that comes first.
  assert.deepEqual([...m.size.slice(0, 3)], [200, 30, 40])
  checkRaster(m, { x0: 0, x1: 3, width: 9, height: 50, yMax: 300 })
})

test('segments: piecewise maps of an expandable segment are not double counted', () => {
  const ev = [
    { action: 'segment_map', addr: 0, size: 100 },
    { action: 'segment_map', addr: 100, size: 100 },
  ]
  const m = buildAllocModel(ev, [seg(0, 300)], 'segments')
  assert.equal(m.base, 100) // the third 100 was mapped before the trace
  assert.deepEqual([...m.totals], [200, 300])
})

test('zoomed-in columns narrower than an event, and panning deep into the trace', () => {
  const ev = []
  // Interleaved lifetimes, so plenty of bands slide.
  for (let i = 0; i < 400; i++) {
    ev.push({ action: 'alloc', addr: i, size: 1 + ((i * 37) % 23) })
    if (i % 3 === 2) { ev.push({ action: 'free_completed', addr: i - 2 - (i % 2), size: 0 }) }
  }
  const sizes = new Map(ev.filter((e) => e.action === 'alloc').map((e) => [e.addr, e.size]))
  for (const e of ev) { if (e.action === 'free_completed') { e.size = sizes.get(e.addr) } }
  const m = buildAllocModel(ev, [], 'blocks')
  checkRaster(m, { x0: 0, x1: m.n, width: 97, height: 120, yMax: m.peak })
  checkRaster(m, { x0: 300.25, x1: 310.75, width: 50, height: 120, yMax: m.peak })
  checkRaster(m, { x0: m.n - 20, x1: m.n, width: 33, height: 80, yMax: m.peak * 0.5 })
})

// On every shipped sample, the stack at the end of the trace must be exactly
// what the snapshot holds: its live blocks, or its segments.
for (const f of readdirSync(SAMPLES).filter((x) => x.endsWith('.pickle'))) {
  test(`end of the stack is the snapshot: ${f}`, () => {
    const model = parseSnapshot(unpickle(readFileSync(join(SAMPLES, f))))
    for (const d of model.devices) {
      if (!d.timeline.hasTrace) { continue }
      const b = buildAllocModel(d.timeline.events, d.segments, 'blocks')
      const s = buildAllocModel(d.timeline.events, d.segments, 'segments')
      const live = d.segments.reduce((n, sg) => n + sg.blocks.filter((x) => x.active).reduce((k, x) => k + x.requestedSize, 0), 0)
      assert.equal(b.totals[b.n - 1], live, 'live block bytes')
      assert.equal(s.totals[s.n - 1], d.stats.reserved, 'reserved bytes')
      checkRaster(b, { x0: 0, x1: b.n, width: 60, height: 40, yMax: Math.max(b.peak, 1) })
    }
  })
}

test('the overview strip: grabbing, dragging and clicking its window', async () => {
  const { stripGrab, stripDrag, stripCentre, MIN_SPAN } = await import('../src/lib/allocTimeline.js')
  const n = 1000
  const v = { x0: 200, x1: 400 }
  assert.equal(stripGrab(v, 203, 6, n), 'l')
  assert.equal(stripGrab(v, 397, 6, n), 'r')
  assert.equal(stripGrab(v, 300, 6, n), 'move')
  assert.equal(stripGrab(v, 700, 6, n), 'new')
  assert.equal(stripGrab({ x0: 0, x1: 4 }, 2, 6, n), 'l', 'a sliver grabs its nearer edge')
  assert.equal(stripGrab({ x0: 0, x1: n }, 500, 6, n), 'new', 'nothing to pan when the window is everything')
  assert.equal(stripGrab({ x0: 0, x1: n }, 997, 6, n), 'r', 'but its edges still resize it')

  // Drawing a new range, in either direction.
  assert.deepEqual(stripDrag('new', v, 600, 800, n), { x0: 600, x1: 800 })
  assert.deepEqual(stripDrag('new', v, 800, 600, n), { x0: 600, x1: 800 })
  // Panning keeps the width and stops at both ends.
  assert.deepEqual(stripDrag('move', v, 300, 350, n), { x0: 250, x1: 450 })
  assert.deepEqual(stripDrag('move', v, 300, 1000, n), { x0: 800, x1: 1000 })
  assert.deepEqual(stripDrag('move', v, 300, -500, n), { x0: 0, x1: 200 })
  // An edge moves alone, stops at the trace's end, and cannot cross the other.
  assert.deepEqual(stripDrag('l', v, 200, 100, n), { x0: 100, x1: 400 })
  assert.deepEqual(stripDrag('l', v, 200, -50, n), { x0: 0, x1: 400 })
  assert.deepEqual(stripDrag('l', v, 200, 900, n), { x0: 400 - MIN_SPAN, x1: 400 })
  assert.deepEqual(stripDrag('r', v, 400, 1200, n), { x0: 200, x1: 1000 })
  assert.deepEqual(stripDrag('r', v, 400, 0, n), { x0: 200, x1: 200 + MIN_SPAN })
  // A click centres the window where it landed, same width, inside the trace.
  assert.deepEqual(stripCentre(v, 600, n), { x0: 500, x1: 700 })
  assert.deepEqual(stripCentre(v, 990, n), { x0: 800, x1: 1000 })
  // A trace shorter than MIN_SPAN is all one window.
  assert.deepEqual(stripDrag('new', { x0: 0, x1: 5 }, 1, 2, 5), { x0: 0, x1: 5 })
})

test('search finds bands by address (contained or substring) and by stack frame', async () => {
  const { searchSlots } = await import('../src/lib/allocTimeline.js')
  const fr = (filename, line, name) => ({ filename, line, name })
  const ev = [
    { action: 'alloc', addr: 0x7f0000001000, size: 4096, frames: [fr('/app/train.py', 17, 'forward')] },
    { action: 'alloc', addr: 0x7f0000002000, size: 512, frames: [fr('/app/model.py', 5, 'Attention.qkv')] },
    { action: 'alloc', addr: 0x7f0000009000, size: 1024, frames: [fr('/app/train.py', 30, 'step')], user_metadata: 'phase=backward' },
    { action: 'free_completed', addr: 0x7f0000002000, size: 512 },
  ]
  const m = buildAllocModel(ev, [], 'blocks')
  const slotOf = (addr) => [...Array(m.count).keys()].find((s) => m.src[s].addr === addr)
  const hit = (q) => { const r = searchSlots(m, q); return r ? [...r.order].map((s) => m.src[s].addr) : null }

  assert.equal(searchSlots(m, '   '), null)
  assert.deepEqual(hit('0x7f0000001800'), [0x7f0000001000], 'an address inside a block finds it')
  assert.deepEqual(hit('7f0000002'), [0x7f0000002000], 'a bare hex prefix matches as a substring')
  assert.deepEqual(hit('train.py'), [0x7f0000001000, 0x7f0000009000], 'file, in the order they were made')
  assert.deepEqual(hit('ATTENTION'), [0x7f0000002000], 'case-insensitive function name')
  assert.deepEqual(hit('train.py:30'), [0x7f0000009000], 'file:line')
  assert.deepEqual(hit('backward'), [0x7f0000009000], 'user metadata')
  assert.deepEqual(hit('nothing-like-this'), [])
  const r = searchSlots(m, 'train.py')
  assert.equal(r.count, 2)
  assert.equal(r.bytes, 4096 + 1024)
  assert.equal(r.hits[slotOf(0x7f0000002000)], 0)
})

test('zoomed out over churn: temporaries made and freed inside a column change nothing', () => {
  // A seeded mix of long-lived blocks and short-lived temporaries, so most
  // pixel columns span many events and many bands that come and go in them.
  let seed = 7
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31)
  const ev = []
  const live = []
  let addr = 1
  for (let i = 0; i < 600; i++) {
    if (live.length && rnd() < 0.45) {
      const k = rnd() < 0.8 ? live.length - 1 : Math.floor(rnd() * live.length) // mostly the newest
      const [a, size] = live.splice(k, 1)[0]
      ev.push({ action: 'free_completed', addr: a, size })
    } else {
      const size = 1 + Math.floor(rnd() * 64)
      live.push([addr, size])
      ev.push({ action: 'alloc', addr: addr++, size })
    }
  }
  const m = buildAllocModel(ev, [], 'blocks')
  for (const [x0, x1, width] of [[0, 600, 7], [0, 600, 23], [50, 590, 17], [0, 600, 600], [100, 130, 61]]) {
    checkRaster(m, { x0, x1, width, height: 96, yMax: m.peak * 1.1 })
  }
})

test('rangeMax agrees with a plain scan, short ranges and long', () => {
  let seed = 3
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31)
  for (const n of [0, 5, 1024, 4096, 9000]) {
    const s = Float64Array.from({ length: n }, () => Math.floor(rnd() * 1e9))
    for (let k = 0; k < 300; k++) {
      const a = Math.floor(rnd() * (n + 40)) - 20
      const b = a + Math.floor(rnd() * (n + 40))
      let want = 0
      for (let i = Math.max(0, a); i < Math.min(n, b); i++) { if (s[i] > want) { want = s[i] } }
      assert.equal(rangeMax(s, a, b), want, `n=${n} [${a}, ${b})`)
    }
  }
})

test('stacks are grouped by frame identity, not by how they print', () => {
  const f1 = { filename: 'a.py', line: 1, name: 'f' }
  const f2 = { filename: 'b.py', line: 2, name: 'g' }
  const lookalike = { filename: 'a.py', line: 1, name: 'f' }
  const ev = [
    { action: 'alloc', addr: 1, size: 8, frames: [f1, f2] },
    { action: 'alloc', addr: 2, size: 8, frames: [f1, f2] }, // a different array, same frames
    { action: 'alloc', addr: 3, size: 8, frames: [lookalike, f2] },
    { action: 'alloc', addr: 4, size: 8, frames: [f1] },
    { action: 'alloc', addr: 5, size: 8, frames: [] },
  ]
  const { of, stacks } = stacksOf(buildAllocModel(ev, [], 'blocks'))
  assert.equal(stacks.length, 4)
  assert.equal(of[0], of[1])
  assert.equal(new Set(of).size, 4)
})

test('a raster lane with no worker to hand draws the same frame on the spot', () => {
  const ev = [
    { action: 'alloc', addr: 1, size: 100 },
    { action: 'alloc', addr: 2, size: 50 },
    { action: 'free_completed', addr: 1, size: 100 },
  ]
  const m = buildAllocModel(ev, [], 'blocks')
  const colors = slotColors(m, 'alloc')
  const o = { x0: 0, x1: 3, width: 9, height: 16, yMax: 160, colors, overlay: null }
  let got = null
  const lane = rasterLane('test')
  lane.draw(m, o, (frame) => { got = frame })
  assert.ok(got, 'drawn synchronously')
  const want = rasterize(m, o)
  assert.deepEqual([...got.ids], [...want.ids])
  assert.deepEqual([...got.sample], [...want.sample])
})
