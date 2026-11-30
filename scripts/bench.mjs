// Time each stage of opening a snapshot and drawing it, outside the browser.
//
//     node --max-old-space-size=8000 scripts/bench.mjs big-1m.pickle [more.pickle ...]
//
// Make a big snapshot with scripts/make_big_snapshot.py; the shipped samples
// are too small for the numbers to mean much. Each stage runs on the output of
// the one before, as the app runs them; the search and colour timings are a
// first call (which builds caches) and a second (what a keystroke costs).
// Single runs include JIT warm-up and GC left by the stage before; the draws,
// which happen on every zoom step, are the median of five.

import { readFileSync } from 'node:fs'

import { decodeSnapshot } from '../src/lib/decode.js'
import { parseSnapshot } from '../src/lib/snapshot.js'
import { modelsFor, rasterize, searchSlots, slotColors } from '../src/lib/allocTimeline.js'
import { buildHistory, layoutAt } from '../src/lib/history.js'
import { blameFrame, frameKey } from '../src/lib/frames.js'

const sourceKey = (frames) => frameKey(blameFrame(frames))

for (const file of process.argv.slice(2)) {
  const times = []
  // `repeat` > 1 reports the median, for the steps that run on every frame.
  const time = (label, fn, repeat = 1) => {
    let out
    const runs = []
    for (let k = 0; k < repeat; k++) {
      const t0 = performance.now()
      out = fn()
      runs.push(performance.now() - t0)
    }
    times.push([label, runs.sort((a, b) => a - b)[runs.length >> 1]])
    return out
  }
  const bytes = time('read file', () => readFileSync(file))
  const raw = time('decode', () => decodeSnapshot(bytes))
  const model = time('parse', () => parseSnapshot(raw))
  const d = model.devices.reduce((a, b) => (b.timeline.events.length > a.timeline.events.length ? b : a))
  const tl = d.timeline
  const models = time('timeline model', () => modelsFor(tl.events, d.segments))
  const m = models.blocks
  const colors = time('colour by allocation', () => slotColors(m, 'alloc', sourceKey))
  time('colour by source line', () => slotColors(m, 'source', sourceKey))
  const o = { width: 1600, height: 420, yMax: m.peak * 1.05 || 1, colors, overlay: models.segments.totals }
  let buf = null
  for (const [label, f0, f1] of [['draw, whole trace', 0, 1], ['draw, 10% of it', 0.45, 0.55], ['draw, 0.1% of it', 0.5, 0.501]]) {
    time(label, () => { buf = rasterize(m, { ...o, x0: m.n * f0, x1: m.n * f1, buf }) }, 5)
  }
  time('search a frame, first', () => searchSlots(m, 'linear'))
  time('search a frame, again', () => searchSlots(m, 'forward'))
  time('search an address, first', () => searchSlots(m, '0x7f'))
  time('search an address, again', () => searchSlots(m, '0x7f3'))
  const h = time('allocator history', () => buildHistory(tl.events, d.segments))
  time('history at one event', () => layoutAt(h, Math.floor(tl.events.length / 2)))

  console.log(`\n${file}: ${(bytes.length / 2 ** 20).toFixed(0)} MiB, ${tl.events.length.toLocaleString('en-US')} events, ${m.count.toLocaleString('en-US')} bands`)
  for (const [label, ms] of times) { console.log(`  ${label.padEnd(26)} ${ms.toFixed(0).padStart(6)} ms`) }
  console.log(`  ${'heap after'.padEnd(26)} ${(process.memoryUsage().heapUsed / 2 ** 20).toFixed(0).padStart(6)} MiB`)
}
