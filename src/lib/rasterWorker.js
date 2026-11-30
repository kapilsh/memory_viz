// Draws timeline frames off the main thread. See rasterClient.js.
//
// The page sends each model's typed arrays once (they are copied, so the page
// keeps its own for hover and the detail panel), then asks for frames by id.
// Each frame's output arrays are transferred back, not copied.

import { rasterize } from './allocTimeline.js'

const arrays = new Map() // id -> model fields, colours or overlay series
const scratch = new Map() // `${model}/${lane}` -> rasterize's per-band scratch

self.onmessage = (e) => {
  const d = e.data
  if (d.type === 'drop') {
    arrays.delete(d.id)
    for (const k of scratch.keys()) { if (k.startsWith(`${d.id}/`)) { scratch.delete(k) } }
    return
  }
  for (const [id, v] of d.put) { arrays.set(id, v) }
  const m = arrays.get(d.model)
  const colors = arrays.get(d.colors)
  const overlay = d.overlay ? arrays.get(d.overlay) : null
  if (!m || !colors) {
    self.postMessage({ req: d.req, error: 'raster worker is missing data it was not sent' })
    return
  }
  const key = `${d.model}/${d.lane}`
  const buf = rasterize(m, {
    x0: d.x0, x1: d.x1, width: d.width, height: d.height, yMax: d.yMax, colors, overlay, buf: scratch.get(key),
  })
  scratch.set(key, buf)
  const out = { req: d.req, pix: buf.pix, ids: buf.ids, sample: buf.sample, stackTop: buf.stackTop, overlayMax: buf.overlayMax }
  self.postMessage(out, [buf.pix.buffer, buf.ids.buffer, buf.sample.buffer, buf.stackTop.buffer, buf.overlayMax.buffer])
  buf.pix = null // given away; rasterize makes new ones next time
}
