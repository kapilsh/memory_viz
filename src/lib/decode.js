// A snapshot file is the dict from torch.cuda.memory._snapshot(), written
// either as a pickle (what _dump_snapshot does) or as JSON (what tools that
// pass snapshots around tend to do, and what pytorch.org/memory_viz also
// accepts). Both decode to the same plain objects, so everything downstream
// is the same.
//
// memory_viz tries JSON.parse on every file and falls back to the unpickler
// when that throws. We look at the first byte instead: a pickle of protocol 2
// or later starts with 0x80 and JSON with `{` or `[`, so a large pickle is
// never decoded into a giant string just to fail, and a broken JSON file gets
// the JSON error rather than a confusing one from the unpickler.

import { unpickle } from './unpickle.js'

export class DecodeError extends Error {}

const utf8 = new TextDecoder('utf-8', { fatal: true })

/**
 * @param {ArrayBuffer|Uint8Array} input
 * @returns {unknown} the decoded snapshot dict (or whatever the file held)
 */
export function decodeSnapshot(input) {
  const buf = input instanceof Uint8Array ? input : new Uint8Array(input)
  const raw = looksLikeJson(buf) ? parseJson(buf) : unpickle(buf)
  // torch's own _memory_viz.py accepts a bare list of segments (what
  // torch.cuda.memory_snapshot() returns): a snapshot with no trace.
  return Array.isArray(raw) ? { segments: raw, device_traces: [] } : raw
}

/** First byte that is not whitespace (or a UTF-8 byte-order mark) is `{` or `[`. */
export function looksLikeJson(buf) {
  let i = 0
  if (buf[0] === 0xef && buf[1] === 0xbb && buf[2] === 0xbf) { i = 3 }
  while (i < buf.length && (buf[i] === 0x20 || buf[i] === 0x09 || buf[i] === 0x0a || buf[i] === 0x0d)) { i++ }
  return buf[i] === 0x7b || buf[i] === 0x5b
}

function parseJson(buf) {
  let text
  try {
    text = utf8.decode(buf)
  } catch (err) {
    if (err instanceof RangeError) {
      // V8 caps a string at about 512 MiB (2^29 characters) and Firefox at
      // about 1 GiB, so a larger JSON snapshot cannot be read as text at all.
      // The pickle of the same snapshot is far smaller: pickle stores each
      // stack frame once and refers back to it, JSON spells it out at every
      // use, and the samples here come out 30-40x larger as JSON.
      throw new DecodeError(
        `this JSON file is too large for the browser to read as text (${mib(buf.length)}). ` +
        'Save it as a pickle with torch.cuda.memory._dump_snapshot() instead: the same snapshot is typically tens of times smaller that way.',
      )
    }
    throw new DecodeError('this looks like JSON, but it is not valid UTF-8 text')
  }
  try {
    return JSON.parse(text)
  } catch (err) {
    // Python's json.dump writes NaN and Infinity for floats that are not
    // finite, which JSON.parse rejects. Say so rather than leave a bare
    // "Unexpected token".
    const hint = /[:,[]\s*(NaN|-?Infinity)\b/.test(text)
      ? ' It contains NaN or Infinity, which Python\'s json.dump writes but JSON does not allow: save a pickle instead, or replace them before dumping.'
      : ''
    throw new DecodeError(`this looks like JSON, but it does not parse: ${err.message}.${hint}`)
  }
}

const mib = (n) => `${(n / 2 ** 20).toFixed(0)} MiB`
