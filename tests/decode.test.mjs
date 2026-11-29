import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

import { decodeSnapshot, looksLikeJson, DecodeError } from '../src/lib/decode.js'
import { unpickle } from '../src/lib/unpickle.js'
import { parseSnapshot } from '../src/lib/snapshot.js'

const here = dirname(fileURLToPath(import.meta.url))
const sample = (f) => readFileSync(join(here, '..', 'public', 'samples', f))
const bytes = (s) => new TextEncoder().encode(s)

test('a snapshot saved as JSON reads the same as its pickle', () => {
  for (const f of ['04-oom.pickle', '16-named-pools.pickle', '05-no-trace.pickle']) {
    const raw = unpickle(sample(f))
    const back = decodeSnapshot(bytes(JSON.stringify(raw)))
    assert.deepEqual(back, raw, f)
    const a = parseSnapshot(raw).devices, b = parseSnapshot(back).devices
    assert.deepEqual(b.map((d) => d.stats), a.map((d) => d.stats), f)
    assert.deepEqual(b.map((d) => d.timeline.events.length), a.map((d) => d.timeline.events.length), f)
  }
})

test('JSON is told apart from a pickle by its first byte', () => {
  assert.ok(looksLikeJson(bytes('{"segments": []}')))
  assert.ok(looksLikeJson(bytes('﻿\n  [ ]')), 'a BOM and leading whitespace are skipped')
  assert.ok(!looksLikeJson(sample('09-empty.pickle')))
  assert.ok(!looksLikeJson(new Uint8Array(0)))
})

test('a bare list of segments is a snapshot with no trace, as torch reads it', () => {
  const raw = unpickle(sample('05-no-trace.pickle'))
  const got = decodeSnapshot(bytes(JSON.stringify(raw.segments)))
  assert.deepEqual(got, { segments: raw.segments, device_traces: [] })
  assert.equal(parseSnapshot(got).devices[0].segments.length, parseSnapshot(raw).devices[0].segments.length)
})

test('broken JSON says it is JSON, and names NaN when that is the cause', () => {
  assert.throws(() => decodeSnapshot(bytes('{"segments": [')), (e) => e instanceof DecodeError && /looks like JSON/.test(e.message))
  assert.throws(() => decodeSnapshot(bytes('{"segments": [], "x": NaN}')), /NaN or Infinity/)
  assert.throws(() => decodeSnapshot(bytes('{"segments": "NaN" ')), (e) => !/NaN or Infinity/.test(e.message))
  assert.throws(() => decodeSnapshot(new Uint8Array([0x7b, 0xff, 0xfe])), /not valid UTF-8/)
})
