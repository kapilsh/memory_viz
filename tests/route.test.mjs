import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

import { parseHash, hrefFor } from '../src/lib/route.js'
import { useStore, entryRoute } from '../src/store.js'

const here = dirname(fileURLToPath(import.meta.url))
const sample = (f) => {
  const b = readFileSync(join(here, '..', 'public', 'samples', f))
  return { name: f, buffer: b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }
}

test('hash routes parse and print back the same', () => {
  for (const [hash, route] of [
    ['', { page: 'home' }],
    ['#/', { page: 'home' }],
    ['#/examples', { page: 'examples' }],
    ['#/example/oom', { page: 'example', id: 'oom' }],
    ['#/example/oom/timeline', { page: 'example', id: 'oom', tab: 'timeline' }],
    ['#/snapshot/k3x9a/history', { page: 'snapshot', id: 'k3x9a', tab: 'history' }],
    ['#/nonsense/here', { page: 'home' }],
    ['#/example', { page: 'home' }],
  ]) {
    assert.deepEqual(parseHash(hash), route, hash)
  }
  for (const r of [{ page: 'examples' }, { page: 'example', id: 'oom', tab: 'timeline' }, { page: 'snapshot', id: 'ab12' }]) {
    assert.deepEqual(parseHash(hrefFor(r)), r)
  }
  assert.equal(hrefFor({ page: 'home' }), '#/')
})

test('open snapshots: each keeps its own view, and closing the active one clears it', async () => {
  const s = useStore.getState
  const a = await s().add(sample('04-oom.pickle'), { exampleId: 'oom', title: 'Out of memory', tab: 'segments' })
  const b = await s().add(sample('03-fragmented.pickle'))
  assert.equal(a, 'ex-oom')
  assert.ok(b && b !== a)
  assert.equal(s().snapshots.length, 2)
  assert.equal(s().model, null, 'adding does not switch')

  s().activate(a)
  assert.equal(s().tab, 'segments', 'an example opens on its interesting view')
  s().showHistory(5)
  s().activate(b)
  assert.equal(s().tab, 'overview')
  assert.equal(s().fileName, '03-fragmented.pickle')
  s().setTab('segments')
  s().activate(a)
  assert.equal(s().tab, 'history')
  assert.equal(s().historyAt, 5, 'switching back lands where it was left')
  s().activate(b)
  assert.equal(s().tab, 'segments')

  assert.deepEqual(entryRoute(s().snapshots[0], 'history'), { page: 'example', id: 'oom', tab: 'history' })
  assert.deepEqual(entryRoute(s().snapshots[1]), { page: 'snapshot', id: b })

  // Opening the same example again replaces it rather than listing it twice.
  await s().add(sample('04-oom.pickle'), { exampleId: 'oom', title: 'Out of memory' })
  assert.equal(s().snapshots.length, 2)

  // The timeline moved onto the overview: a link to the old tab lands there.
  const c = await s().add(sample('07-leak.pickle'), { exampleId: 'leak', tab: 'timeline' })
  assert.equal(s().snapshots.find((e) => e.id === c).view.tab, 'overview')
  s().remove(c)

  s().remove(a)
  assert.equal(s().activeId, b, 'closing another one leaves the active one shown')
  s().remove(b)
  assert.equal(s().activeId, null)
  assert.equal(s().model, null)
  assert.equal(s().snapshots.length, 0)

  assert.equal(await s().add({ name: 'junk.pickle', buffer: new ArrayBuffer(8) }), null)
  assert.match(s().error, /^junk\.pickle: /)
})
