// Where the visitor is, kept in the URL hash so every page has a link.
//
//   #/                           drop a snapshot
//   #/examples                   the shipped example snapshots
//   #/example/<id>[/<tab>]       one example, opened (shareable: it refetches)
//   #/snapshot/<id>[/<tab>]      a file the visitor opened (this tab only)
//
// The hash rather than the path because the site is static (GitHub Pages):
// /memory_viz/example/oom would be a 404 before any of this code ran.

import { useSyncExternalStore } from 'react'

/** @returns {{page: 'home'|'examples'|'example'|'snapshot', id?: string, tab?: string}} */
export function parseHash(hash) {
  const parts = String(hash ?? '').replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent)
  const [page, id, tab] = parts
  if (page === 'examples') { return { page: 'examples' } }
  if ((page === 'example' || page === 'snapshot') && id) { return { page, id, ...(tab ? { tab } : {}) } }
  return { page: 'home' }
}

export function hrefFor(r) {
  if (!r || r.page === 'home') { return '#/' }
  if (r.page === 'examples') { return '#/examples' }
  const tail = r.tab ? `/${encodeURIComponent(r.tab)}` : ''
  return `#/${r.page}/${encodeURIComponent(r.id)}${tail}`
}

const listeners = new Set()
const current = () => (typeof location === 'undefined' ? '' : location.hash)
let cached = { hash: null, route: null }
function snapshot() {
  const h = current()
  if (h !== cached.hash) { cached = { hash: h, route: parseHash(h) } }
  return cached.route
}
const SERVER = parseHash('')

function subscribe(fn) {
  listeners.add(fn)
  // Back/Forward over entries made by pushState fire popstate; a typed or
  // clicked #link fires hashchange. Either way, re-read the hash.
  if (listeners.size === 1 && typeof window !== 'undefined') {
    window.addEventListener('hashchange', notify)
    window.addEventListener('popstate', notify)
  }
  return () => {
    listeners.delete(fn)
    if (listeners.size === 0 && typeof window !== 'undefined') {
      window.removeEventListener('hashchange', notify)
      window.removeEventListener('popstate', notify)
    }
  }
}
function notify() { for (const fn of listeners) { fn() } }

export function useRoute() {
  return useSyncExternalStore(subscribe, snapshot, () => SERVER)
}

/**
 * Go somewhere. `replace` rewrites the current history entry instead of adding
 * one: switching tabs inside a snapshot should not make Back walk the tabs.
 */
export function navigate(to, { replace = false } = {}) {
  if (typeof location === 'undefined') { return }
  const href = typeof to === 'string' ? to : hrefFor(to)
  if (href === current() || (href === '#/' && current() === '')) { return }
  if (replace) {
    history.replaceState(history.state, '', href)
  } else {
    history.pushState(history.state, '', href)
  }
  notify()
}
