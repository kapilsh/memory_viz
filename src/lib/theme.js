// Light or dark. With no choice saved the page follows the system setting,
// live; once the toggle is used, that choice sticks (per browser).
//
// index.html sets data-theme on <html> before the first paint, with the same
// rule as `initialTheme`, so a light-mode visitor never sees a dark flash.

const KEY = 'memory-viz-theme'
// What the key was called while the app was named oomscope: still read, so a
// choice made then is not lost. Writes go to KEY only.
const OLD_KEY = 'oomscope-theme'
const query = () => (typeof matchMedia === 'function' ? matchMedia('(prefers-color-scheme: light)') : null)

function saved() {
  try {
    const t = localStorage.getItem(KEY) ?? localStorage.getItem(OLD_KEY)
    return t === 'light' || t === 'dark' ? t : null
  } catch {
    return null
  }
}

function system() { return query()?.matches ? 'light' : 'dark' }

/** @returns {'light'|'dark'} */
export function initialTheme() {
  if (typeof document !== 'undefined') {
    const t = document.documentElement.dataset.theme
    if (t === 'light' || t === 'dark') { return t }
  }
  return saved() ?? system()
}

export function applyTheme(t, remember) {
  if (typeof document !== 'undefined') { document.documentElement.dataset.theme = t }
  if (remember) {
    try { localStorage.setItem(KEY, t) } catch { /* private mode: still applies, just not remembered */ }
  }
}

/** Call `onChange(theme)` when the system setting flips, unless a choice is saved. */
export function followSystem(onChange) {
  const q = query()
  if (!q) { return () => {} }
  const fn = () => { if (!saved()) { onChange(system()) } }
  q.addEventListener('change', fn)
  return () => q.removeEventListener('change', fn)
}
