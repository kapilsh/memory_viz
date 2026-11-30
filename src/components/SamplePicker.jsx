import { bytes, pct, count } from '../lib/format.js'
import { hrefFor } from '../lib/route.js'
import { samples, groups } from '../samples.js'

/**
 * The list of shipped snapshots.
 *
 * Each card leads with what you will see rather than with the filename, and
 * carries the measured headline numbers so the choice can be made without
 * opening three of them. Each is a plain link to the example's own page
 * (#/example/<id>), which fetches the file, so none of this costs anything
 * until a card is picked -- and a card can be opened in a new tab or shared.
 *
 * A card names the overview tab, so picking one always starts there, even for
 * an example that is already open in another tab of the app. (The sidebar's
 * links name no tab, so switching between open snapshots keeps each one's.)
 */
export default function SamplePicker() {
  return (
    <div className="samples">
      {groups.map((g) => {
        const inGroup = samples.filter((s) => s.group === g.id)
        if (inGroup.length === 0) { return null }
        return (
          <section key={g.id}>
            <h3>{g.label}</h3>
            <div className="sample-grid">
              {inGroup.map((s) => (
                <a key={s.file} className="sample" href={hrefFor({ page: 'example', id: s.id, tab: 'overview' })}>
                  <div className="t">
                    {s.title}
                    {s.synthetic && <span className="tag">{s.synthetic === true ? 'synthetic' : s.synthetic}</span>}
                  </div>
                  <div className="b">{s.blurb}</div>
                  <div className="m num">{facts(s)}</div>
                </a>
              ))}
            </div>
          </section>
        )
      })}
    </div>
  )
}

/** The two or three numbers that distinguish this sample from the others. */
function facts(s) {
  const out = []
  if (s.reserved > 0) {
    out.push(`${bytes(s.reserved)} reserved`)
    out.push(`${pct(s.utilisation)} used`)
  } else {
    out.push('nothing allocated')
  }
  if (s.devices > 1) { out.push(`${s.devices} devices`) }
  if (s.pools > 1) { out.push(`${s.pools} pools`) }
  if (s.oomEvents > 0) { out.push(`${s.oomEvents} OOM`) }
  if (!s.hasTrace) {
    out.push('no trace')
  } else if (s.truncated) {
    out.push('trace wrapped')
  } else if (s.traceEvents) {
    out.push(`${count(s.traceEvents)} events`)
  }
  return out.join(' · ')
}
