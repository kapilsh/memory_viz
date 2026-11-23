// The sample snapshots that ship with the app.
//
// Each one is a real capture from a real GPU (the one exception is labelled
// as synthetic), recorded by scripts/make_test_snapshots.py. The prose here is
// hand-written; the numbers come from src/samples.stats.json, which is measured
// off the actual files by scripts/make_samples_manifest.mjs, so a regenerated
// sample cannot leave a stale figure behind on the landing page.
//
// They are fetched on click, never on page load, so having fifteen of them costs
// a visitor nothing until they ask for one.

import stats from './samples.stats.json'

/**
 * `group` sorts them into the two things a visitor might be here for: seeing
 * what a real problem looks like, or checking the viewer survives a snapshot
 * with nothing in it.
 */
const SAMPLES = [
  {
    file: '02-training-adam.pickle',
    title: 'Training step',
    blurb: 'A transformer mid-training: parameters, gradients and Adam state all live at once. Start here — the Allocations view splits the three apart by the line that made them.',
    group: 'typical',
    look: 'allocations',
  },
  {
    file: '03-fragmented.pickle',
    title: 'Fragmented',
    blurb: 'Large and small allocations interleaved, then only the large ones freed. Every survivor pins the segment it sits in, so the free space is stranded in pieces too small to reuse.',
    group: 'typical',
    look: 'segments',
  },
  {
    file: '04-oom.pickle',
    title: 'Out of memory',
    blurb: 'Allocating 1 GiB at a time until the card says no, then a second smaller request that also fails. The timeline marks where they fired and the panel shows what was asked for.',
    group: 'typical',
    look: 'overview',
  },
  {
    file: '07-leak.pickle',
    title: 'Leaking activations',
    blurb: 'Every step appends its output to a list that is never cleared. The timeline is the giveaway: a staircase that climbs and never comes back down.',
    group: 'typical',
    look: 'overview',
  },
  {
    file: '17-torch-compile.pickle',
    title: 'torch.compile',
    blurb: 'A training loop under torch.compile, recorded with compile_context=True. Hover a band on the timeline: allocations made inside the compiled graph name their region, and the stack runs from inductor\'s generated code back to the line that called the model.',
    group: 'typical',
    look: 'overview',
  },
  {
    file: '01-inference-clean.pickle',
    title: 'Clean inference',
    blurb: 'Forward passes under no_grad, nothing retained. What healthy looks like, for contrast — though even here a third of the reserved memory is idle.',
    group: 'typical',
    look: 'overview',
  },
  {
    file: '08-small-pool.pickle',
    title: 'Small-pool churn',
    blurb: 'Two thousand sub-1 MiB tensors with holes punched through them. The allocator keeps these in a separate pool it will never lend to a large allocation.',
    group: 'typical',
    look: 'segments',
  },
  {
    file: '10-expandable-segments.pickle',
    title: 'expandable_segments:True',
    blurb: 'The same training run with expandable segments turned on. Thirty segments collapse to two, and the largest free block goes from 24 MiB to 88 — this is the fix the overview suggests when fragmentation is high.',
    group: 'typical',
    look: 'segments',
  },
  {
    file: '12-cuda-graphs.pickle',
    title: 'CUDA graphs',
    blurb: 'Five batch sizes captured into one shared pool, the way serving engines do it, beside a smaller model captured into a pool of its own. The overview splits reserved memory by pool: the lone graph costs about as much as all five that share.',
    group: 'pools',
    look: 'overview',
  },
  {
    file: '13-cudagraph-trees.pickle',
    title: 'torch.compile, reduce-overhead',
    blurb: 'A training loop under cudagraph trees. Between replays the graph pool is the biggest thing on the card, and nothing in it is live — the graphs\' working set, kept at fixed addresses so replay can reuse it.',
    group: 'pools',
    look: 'overview',
  },
  {
    file: '14-mempool.pickle',
    title: 'torch.cuda.MemPool',
    blurb: 'A KV cache fenced into a pool of its own, and a scratch pool used for one burst then half freed. The freed half stays reserved in the scratch pool, out of reach of the default pool next to it.',
    group: 'pools',
    look: 'segments',
  },
  {
    file: '16-named-pools.pickle',
    title: 'Named pools, tagged phases',
    blurb: 'Recorded on torch 2.16, whose trace events carry user_metadata and a pool id. Pools named with _set_memory_metadata({"pool": …}) show up by name, every block shows the phase it was allocated in, and one buffer carries an _annotate_tensor note. Backward is barely tagged: it runs on autograd\'s own thread, and the metadata is per-thread.',
    group: 'pools',
    look: 'overview',
  },
  {
    file: '06-truncated-trace.pickle',
    title: 'Truncated trace',
    blurb: 'Recorded with max_entries far too small, so the ring buffer wrapped and the trace begins mid-run. The curve shape is real; the baseline is shifted and flagged rather than quietly clamped.',
    group: 'edge',
    look: 'overview',
  },
  {
    file: '05-no-trace.pickle',
    title: 'No trace recorded',
    blurb: 'A dump without _record_memory_history. The segment map still works — it is the end state — but there is no history and no allocation stacks to attribute.',
    group: 'edge',
    look: 'overview',
  },
  {
    file: '09-empty.pickle',
    title: 'Empty',
    blurb: 'A CUDA context with nothing allocated. Zero segments, zero bytes, every ratio undefined.',
    group: 'edge',
    look: 'overview',
  },
  {
    file: '11-multi-gpu-SYNTHETIC.pickle',
    title: 'Two devices',
    blurb: 'Two single-GPU captures stitched into one file so the device picker has something to switch between. The bytes are real; the file is not — no run ever produced it.',
    group: 'edge',
    look: 'overview',
    synthetic: true,
  },
]

/** `04-oom.pickle` -> `oom`: the example's name in its URL (#/example/oom). */
export const sampleId = (file) => file.replace(/^\d+-/, '').replace(/\.pickle$/, '').toLowerCase()

/** Samples with their measured numbers attached, dropping any whose file went away. */
export const samples = SAMPLES
  .filter((s) => stats[s.file])
  .map((s) => ({ ...s, ...stats[s.file], id: sampleId(s.file) }))

export const sampleById = (id) => samples.find((s) => s.id === id) ?? null

export const groups = [
  { id: 'typical', label: 'What a problem looks like' },
  { id: 'pools', label: 'Private pools: CUDA graphs and MemPool' },
  { id: 'edge', label: 'Awkward snapshots' },
]
