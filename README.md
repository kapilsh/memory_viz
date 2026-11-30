# memory viz

*See what your PyTorch memory snapshot is actually holding.*

**[www.kapilsharma.dev/memory_viz](https://www.kapilsharma.dev/memory_viz/)**

Drop in the `.pickle` from `torch.cuda.memory._dump_snapshot()` (or the same snapshot as JSON) and get the answer to the
question you opened it with: **why is the allocator holding 40 GiB when my tensors are 12?**

Nothing to hand? **[Examples](https://www.kapilsharma.dev/memory_viz/#/examples)** has sixteen
real captures to pick from — a leak, a fragmented heap, a genuine OOM, the same run with
`expandable_segments` on, CUDA graphs, `MemPool`s and pools named with `user_metadata` — each
with its own link (`#/example/oom`, say), opening on the view it is interesting in.

Open as many snapshots as you like: each one you open or drop joins a sidebar, and switching
between them keeps the tab, device and pool you were on in each. The URL follows along
(`#/example/oom/timeline`), so Back and Forward move between snapshots and an example's link can
be shared. A file you opened yourself is only kept for that browser tab.

Everything runs in the browser. The file is never uploaded, and nothing inside it is executed.

## What it shows

| View | What it answers |
| --- | --- |
| **Overview** | Where to start. Six end-state numbers in one row — reserved, allocated, utilisation, free-but-reserved, fragmentation, rounding waste — then the timeline right under them (below), then a plain-language read of what the numbers mean: fragmentation, rounding waste, small-pool memory your activations can never use. |
| **Segments** | The memory map: every segment `cudaMalloc` handed over, drawn to scale, block by block. A row that is mostly grey with orange specks is a segment that can neither be released nor reused. Click any block for the stack that allocated it. |
| **Structure** | The allocator's own hierarchy as a graph: device → pool → free list (pool × large/small × stream, the set a request can actually reuse from) → segment → the line of code holding it. Heights are bytes, ribbons split live from cached. Click any node to follow its bytes through; a segment opens its blocks, a block its stack, a source every segment it pins. |
| **Allocations** | Every live block grouped by the line in *your* code that made it. This is usually where the investigation ends. |
| **Overview: the timeline** | Every allocation (or segment) over the recorded trace as its own band, stacked the way PyTorch's `memory_viz` draws its active memory timeline, with reserved drawn over it and OOM events marked. A step up in reserved that never comes back down, while the stack stays flat, is fragmentation happening in front of you. Drag or ctrl/⌘-scroll to zoom; or, as in `memory_viz`, use the whole-trace strip under the chart — drag across it to show that range, drag its window to pan or its edges to resize, and it follows whatever the chart is showing. Search by address (one inside a block finds the block) or by stack frame, file, function or metadata: what matches stays in colour, and Enter steps through the matches, pinning each. Hover for the line or the full stack that made a band; click to pin it with its lifetime; colour by allocation or by source line. It is rasterised per pixel rather than drawn as one polygon per allocation, so a million-event trace stays interactive with nothing summarised away. Snapshots recorded with `compile_context=True` show the compiled region each band came from; with FX traces, the graph node and the model line behind generated code; for a backward-pass allocation, the forward-pass stack that created its tensor. |
| **History** | The allocator's state at any event, like PyTorch's `memory_viz` allocator state history: pick an event (or scrub the strip, or step with the arrow keys) and every segment and block is drawn as it stood right after it. Jump in from an OOM to see what was free, and in what pieces, when the request failed — or from a pinned band to see where it landed. Rebuilt in one backward pass from the snapshot, so stepping costs a scan, not a replay. |

## Private pools

CUDA graphs, `torch.compile(mode="reduce-overhead")`, `torch.cuda.MemPool` and symmetric-memory
pools all allocate from *private* pools, which a snapshot tags with `segment_pool_id`. A free
block in one pool cannot serve an allocation from another, so when a snapshot has any, a pool
picker appears under the tabs and every view — numbers, segment map, blame, timeline — can be
narrowed to one pool. The overview adds a per-pool table and calls out memory that is free but
walled off.

The snapshot records a pool's id and nothing else about it, so memory viz says how it decided what
each pool is:

| Pool | How it is recognised |
| --- | --- |
| Default | id `(0, 0)` |
| CUDA graph, own pool | id `(N, 0)` — torch numbers capture-private pools this way |
| CUDA graph, cudagraph trees | id `(0, N)`, allocated from `torch/_inductor/cudagraph_trees.py` |
| CUDA graph, shared handle | id `(0, N)`, every segment on a side stream — *inferred*, and labelled so |
| Symmetric memory | id `(0, N)`, allocated from `torch.distributed._symmetric_memory` |
| MemPool | any other `(0, N)`. NCCL / symmetric pools built as `MemPool(allocator, symmetric=True)` are indistinguishable from this |

How a pool's timeline is split depends on the torch that recorded it. Newer torch (2.16 nightlies
on) stamps a `pool_id` on every trace event, and memory viz uses it as is. Older traces carry no
pool id, so each event is placed by address inside a segment that survives to the snapshot,
after that segment's own `segment_alloc`. That is close to exact for private pools, whose
segments live as long as their owner; events in segments released before the snapshot are
counted against the default pool, and the timeline says which of the two it did.

### Naming pools, and other `user_metadata`

A snapshot never names a pool, but newer torch lets you label what you allocate:

```python
torch.cuda.memory._set_memory_metadata({"pool": "weight-staging"})
with torch.cuda.use_mem_pool(staging_pool):
    slots = [torch.empty(...) for _ in range(4)]
torch.cuda.memory._set_memory_metadata("")

torch.cuda.memory._annotate_tensor(slots[0], "prefetched first")   # a note, after the fact
```

The string lands as `user_metadata` on trace events only — never on segments or blocks — so
memory viz replays the trace to carry it onto what is alive at the snapshot: every live block shows
the metadata of the `alloc` that made it plus any annotations, every segment the metadata of its
`segment_alloc`. A pool whose events carry a JSON object with a `pool` (or `name`) field is shown
by that name; any other string is shown as written, on pools, segments, blocks, allocation
sources and the timeline cursor, and the allocations filter searches it.

Two things to know when tagging. It needs `_record_memory_history` running, since it only
exists on trace events. And it is per thread: `loss.backward()` allocates on autograd's own
thread, so a `{"phase": "backward"}` set around it labels almost nothing — the sample recorded
for this shows exactly that. It also needs the native caching allocator; a `MemPool` backed by a
pluggable allocator qualifies, a whole-process `change_current_allocator` does not (and that
gives no snapshot at all).

One thing no snapshot can show: in torch 2.8, `torch.distributed._symmetric_memory.empty()` maps
its memory itself, around the caching allocator, so those buffers never appear in a snapshot.

## Recording a snapshot

```python
torch.cuda.memory._record_memory_history(max_entries=100_000)

# ... run your model, or catch the OOM ...

torch.cuda.memory._dump_snapshot("snap.pickle")
torch.cuda.memory._record_memory_history(enabled=None)
```

A snapshot saved as JSON works too, as it does in PyTorch's `memory_viz`:

```python
import json
with open("snap.json", "w") as f:
    json.dump(torch.cuda.memory._snapshot(), f)
```

It reads the same as the pickle, but it is much bigger: pickle stores each stack frame once and
JSON writes it out at every use, so the examples here are 30–40× larger as JSON. Past about
512 MiB a browser cannot hold the file as one string, so for a long run, keep the pickle.

`max_entries` caps a ring buffer. If it wraps, the trace starts mid-run and memory viz says so
rather than drawing a curve that begins at a lie.

## Why not the built-in viewer

PyTorch ships one at [pytorch.org/memory_viz](https://pytorch.org/memory_viz), and it is good at
what it does: every allocation as its own rectangle, faithfully. This one is pointed at a
narrower question. Three differences do the work:

- **Stacks are filtered.** A captured stack is ~50 frames, of which ~45 are the allocator, the
  dispatcher, autograd codegen and CPython's eval loop. memory viz classifies each frame as your
  code / an installed package / runtime, and blames the innermost frame you can actually change.
- **Allocations are grouped.** "3,000 live blocks" becomes "the optimizer, 98 MiB, 96 blocks".
- **The numbers are interpreted.** Fragmentation is reported as *the largest free block against
  total free*, because that ratio — not the free total — is what decides whether your next
  allocation fails.

It is also faster on big snapshots, while drawing more of them: PyTorch's `memory_viz` draws the 15,000
largest allocations and folds the rest into one summary band, where this one's timeline draws
every allocation.
Measured in the same headless Chrome on snapshots from a real training run (recorded with
`scripts/make_big_snapshot.py`, torch's default Python + C++ stacks), against `memory_viz` at
pytorch commit `d8e03bb`:

| | 100k events (14 MB) | 1M events (147 MB) | 3M events (440 MB) |
|---|---|---|---|
| open, to the timeline drawn | **0.14 s** vs 0.35 s | **0.72 s** vs 2.2 s | **1.9 s** vs 6.4 s |
| allocator state history | **0.04 s** vs 0.76 s | **0.12 s** vs 7.3 s | **0.27 s** vs over 10 min |
| main thread per zoom step | **8 ms** vs 12–20 ms | **7–9 ms** vs 18–26 ms | **6–7 ms** vs 22–24 ms |
| main thread per hover, worst | **16 ms** vs 33 ms | **20 ms** vs 109 ms | **17 ms** vs 335 ms |
| JS heap after opening | **29 MiB** vs 96 MiB | **456 MiB** vs 944 MiB | **1.4 GiB** vs 2.6 GiB |

The timeline is drawn a pixel column at a time from typed arrays, in a worker, so zooming costs
the pixels on screen rather than the allocations in the trace; stacks are interned once, so
colouring by source line and searching cost a pass over distinct stacks (a 1M-event trace has a
few hundred), not over every frame of every allocation.

## Development

```bash
npm install
npm run dev      # http://localhost:5173
npm run lint
npm test         # the snapshot reader, against fixtures Python wrote
npm run smoke    # render every view against every shipped sample
npm run samples  # remeasure src/samples.stats.json from public/samples/
npm run build    # -> docs/, which CI deploys

# performance: record a big snapshot on a GPU, then time each stage on it
python scripts/make_big_snapshot.py big-1m.pickle 1000000
node --max-old-space-size=8000 scripts/bench.mjs big-1m.pickle
```

### Tests

The unpickler is the one piece where being subtly wrong looks like being right: a misread length
prefix still returns a plausible tree. So it is checked against ground truth rather than by eye.

`scripts/make_fixtures.py` writes each fixture twice — once as Python pickles it, once as
Python's `json` sees it — across protocols 2 through 5, covering every value shape a snapshot
contains and the edges a hand-written decoder gets wrong (integers either side of each opcode's
width boundary, negative longs, memoised shared objects, tuples). `npm test` decodes the pickle
and compares against the JSON.

It was also checked against a real 768 KB snapshot from an actual training run: decoded in JS and
in Python, both serialised to sorted JSON, compared byte for byte. They matched.

`npm run smoke` is the other half — a build only proves the modules parse, so this renders the
landing page and all four views against every shipped sample, failing if any of them throws or
comes back empty. Its floors are per view: a trace-less snapshot *should* render a short
timeline telling you how to record one, and that is not a failure.

### The sample snapshots

`public/samples/` holds sixteen captures, regenerated by `scripts/make_test_snapshots.py`
(needs a GPU). They are chosen for the states a viewer has to survive, not just the
photogenic ones — a snapshot with no trace, one whose trace ring buffer wrapped, and one with
nothing allocated at all are the three that break naive parsers.

Each scenario runs in its own subprocess, which is not fussiness: the caching allocator's state
is global and sticky, so two scenarios in one process contaminate each other's segments, and
`expandable_segments` can only be set before the CUDA context exists.

One exception: `11-multi-gpu-SYNTHETIC.pickle` is stitched from two single-GPU captures by
`scripts/make_multi_gpu_snapshot.py`, because the machine these were recorded on has one GPU and
the device picker needs something to switch between. Its bytes are real; the file is not, and it
is labelled as such in the picker.

`16-named-pools.pickle` needs a newer torch than the rest — one that writes `pool_id` and
`user_metadata` on trace events (it was recorded on a 2.16 nightly). Run that one scenario from
an environment that has it: `python scripts/make_test_snapshots.py named_pools`.

The headline numbers on each card are measured from the files by
`scripts/make_samples_manifest.mjs` into `src/samples.stats.json`, never typed by hand. CI
regenerates it and fails on a diff, so a regenerated sample cannot leave a stale figure on the
examples page.

`scripts/check_snapshots.mjs` prints what every sample parses to — useful for picking which one
to open when working on a particular view.

The samples add ~9 MB to the repo but nothing to page weight: the built page is ~276 KB and a
sample is fetched only when its card is clicked.

### A note on unpickling

Unpickling arbitrary files is famously unsafe, because the format is a little stack machine with
opcodes that import modules and call them. `src/lib/unpickle.js` implements only the value
opcodes — dicts, lists, tuples, strings, numbers, bools, the memo. `GLOBAL`, `REDUCE`, `BUILD`
and friends are refused by name with an explanatory error. There is no code path that constructs
an object, so a hostile `.pickle` has nothing to reach.

## License

[MIT](LICENSE)
