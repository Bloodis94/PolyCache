# PolyCache

**A persistent, engine-independent cache of attention KV rows for local inference of hybrid models (attention +
recurrent layers).**

PolyCache keeps the KV rows of prompts already read in a tree of immutable 128-token blocks, in two tiers (RAM and
disk), and gives them back to the engine when a new request starts with a prefix seen before. It also carries the
engine-side logic that resumes a request from those rows (`BlockResume`). It is meant for coding agents (Claude Code
and the like) served by a local model: such agents send tens of thousands of nearly identical tokens on every turn,
and reading them again takes minutes.

PolyCache is the **RAM ↔ disk** tier: the persistent tree and the resume by replay. It does not manage VRAM (see
[Where it sits](#where-it-sits-ram--disk-not-vram)).

The first engine that uses it is `strata-poly` from [PolyStrata](https://github.com/simplexai-labs/PolyStrata), with
Tiel Coder 35B-A3B (architecture `qwen35moe`: 10 attention layers and 30 recurrent GDN layers) on a 16 GB Tesla V100.

> **Status: proof of concept, `v0.1.0-poc`.** The block cache and `BlockResume` (replay and anchors) are covered by
> tests without a GPU and were measured inside `strata-poly` on one machine; the block cache was also measured inside
> the `strata` engine on the same machine. Tree successor prefetch is implemented, unit-tested without a GPU, and
> measured once, on one machine.

---

## How this was built

PolyCache is a vibe-coding experiment by Alessandro Pirastru, who has not written production C++ before.

- The design was studied beforehand in Claude Science with Claude Fable.
- The code was written by Claude Code from the author's instructions; the commits record the assisting model in their
  `Assisted-by` trailers (Claude Opus 5.5 in every commit so far).
- The author validated it through the [measurements](#measurements) below, taken on one machine, not through a
  line-by-line review. A line-by-line review by a C++ developer has not happened yet.
- The author has used the block cache as his daily setup for about a week, for chat through Open WebUI and for
  Claude Code sessions. That is experience, not a measurement.

Treat it as a proof of concept.

---

## Contents

- [Why it exists](#why-it-exists)
- [Where it sits: RAM ↔ disk, not VRAM](#where-it-sits-ram--disk-not-vram)
- [The idea: only the KV is cached, the state is rebuilt](#the-idea-only-the-kv-is-cached-the-state-is-rebuilt)
- [How it differs from strata-poly's conversation cache](#how-it-differs-from-strata-polys-conversation-cache)
- [Architecture](#architecture)
- [The `KvCacheProvider` interface](#the-kvcacheprovider-interface)
- [Implementation](#implementation)
- [Engine side: `BlockResume`](#engine-side-blockresume)
- [Tree successor prefetch](#tree-successor-prefetch)
- [Integration with the engines](#integration-with-the-engines)
- [Measurements](#measurements)
- [Build and test](#build-and-test)
- [Known limits and roadmap](#known-limits-and-roadmap)
- [License](#license)

---

## Why it exists

### The workload: a coding agent on a local model

Claude Code builds every request as `tools → system → messages` and sends the whole conversation again on every
turn. Anthropic's API makes this workload cheap with prompt caching: a prefix identical byte for byte to one seen
before is not computed again. A local server has to do the same, or every turn reads everything again. With Tiel on
the V100, prefill runs at ~1100 tokens/s, so a 135K-token context costs ~3 minutes of reading.

### What `strata-poly` already offered, and where it stopped

`strata-poly` has an in-RAM *conversation cache* that works well in the simple case: 44–88 tokens read again per turn
on the main session. On the real workload, though, it showed structural limits:

| Problem | Measured effect |
| --- | --- |
| **No persistence.** The disk spill uses unnamed temporary files, which vanish at exit. | Every server restart starts from zero: ~176 s to read 135K tokens again. |
| **The cache unit is a whole conversation**, evicted LRU per conversation. | Near-duplicates fill the RAM (26 conversations, from 33.7 to 53 GB). The common trunk does not outlive the leaves. |
| **Linear search**: the new prompt is compared token by token with every slot (`common()`). | The cost grows with the number of parked conversations. |
| **Resume only from recurrent-state checkpoints** (~63 MiB each, at most 24 per conversation, one every 2048 tokens). | A variant of the prompt reads again back to the previous checkpoint: hundreds or thousands of tokens. |
| **The spill is read from the mechanical disk** once the bytes leave the page cache. | A restore of 30720 tokens took 13.6 s. |

### The goal

A DeepSeek/Anthropic-style prefix tree that is:

- indexed by hash;
- shared across conversations;
- **persistent across restarts**;
- hot branches in RAM, cold ones on disk;
- maintained by background threads, never on the request's path.

Any engine can use it, provided it can save and load its own KV rows.

---

## Where it sits: RAM ↔ disk, not VRAM

The VRAM ↔ RAM tier is the engines' own. Both engines, `strata-poly` and `strata`, already stream K/V between pinned
host RAM and a VRAM window with `--kv-resident N`:

- `strata-poly` keeps a ring of the last N rows in VRAM plus two alternating staging buffers of up to 8192 rows: the
  next chunk is copied host→device while the current one is computed, and the pieces are merged exactly;
- the `strata` engine keeps a pool of VRAM pages with on-demand copies.

PolyCache is the tier below: the persistent tree of blocks in RAM and on disk, and the resume by replay
(`BlockResume`), which loads the cached rows into the engine through its `load_rows()`. Its successor prefetch moves
blocks from disk to RAM only, so that the engine's VRAM streaming of a known path does not wait for the disk.

```
 VRAM window  ◄── engine (--kv-resident streaming) ──►  host RAM: the engine's K/V
                                                             ▲
                                                             │ load_rows() / save_rows()
                                                             ▼
                                         PolyCache:  RAM tier  ◄── fetch / prefetch / writer ──►  disk tier
```

---

## The idea: only the KV is cached, the state is rebuilt

A hybrid model needs **two** things to resume at position *p*:

1. the KV rows of the attention layers for tokens `[0, p)`. They grow with *p*: for Tiel, 2.88 MB every 128 tokens;
2. the **recurrent state** of the GDN layers at *p*. Its size is fixed, but large: ~63 MiB.

Classic caches for hybrid models save the state at a few points (checkpoints) and resume only from there. One state
every 128 tokens would cost ~22 times the KV of the same stretch, so checkpoints have to stay sparse, and that makes
resuming coarse.

PolyCache makes a different choice: **the cache never stores the recurrent state**. It holds only KV rows, exact,
block by block. When a state at *r* is needed, the engine:

1. loads the exact KV rows `[0, r)` from the cache;
2. sets the recurrent state to empty at `s = r − K`;
3. reads the K tokens `[s, r)` again to rebuild the state. This pass also recomputes the KV rows of that stretch;
4. puts the exact rows `[s, r)` back in place, over the ones just recomputed.

The assumption it rests on: GDN layers have a gated, decaying memory, so the state at *r* depends mostly on the last
tokens. A state rebuilt over K = 128 tokens is a good enough approximation, because long-range information flows
through attention anyway, and attention sees the exact KV. This is an assumption to check with measurements, not a
guarantee (see [Measurements](#measurements)).

What it buys:

- **Fine-grained resume**: with grain 128 and K = 128, at most ~255 tokens plus the new message are read again,
  against the hundreds or thousands of a checkpoint resume.
- **Space**: KV only, no 63 MiB state per resume point. 1 GiB holds ~47K tokens.
- **A simple contract**: the cache sees only tokens and opaque bytes. The recurrent state, the architecture-specific
  part, stays entirely in the engine.

Blocks computed *after* an approximate resume carry the `kFromReplay` flag, so the drift can be measured and, later,
handled by a policy of its own.

Exact states are not thrown away altogether: `BlockResume` keeps a few of them in RAM as *anchors* (never on disk,
never in the tree), so that conversations taking turns, and the same request sent again, resume without a replay
(see [Engine side](#engine-side-blockresume)).

---

## How it differs from strata-poly's conversation cache

| | Conversation cache (`conversations.hpp`) | PolyCache |
| --- | --- | --- |
| Unit | whole conversation, with blobs shared by reference | immutable 128-token block |
| Index | none: linear token comparison with every slot | 128-bit hash chain, lookup on metadata only |
| Content | KV + recurrent states at the checkpoints | KV only; state rebuilt by the engine (replay of K tokens) or taken from an anchor in RAM |
| Resume granularity | a checkpoint every 2048 tokens (at most 24) | 128 tokens + K |
| Eviction | LRU per conversation | LRU per block, deepest first among equals (the trunk stays) |
| Disk | unnamed temporary spill, lost at exit | append-only segments + checksummed index, **persistent** |
| Restart | empty cache | the index is loaded (not the bytes); blocks are read on demand |
| Integrity | not checked | checksum per block and per record; a damaged block leaves the tree |
| Separation from the engine | part of the engine | abstract interface with no engine type, replaceable |
| Different models or settings | one cache per process | separate folders per compatibility key, side by side |
| Prefetch | none | the most recently used continuation below the sequence's end, from disk to RAM (optional, measured once) |

---

## Architecture

```
 request (tokens) ──► engine
                        │
                        ▼
              BlockResume<Engine>   (src/block_resume.hpp, header only)
                        │  resume(): the way that reads the fewest tokens
                        │    extend: the request goes on from the live sequence
                        │    anchor: an exact state kept in RAM (n-1, end of answer, turn_at)
                        │    replay: exact KV [0,r) from the cache + K tokens read again
                        │  read():   put() of every block the read completes
                        │  commit(): the remaining whole blocks; then, optionally, prefetch()
                        ▼
              KvCacheProvider   (interface: tokens, opaque bytes, a key)
                        │
          ┌─────────────┼──────────────────────┐
          ▼             ▼                      ▼
   RAM: budget,    fetcher thread         writer thread        (nice 10, lowest best-effort I/O level)
   LRU, deepest    fetches first,              │
   out first       then prefetch walks         ▼
   among equals         ▲              disk: DIR/<key>/
                        └──────────────  seg-NNNNNN.dat   rows, append-only, 1 GiB per segment
                                         index.bin        128-byte records, each with its checksum
                                         usage.bin        last use and use count
                                         key.txt          the key in clear
```

---

## The `KvCacheProvider` interface

`src/kv_cache_provider.hpp` is the only contract between engine and cache (namespace `strata::kvc`). No engine type
crosses it, only:

- **tokens**: `int32` ids;
- **KV rows**: opaque bytes, the ones the engine writes with its own `save_rows()`; the cache never interprets them;
- **compatibility key**: the model and every setting that changes what those bytes mean.

| Operation | What it does |
| --- | --- |
| `describe(Description)` | the engine declares the compatibility key, the bytes per token of the rows and the grain (128). Returns false, with the reason, when the cache cannot serve it |
| `chain(ids, n)` | the ids of the ⌊n/grain⌋ whole blocks: the hash chain |
| `match(ids, n)` | how many consecutive blocks from the start are in the cache; metadata only |
| `has(id)` | whether the block is in the cache |
| `fetch(ids)` | brings the rows of the blocks to RAM, in order, on the cache's thread. Returns a `Fetch` at once: `wait(i)` waits for block i and returns null when it is missing or damaged; from there on the chain is no longer a prefix |
| `prefetch(from, max_blocks)` | brings to RAM, on the cache's thread, up to `max_blocks` blocks of the most recently used path below block `from`. Returns at once. Default implementation: does nothing. See [Tree successor prefetch](#tree-successor-prefetch) |
| `put(id, parent, depth, flags, rows)` | keeps a block. Returns at once; the write to disk happens on the cache's thread, and a write error stays there |
| `hint(id, data, n)` | 32 reserved bytes per node, kept but not read |
| `flush()`, `stats()` | waits for the pending writes; the tree's counters (`ProviderStats`) |

`ProviderStats` counts nodes (in RAM, on disk, computed after a replay), bytes per tier, puts (dropped, written,
failed), RAM evictions, fetched blocks (from RAM, from disk, unreadable), puts not on disk yet, and, for prefetch,
`prefetched` (blocks brought from disk to RAM by `prefetch()`) and `prefetch_queued` (walks not finished).

Another cache (compressed, over the network, on another medium) can replace this one by implementing the interface
alone. Likewise, another engine can use this cache by implementing the saving and loading of its own rows and the
rebuilding of its own state.

---

## Implementation

Files: `src/block_cache.hpp` and `src/block_cache.cpp`, no external dependency beyond threads.

### Hash chain

- Block i covers tokens `[128·i, 128·(i+1))`.
- `h_0 = H(compatibility key)`, `h_i = H(h_{i−1} ‖ tokens of block i)`, with a 128-bit H (two XXH64 with different
  seeds).
- A block's id names the whole prefix up to its end. Two conversations that start the same way share the same nodes
  without comparing tokens.

### Node

Each node holds:

- parent and depth;
- a flag byte (`kFromReplay`);
- where the data is: in RAM, in a disk segment, or both;
- the checksum of the rows;
- last use and use count;
- 32 reserved bytes (`hint`).

The cache also keeps, for each block, the list of its children (built from the parent ids at load and kept up to
date as blocks come and go), which is what prefetch walks.

Blocks are immutable: written once, never changed.

### RAM

- It has a budget in bytes.
- Eviction goes by last use and, among equals, the deepest node leaves first: the common trunk (system prompt, start
  of the session) outlives the leaves.
- A block not yet written to disk is not evicted.

### Disk

Persistent across restarts, in `DIR/<key>/`, where `<key>` is the first 64 bits of `H(key)` in hex:

- `seg-NNNNNN.dat`: the rows, back to back, in append-only segments of 1 GiB. Writing is sequential, which suits a
  mechanical disk too;
- `index.bin`: fixed 128-byte records, each with its own checksum. A tail torn by a crash is cut at load;
- `usage.bin`: last use and use count, saved at exit;
- `key.txt`: the key in clear, for diagnosis.

Other rules:

- At start the index is loaded, not the bytes.
- A block evicted from RAM stays on disk.
- Every read checks the checksum: a damaged block leaves the tree and the fetch stops there.
- Past the disk budget, new blocks stay in RAM only.

### Threads and write order

- There are two threads, a writer and a fetcher, both at reduced priority: `nice 10` and the lowest best-effort I/O
  level. They do not take time away from the engine's expert threads.
- Neither holds the mutex during I/O, so a call from the request's thread waits for map work at most.
- The writer writes the data, runs `fdatasync`, then writes the index records and runs `fdatasync` again. Only then
  does the block count as on disk. A crash therefore leaves at most an index tail to cut, never a record pointing at
  data that was not written.
- Pages just written leave the page cache (`POSIX_FADV_DONTNEED`), so they do not take RAM from the model and from
  the hot tier.
- The fetcher serves fetches first; prefetch walks run only when no fetch is queued.

---

## Engine side: `BlockResume`

`src/block_resume.hpp` is a header-only template, `strata::kvc::BlockResume<E>`. It decides how a request resumes
and feeds the cache. It talks to the engine only through these members of `E`:

| Member | Use |
| --- | --- |
| `row_bytes()`, `state_bytes()` | sizes of one token's rows and of the recurrent state |
| `reset()`, `pos()`, `max_read()` | empty engine; current position; longest single read |
| `save_state(dst)`, `load_state(src, at)` | copy the recurrent state out; put a state in at position `at` (zeros: the empty state at any place) |
| `save_rows(first, n, dst)`, `load_rows(src, from, count, first, n)` | copy KV rows out of / into the engine |
| `read(tokens, n)` | read tokens (used for the replay) |

and to the cache only through `KvCacheProvider`. It is driven by the engine's generation loop: `resume(ids)` puts
the engine at the place the prompt is read from, `before()`, `inside()` and `read()` see the prompt being read, and
`commit()` runs after the request.

**Resume.** For a request of n tokens that does not simply extend the live sequence, it takes the way that reads the
fewest tokens:

- **anchor**: an exact state at a place p whose tokens the request starts with. Rows `[0, p)` come from the live
  sequence or from the cache's blocks plus the anchor's own part block; then tokens `[p, n)` are read;
- **replay**: `r` is the furthest of the common prefix with the live sequence and 128 × the blocks the cache has;
  the missing rows `[0, r)` are fetched and loaded; `s = max(0, r − K)`; the exact rows `[s, r)` are set aside, the
  state is emptied at s, tokens `[s, r)` are read to rebuild it, and the exact rows go back. It reads
  `(r − s) + (n − r)` tokens.

**Anchors.** Exact recurrent states kept in RAM, never on disk and never in the tree. Each request takes up to
three: at its prompt's n−1 (for the same request sent again), at the end of its answer (for the conversation's next
turn when another one came in between), and optionally at the place its last turn begins (`turn_at`, for templates
that write the previous turn again). A request's anchors form a slot; a bounded number of slots is kept, least
recently used out, with separate room for slots that a later request went on from.

**Writes.** Every block the prompt's read completes goes to `put()` at once, inside the read's time. `commit()` puts
the remaining whole blocks after the request. In batch mode, `commit_slot()` does the same for a slot's sequence when
its answer is done.

**Prefetch.** `set_prefetch_blocks(n)` (default 0: off) makes `commit()` end with
`prefetch(<id of the last whole block of the live sequence>, n)`. See below.

**Diagnosis** (environment variables): `STRATA_BLOCK_VERIFY=1` compares byte for byte the loaded rows and the rows put
back after a replay; `STRATA_BLOCK_SEEN=1` measures how much of a request an earlier sequence already had;
`STRATA_BLOCK_TIP_TWICE=1` times a second copy of the state at n−1. `say()` writes one log line per request with the
way taken, the counts and the times.

---

## Tree successor prefetch

**Status: implemented, unit-tested without a GPU, measured once, on one machine** (in the `strata` engine, one run
per arm: see [Qwen4 on the strata engine](#qwen4-on-the-strata-engine)).

**Purpose.** On an HDD-backed tree, the continuation of a path that was used before (a branch revisited, a
conversation resumed from an earlier point, a shared long prefix) is in RAM before the next request needs it,
instead of being read from the mechanical disk while the request waits. Prefetch moves blocks from disk to PolyCache's
RAM tier only: it brings the next blocks of a known path into RAM so that the engine's VRAM streaming
(`--kv-resident`, see [Where it sits](#where-it-sits-ram--disk-not-vram)) does not wait for the disk. It never touches
VRAM.

**What it does.** `prefetch(from, max_blocks)` returns at once. On the cache's fetcher thread, starting below node
`from`, it follows at each step the child used most recently (latest last use; then more uses; then the larger id)
for up to `max_blocks` blocks, and reads into RAM the ones that are only on disk. Blocks already in RAM count toward
`max_blocks` and are not read.

**What it does not do.**

- It never blocks or reorders puts and fetches: puts are the writer thread's, and fetches already queued go first;
  a walk starts only when no fetch is queued and gives way to a new fetch between two of its blocks. A fetch that
  arrives during a prefetch read waits for that one block's read at most.
- It is not a use: no block's last use changes. Blocks it brings or finds in RAM rank for eviction as if used at the
  moment `prefetch()` was called.
- It respects the RAM budget: it makes room only by evicting blocks that are on disk, that were neither used nor
  prefetched since the `prefetch()` call, and whose rows nothing outside the cache holds (a fetch in flight, a
  caller). Without such room it stops.
- It stops at the first missing or unreadable block (an unreadable one leaves the tree, as with a fetch), and it does
  nothing for an unknown `from` or `max_blocks == 0`.

**From `BlockResume`.** `set_prefetch_blocks(n)` makes `commit()` call
`prefetch(<last whole block of the sequence the request leaves>, n)`. The default is 0 (off). The suggested setting in
an engine is 8192 tokens = 64 blocks, matching an 8K-token VRAM window (`strata-poly`'s staging buffers hold up to
8192 rows).

**When it does nothing.** For a purely linear conversation whose continuation does not exist yet, the last block has
no child in the tree, and the walk ends at once. Prefetch helps only when the tree already holds a path below the
point the request leaves.

**On-disk format.** Unchanged: the children come from the parent ids already in `index.bin`, and the last uses from
`usage.bin`.

**Tests.** `tests/block_cache_test.cpp` builds a trunk with two branches, pushes them to disk with a 6-block RAM
budget, and checks that the walk takes the most recently used branch up to `max_blocks` and not the other one, that
`prefetched` counts it (and `fetch_disk` does not), the no-op cases, that a branch already in RAM costs no read, that
rows held by a fetch are not evicted to make room, that the choice survives a restart through `usage.bin`, that the
walk ends at a damaged block, and that fetches and puts from other threads keep working alongside (run under TSan).
`tests/block_resume_test.cpp` checks that `commit()` asks for the prefetch with the right block and length, and that a
conversation taken back to an earlier point finds the path it left in RAM again.

---

## Integration with the engines

### `strata-poly` (PolyStrata branches)

In PolyStrata the `strata-poly` hook lives in `engine/src/poly/`:

- branch `exp/block-cache`, the one every measurement below was taken with;
- branch `custom-kv-cache` of the fork, the same work on top of upstream `main` without the local V100 patches.

Those branches carry their own copy of `kv_cache_provider.hpp`, `block_cache.*` and `block_resume.hpp` (there,
`BlockResume` is in namespace `strata::poly`). This repository holds those files as of `custom-kv-cache` at
`4ad4c739d`, with `BlockResume` in `strata::kvc`, plus prefetch. The engine does not call `set_prefetch_blocks()`
yet.

```
strata-poly ... --block-cache DIR [--block-cache-mib N] [--block-cache-disk-mib N] [--replay-tokens K]
                [--block-states N] [--block-state-turn 0|1]
```

| Option | Meaning (default) |
| --- | --- |
| `--block-cache DIR` | the block tree in place of the conversation cache, kept in DIR across runs |
| `--block-cache-mib N` | RAM for the blocks (8192) |
| `--block-cache-disk-mib N` | disk for the blocks (8192) |
| `--replay-tokens K` | tokens read again to rebuild the state (128) |
| `--block-states N` | conversations taking turns whose exact states stay in RAM, up to three each (4; 0: none) |
| `--block-state-turn 0\|1` | an anchor at the place a prompt's last turn begins too (0: the engine breaks the prompt's read there, 5–9% slower; for templates that write the last turn again) |

- **Writes during the read.** In the first version, the copies from the GPU were all made after the answer; after a
  30K-token prompt (237 blocks) they held the next request back for 569 ms. Blocks now go to `put()` as the read
  completes them.
- **Batch.** With `--batch`, sequence 0, where every prompt is read, stays `BlockResume`'s; a batch slot's sequence
  is a copy of it. When a slot's answer is done, its whole blocks the cache lacks are put and its end becomes an
  anchor of the request that started it.
- **Exclusions**: `--pinned-session`, `--pin-dir`, images, and session files (`SAVE`/`RESTORE`). Without
  `--block-cache` the engine's behavior does not change.

### `strata` (a Strata branch)

The hook for the `strata` engine lives in the Strata repository, branch `poc/polycache-block-cache`, which vendors
PolyCache at `v0.1.0-poc`. It uses the cache (`KvCacheProvider`, `BlockCache`) with a resume tracker of its own
(`BlockTrack`), not `BlockResume`, and blocks go to the cache after the answer, on the serve thread. Its options include
`--block-cache DIR`, `--block-cache-mib N`, `--block-cache-disk-mib N` and `--block-prefetch-tokens N` (after each
request, the blocks of up to N tokens below the sequence's end go to RAM; 8192 tokens = 64 blocks).

- **Compatibility key.** The block cache's key is the engine's own identity for saved state, computed at start.
- **Resume rule.** Exact states come first: the live session, the engine's turn checkpoints and the anchors. A replay
  from the cache's blocks is taken only when it saves more than K + 128 tokens (256 with `--replay-tokens 128`) over
  the best exact state. The cache and the anchors are asked also when a prompt continues the live session.

---

## Measurements

All measurements come from one machine: Tesla V100-SXM2 16 GB, 12 vCPU, 98 GB RAM, mechanical HDD, CUDA 12.9. On this
VM, GPU→host copies run at 3.3 GB/s and host→GPU copies at 13 GB/s. Engine: `strata-poly` with the block cache
(branch `exp/block-cache`), except in [Qwen4 on the strata engine](#qwen4-on-the-strata-engine), which also holds the
only prefetch measurement.

"Limit" means: the tokens read again stay within `new tokens + 127 + K`, with K = 128.

### Summary per model

| Model | Quant | KV rows / token | Recurrent state | With PolyCache | Quality after resume | Claude Code trace (102 requests) |
| --- | --- | ---: | ---: | --- | --- | --- |
| Tiel Coder 35B-A3B | UD-Q4_K_XL | 22,528 B | 65,871,872 B | yes | 25/26 (K=128) = exact state; drift 8/8 after 30 resumes | limit kept 38/38; no stall > 0.13 s (original: up to 10.2 s) |
| Qwen3.6-35B-A3B | UD-Q4_K_M | 22,528 B | 65,871,872 B | yes | 7/7 | 38/38; one 1.08 s stall |
| Qwen3.6-35B-A3B Uncensored Heretic | Q4_K_M | 20,480 B | 65,863,680 B | yes | 7/7 | not measured |
| Clover-35B-A3B-Preview Uncensored | AD-Q4_K-IQ4_XS | 20,480 B | 65,863,680 B | yes (model later deleted) | 7/7 | 38/38; no stall > 0.15 s |
| LFM2.5-24B-A2B Uncensored | — | 20,480 B | 491,520 B | yes, with anchors and batch | 8/8 | prompt 188.7 → **124.0 s** (−34%) |
| Qwen4-35B-A3B (`strata` engine) | UD-Q3_K_XL | 11,840 B | — | yes, RAM and HDD tiers, prefetch | not measured | prompt 245.0 → **120.2 s** |

### Tiel Coder 35B-A3B: quality of a replay resume, by K

Prompts from 12K to 61K tokens, prefill ~1,100 tokens/s. 26 pointed questions on 4 real documents, asked after a
resume by replay. K = ∞ means the state is rebuilt by reading the whole prefix, so it is exact.

| K | Correct answers | Prompt time (median) |
| ---: | ---: | ---: |
| ∞ (exact) | 25/26 | 13.3 s |
| 256 | 25/26 | 2.0 s |
| **128 (default)** | **25/26** | **1.8 s** |
| 64 | 25/26 | 1.6 s |
| 32 | 24/26 | 1.5 s |

- With K ≥ 64 the wrong answer is the same one the exact state gets wrong. K = 32 adds one error.
- A second test (23 facts + 3 tool calls): exact state 22/23 and 3/3; K = 64, 128 and 256 22/23 and 3/3; K = 32 21/23
  and 3/3.
- 160 resumes checked byte for byte (`STRATA_BLOCK_VERIFY=1`): loaded blocks identical, rows `[s, r)` put back
  exactly.

### Tiel: drift over consecutive resumes

30 resumes in a row, each from the state rebuilt by the previous one (K = 128), with 8 control questions after the
1st, the 10th and the 30th resume:

- correct answers stay at **8/8** at all three points, as with the exact state;
- in 30 cases out of 30 the tokens read again stay within the limit (157–281);
- at the end the tree holds 169 nodes (465 MiB), 37 of them marked `kFromReplay`.

### Tiel: fast paths

These were measured with the first version, whose single exact state at the last prompt's n−1 ("tip") the anchors'
n−1 state generalizes.

| Case | Tokens read again | Prompt time |
| --- | ---: | ---: |
| the last prompt again (tip), 16.7K tokens | 1 | 43–79 ms |
| the last prompt again (tip), 30.6K tokens | 1 | 43–47 ms |
| a continuation of 21 tokens (extend), 16.7K and 30.6K tokens of context | 21 | 106–149 ms |

- Over the whole test session, 90.9% of the prompts' tokens were not read again.
- Saving the state at n−1 costs 22.9–26.9 ms per request (median 25): the GPU→host copy of 63 MiB at 3.3 GB/s, the
  dominant cost of the fast paths.

### Tiel: Claude Code trace (43 real requests, replayed as 102)

| | Block cache | Original engine |
| --- | --- | --- |
| classifier after its first call: tokens read again | 160–1,184 (median 160) | 639–2,080 |
| main session after the classifier | +142…+236 tokens over the original (0.1–0.2 s more per turn) | resumes from `turn_at` |
| stalls > 0.5 s outside the read | **0** (max 0.129 s) | 4: 5.25 / 10.24 / 4.89 / 0.55 s |
| `put` after `DONE` | at most 1.3 ms | — |

- Limit kept in 38 requests out of 38. Ways: replay 68, extend 21, tip 12, fresh 1.
- Where it lost: the same request sent again after another conversation paid ~1.3 s of replay, while the original
  read 1 token again. Anchors were made for this case, but they were measured only on LFM2.5.

### Tiel: restart

| Case | From disk | Prompt | Without the cache |
| --- | --- | ---: | ---: |
| engine alone, 16.7K tokens | 130 blocks in 463 ms | 1.21 s | 8.6 s |
| server, main 60.8K tokens | 475 blocks (1.3 GB) in 6.5 s | 8.0 s | ~68 s |
| server, classifier 32.8K tokens | 256 blocks in 0.82 s | 2.0 s | — |

Not verified: a truly cold disk. Without `sudo` the VM host's cache cannot be dropped, and 770 MB/s is too much for a
mechanical disk; the server's 6.5 s for 1.3 GB (~200 MB/s) is closer to a real read from disk.

### LFM2.5-24B-A2B: anchors and batch

Its recurrent state is small (480 KB), so anchors cost little: 0.2–0.3 ms at n−1 and 0.8–2.1 ms at the end of the
answer.

Claude Code trace (102 requests, 3.64 M prompt tokens):

| Configuration | Tokens read again | Prompt time | Wall time | Stalls > 0.5 s |
| --- | ---: | ---: | ---: | ---: |
| original engine | 254,850 | 188.7 s | 205.9 s | 0 |
| original engine, batch 2 | 254,859 | 175.3 s | 196.5 s | 2 |
| block cache v1 | 159,327 | 145.5 s | 162.9 s | 1 (0.59 s) |
| block cache + anchors | 154,025 | 124.0 s | 140.0 s | 1 (0.96 s) |
| **block cache + anchors, batch 2** | **154,030** | **124.4 s** | **139.3 s** | **0** |

Three agents taking turns (`agents.py`, 30 requests plus 8 questions on branches):

| Variant | Ways | Tokens read after the 1st round | Prompt time | Facts |
| --- | --- | ---: | ---: | --- |
| replay only (`--block-states 0`) | replay 29 | 5,960 | 21.8 s | 7/8 |
| anchors without `turn_at` | anchor 18, replay 11 | 2,486 | 12.6 s | 8/8 |
| **full anchors** | anchor 27, replay 2, fresh 1 | **738** | **9.7 s** | **8/8** |

Two agents at once (`two_agents.py`, 400-token answers, steady state):

| Configuration | Total tokens/s | Per agent | First token (median) | Turn |
| --- | ---: | ---: | --- | ---: |
| block cache + anchors (`turn` 1), queued | 132.7 | 66.4 | 3.67 s | 6.04 s |
| original engine, queued | 130.4 | 65.2 | 3.80 s | 6.12 s |
| original engine, batch 2 | 167.3 | 83.6 | 0.62 s | 5.04 s |
| **block cache + anchors, batch 2** | **168.3** | **84.2** | 1.32 / 0.67 s | **5.10 s** |

- The cache does not change decode speed.
- The anchor at `turn_at` costs 5–9% of prefill, hence the default `--block-state-turn 0`.

### Qwen4 on the strata engine

Qwen4-35B-A3B UD-Q3_K_XL on the `strata` engine (`strata 0.1.75.2`). Every number in this section comes from one
build, Strata branch `poc/polycache-block-cache` at `0891865b7` (q4_lite geometry), run on 2026-12-07 from 18:25 to
18:58 UTC on the same machine (its hard disk is a virtual disk, which the VM host may cache), one run of each request.
The arms share that binary and every other argument, the production configuration's:

- classic: the engine's own conversation cache (no `--block-cache`);
- block, RAM tier: `--block-cache-mib 8192 --block-cache-disk-mib 0`;
- block, HDD tier: `--block-cache-mib 8192 --block-cache-disk-mib 16384`;
- block, HDD tier + prefetch: the same plus `--block-prefetch-tokens 8192`.

**Claude Code trace replay** (43 real requests replayed as 102: the 43, the 43 again, then 8 main / classifier pairs;
`max_tokens` 8; 0 HTTP errors in either arm):

| Pass | Classic: read / prompt s / wall s | Classic: TTFT median / max s | Block cache, RAM tier: read / prompt s / wall s | Block cache: TTFT median / max s |
| --- | --- | --- | --- | --- |
| 1 | 264,199 / 114.0 / 120.3 | 0.82 / 22.55 | 200,520 / 90.2 / 96.5 | 0.65 / 22.57 |
| 2 | 151,898 / 119.9 / 126.2 | 0.80 / 18.22 | **7,907 / 20.3** / 26.3 | **0.53 / 0.82** |
| 3 | 64 / 11.1 / 13.4 | 0.21 / 5.10 | 3,280 / 9.7 / 11.6 | 0.67 / 0.70 |
| all 102 | 416,161 / 245.0 / 259.9 | 0.76 / 22.55 | **211,707 / 120.2** / 134.4 | 0.59 / 22.57 |

- No request spent more than 0.5 s outside prompt and decode in either arm (at most 0.123 s classic, 0.124 s block
  cache).
- Block cache ways over the 102 requests: replay 57, checkpoint 33, live 6, anchor 3, fresh 3. The 57 replays started
  from a rebuilt state; whether their answers equal those from an exact state was not measured.

**Reuse** (the classic cache against the block cache's RAM tier):

| Case | Classic: read / prompt ms / TTFT s | Block cache: way (blocks, load ms), read / prompt ms / TTFT s |
| --- | --- | --- |
| the same 16K prompt again | 5 / 25.6 / 0.058 | checkpoint, 5 / 26.5 / 0.060 |
| A's document, another question | 12,072 / 5637.8 / 5.681 | replay (93, 77.3), 167 / 424.5 / 0.470 |
| A's document, a third question | 12,070 / 4568.3 / 4.612 | checkpoint, 165 / 343.5 / 0.387 |

- The classic cache has no checkpoint inside the first user message, so a branch on the same document reads it again.
- Three conversations taking turns (A, B, C): the classic cache reads 19–22 tokens a turn. The block cache reads 19–22
  on the turns that find an anchor; C's second turn went by a replay (264 tokens) in both block arms, and B's second
  turn went by a replay (246 tokens) in the RAM arm where the HDD arm found B's anchor (21).

**Restart from the HDD tier** (the engine stopped and started again, the block files dropped from the guest page cache
before the start; the VM host's cache was not dropped). The classic cache keeps nothing across a restart; the block
cache reads its index at start (`814 blocks on disk (1176.5 MiB) read from the index in 0.6 ms`) and every
conversation resumes from it:

| Request after the restart | Classic: read / prompt ms | Block cache, HDD tier: way (blocks, load ms), read / prompt ms |
| --- | --- | --- |
| conversation A, 2nd turn | 12,214 / 4532.2 | replay (94, 307.3), 181 / 822.8 |
| conversation A, 4th turn | 300 / 420.6 | checkpoint, 300 / 421.2 |
| conversation B, last turn | 20,362 / 7316.1 | replay (158, 398.2), 137 / 769.8 |
| conversation C, last turn | 30,217 / 10623.4 | replay (235, 499.5), 136 / 859.1 |

A's 4th turn goes on from the engine's checkpoint (300 tokens, exact) rather than a replay that would read 220: the
replay would save 80 tokens, less than the 256 a replay must save over an exact state.

**Start-up, expert slots, speed.**

- Warm starts take 14.26–14.67 s with the block cache and 14.51 s without: the compatibility key shows no cost above
  the spread of the starts.
- In every arm the engine reports 6345 expert slots in 9.31 GiB of VRAM and 883 MiB of VRAM free with everything
  loaded: both caches live in host RAM, neither takes VRAM.
- On fresh prompts of 4K to 128K tokens (3 runs each) the decode ranges of the two arms overlap at every size: no
  decode difference. The block cache's prefill medians are 0.1–2.3% higher.

**The classic cache's background writes.** Over the same runs the classic cache made 37 background writes to its SSD
tier (here the hard disk), 2011.9–41146.5 ms each (median 6688.8 ms), while the next requests ran, and 7 reads back
from it, up to 13750.4 ms. The block cache with its RAM tier only writes nothing to disk. The classic arm's fresh
reads were slower than the block arms' on the same prompts (16K: 6712.3 vs 5761.7 ms; 30K: 12556.4 vs 10639.8 ms)
while its background writes ran; that was not measured apart.

**Prefetch** (one run per arm). Conversation D: turn 1 on an 8K document (8059 tokens), turn 2 adds a 16K document
(24148 tokens); both were read once into the HDD tier. After a cold restart (block files dropped from the guest page
cache), D's turn 1 is sent again with 1 new token, then, after a 3 s pause, D's turn 2: a short request, then a long
one whose blocks the cache holds.

| Arm | D's turn 2: way (blocks, load ms) | Read / reused | Prompt ms | TTFT s |
| --- | --- | --- | ---: | ---: |
| HDD tier | replay (125, 263.1) | 212 / 23,936 | 683.8 | 0.755 |
| HDD tier + prefetch | replay (125, 178.0) | 212 / 23,936 | 597.9 | 0.667 |

Turn 2 loads only the 125 blocks above the live session turn 1 left (62 whole blocks). With the prefetch, 64 of them
were in RAM before turn 2 came: block load 178.0 instead of 263.1 ms, prompt 597.9 instead of 683.8 ms. This is the one
prefetch measurement so far.

---

## Build and test

A C++17 compiler and CMake ≥ 3.16. No GPU and no external dependency.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
(cd build && ctest --output-on-failure)
```

Sanitizer builds, each in its own build directory (the two options exclude each other):

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPOLYCACHE_SANITIZE=ON   # AddressSanitizer + UBSan
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPOLYCACHE_TSAN=ON       # ThreadSanitizer
```

ctest runs each test with a data folder under the build directory (`test-data/<test>`), emptied at the start and at
the end. Run by hand, `block_cache_test [DIR]` and `block_resume_test [DIR]` default to `/dev/shm/<test>`.

- `tests/block_cache_test.cpp`: the hash chain; the index, `match` and `has`; RAM eviction; reading back from disk after
  a restart; a damaged block; a torn index; a full disk; a write error that does not reach the caller; prefetch (see
  [above](#tree-successor-prefetch)).
- `tests/block_resume_test.cpp`: `BlockResume` on a fake engine whose state is a hash of every token read, so an exact
  state is told from a rebuilt one: conversations taking turns, branches, batch slots, the same request again, a
  template that writes the last turn again, replay only, anchors whose blocks are gone, and the prefetch `commit()`
  asks for.

Both pass plain, under AddressSanitizer + UndefinedBehaviorSanitizer, and under ThreadSanitizer (GCC 16.2, local
build).

The library is a static target, `polycache`, with `src/` as its public include directory. From another CMake
project:

```cmake
add_subdirectory(PolyCache)                          # tests are off unless PolyCache is the top-level project
target_link_libraries(<your-target> PRIVATE polycache)
```

Layout:

| File | Content |
| --- | --- |
| `src/kv_cache_provider.hpp` | the interface |
| `src/block_cache.hpp`, `src/block_cache.cpp` | the two-tier block tree |
| `src/block_resume.hpp` | the engine-side resume logic (header-only template) |
| `tests/block_cache_test.cpp` | the cache, without a GPU |
| `tests/block_resume_test.cpp` | `BlockResume` on a fake engine, without a GPU |

---

## Known limits and roadmap

**Limits**

- **Proof of concept.** No line-by-line review by a C++ developer yet; validated by measurements on one machine.
- **No eviction from disk.** The disk budget limits new writes only; when it is full, new blocks stay in RAM only.
- **Damaged block.** It leaves the tree at the first fetch, but its record in the index is intact. At the next
  restart it comes back, until a fetch drops it again.
- **Usage statistics.** Last use and use count are saved (`usage.bin`) only at a clean exit of the process. After a
  crash, prefetch's choice of the most recently used child rests on a stale `usage.bin` (a branch used before the
  last clean exit wins over a newer sibling, whose last use is lost) or, without one, on the block ids alone.
- **One live sequence.** Resume is designed for an engine that keeps one sequence at a time in VRAM (batch slots are
  copies of it).
- **Anchors' RAM.** With large-state models the anchors take at most 2N × 3 states: ~1.6 GB with N = 4 on Tiel. On
  Tiel and Qwen each capture would cost ~25 ms (an estimate from the `save_state` measurement, not measured).
- **Unexplained stalls.** One 1.08 s stall (Qwen3.6) and one 0.96 s stall (LFM2.5) outside the engine's time; the
  hypothesis of I/O contention between the cache's writer and the Python server is not proven.
- **Limited validation.** Replay quality is measured on few models and question sets. On other hybrid architectures
  it should be measured again before trusting the default K = 128.
- **Prefetch.** Measured once, on one machine (the `strata` engine, one run per arm). It shares the disk with the
  writer. In `BlockResume`, `commit_slot()` (batch) does not ask for a prefetch, and `strata-poly` does not enable it
  yet.
- **`BlockResume` and the live sequence.** `resume()` takes the extend way, without asking the cache, whenever the
  prompt starts with the whole live sequence (prompt and fed answer). When the cache holds a longer prefix of such a
  prompt, the rest is read instead of loaded. The `strata` engine's own tracker had a shortcut of this kind, fixed on
  its branch (it asks the cache and the anchors also when a prompt continues the live session); `BlockResume` here is
  unchanged.
- **Writes after the answer in the `strata` engine.** Its hook writes the blocks to the cache after `DONE`, on the serve
  thread: up to 1126.2 ms after a fresh 128K prompt (1002 blocks). A request that arrives within that time waits for
  it. (`strata-poly` puts blocks during the read.)
- **Missed anchors.** An anchor serves a turn only when the answer the client sends back tokenizes to the engine's own
  tokens and the anchor is among the ones kept. In the `strata` engine one turn took a replay (246 tokens) in one arm
  where the other arm found the anchor (21).
- **Answers after a replay.** In the `strata` engine's trace replay, 57 of the 102 requests started from a rebuilt
  state; whether their answers equal those from an exact state was not measured.

**Next steps**

- Measure prefetch further, and in `strata-poly` with `set_prefetch_blocks(64)`.
- Let `BlockResume` weigh the cache against the live sequence, as the `strata` engine's hook does.
- Eviction from disk with a per-node temperature (recency, frequency, number of branches through it).
- Warming up at start the branches that were hot at exit.
- Row compression (q8/q4), to be measured against quality.
- A better next-node prediction and an "intent vector" in the 32 `hint` bytes, beyond the most recently used child.
- On the engine side, for machines with slow GPU→host copies: an engine primitive that keeps an anchor's recurrent
  state in a buffer on the GPU (63 MiB) instead of host RAM.

---

## License

MIT, see [LICENSE](LICENSE).
