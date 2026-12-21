# S11-data-storage — findings

Tree 46fd26c. Time-boxed pass: all 15 product files were read in full; the 5 test files were NOT read,
only grepped (keyword counts and test names) to check coverage of each suspicion. One finding is
reproduced; the rest are READ or PLAUSIBLE as marked. Counts: 0 HIGH, 2 MEDIUM, 6 LOW.

## Findings

### S11-data-storage-1 — MEDIUM — on Darwin a durable write of one part larger than INT_MAX bytes always fails
- `source/platform/durable.h:120-129` (`WriteSome`, POSIX branch: `::write(fd, data, n)` with the whole
  remainder), called by `runtime/storage/durable_io.cc:143` with `part.size - written`.
- Claim: Darwin's `write(2)` refuses `nbyte > INT_MAX` with EINVAL instead of writing short, so the loop
  never gets a first byte and `WriteFileDurable` returns "short write to '<sidecar>'" for any part of
  2 GiB or more. The Win32 branch caps a call at 1 GiB (:131); the POSIX branch has no cap.
- Trigger: a checkpoint whose persistent segment (adapters + AdamW moments), or its best payload, is
  ≥ 2^31 bytes — about 179 M trainable f32 parameters with f32 moments — on macOS: every
  `SaveCheckpointRecord` fails, from the first periodic checkpoint of the run. Linux is unaffected (its
  write returns short at 0x7ffff000 and the loop continues). The failure is loud, not silent.
- Why tests miss it: storage_test.cc writes small payloads (grep: no INT_MAX / 2^31-sized write).
- Evidence: REPRODUCED — `out/review-2026-12-21/scratch/S11-data-storage/big_write.cc`
  (`clang++ -std=c++20 -I. -o big_write big_write.cc && ./big_write`; it calls `platform::WriteSome` on
  /dev/null): `WriteSome(n=2147487744) -> -1 retry=0 errno=22 (Invalid argument)`;
  `WriteSome(n=2147479552) -> 2147479552 retry=0 errno=0`.
- Invariant: a part of any size is written in calls the OS accepts (cap each call, as the Win32 branch does).

### S11-data-storage-2 — MEDIUM — a durable replace resets the destination's mode to 0644
- `source/platform/durable.h:102-106` (`CreateExclusive`, mode 0644), used by
  `runtime/storage/durable_io.cc:46-57` (`CreateSidecar`) → `WriteFileDurable` (:120, :162) and
  `DurableFileEdit::Begin` / `Commit` (:296, :400).
- Claim: every checkpoint save, model commit and report installs a NEW inode created 0644 & ~umask; the
  mode (and owner, ACL, xattrs) of the file it replaces — and, for a commit, of the source model whose
  bytes it copied — is never carried over. No `fstat`/`fchmod` exists in the slice.
- Trigger: `chmod 600 model.smf`, then an update that commits in place (`source == dest`, which
  durable_io.h:118-121 states is supported): `model.smf` is world-readable afterwards under the usual
  umask 022. Likewise a checkpoint the user tightened is widened again by the next periodic save.
  Narrow: it matters only where other local users exist.
- Why tests miss it: storage_test.cc has no mode assertion (grep: no chmod / st_mode / 0600 / 0644);
  test/tool/file_mode_test.py holds only that files are CREATED through the seam with a stated mode.
- Evidence: READ (not run).
- Invariant: a durable replace changes the destination's bytes, not who may read it.

### S11-data-storage-3 — LOW — the corpus identity is hashed from a second open of the path
- `runtime/pipeline/dataset.cc:266-271` (`finish` → `HashFileContent(path)`), after the records were read
  through the first stream (:247-433).
- Claim: `content_hash()` is the hash of whatever the path names when parsing ENDS, not of the bytes the
  records came from, so the pin a v22 plan and a v6 checkpoint hold (`corpus_hash`) can name a file the
  run did not train on.
- Trigger: an exporter replaces `corpus.sds` by rename while the runner is between the record read and
  the hash (seconds wide for a multi-GB corpus): the OLD file's records are served under the NEW file's
  hash. In-place appends are hashed but not parsed.
- Why tests miss it: no test changes the file between the two opens (grep: none in dataset_test.cc).
- Evidence: READ.
- Invariant: one open, one set of bytes — hash what was parsed (see Performance: the hash can be folded
  into the sequential read).

### S11-data-storage-4 — LOW — the commit lock follows symlinks and mislabels every flock failure
- `source/platform/durable.h:275-280` (`TryLockExclusive`): `open(lock_path, O_RDWR | O_CREAT, 0644)`
  without `O_NOFOLLOW`; any `flock` failure returns `kHeldElsewhere`.
- Claim (a): a symlink at `<target>.lock` makes a commit create (through a dangling link) or lock an
  arbitrary file, while the sidecar beside it refuses links (`O_EXCL | O_NOFOLLOW`). Claim (b): `flock`
  failing with ENOLCK / ENOTSUP / EINTR is reported as "another update is committing … — refusing to race
  it": a wrong and permanent refusal on a filesystem without flock.
- Trigger: (a) `ln -s /elsewhere/new model.smf.lock` in a directory another user can write, then a commit
  to `model.smf`; (b) a commit target on a mount whose flock returns ENOTSUP.
- Evidence: (a) READ; (b) PLAUSIBLE (check: such a mount, or inject the errno).
- Invariant: nothing a commit creates beside its target follows a link; a refusal names its real cause.

### S11-data-storage-5 — LOW — `DurableFileEdit::Begin` cannot tell a failed source read from EOF
- `runtime/storage/durable_io.cc:301-313`: the copy loop ends on `gcount() <= 0` and then tests only
  `in.bad()`. A failed `read(2)` on the source makes the filebuf report EOF (`eofbit | failbit`, not
  `badbit`), so the copy is taken as complete at the short length (`size_` counts what arrived).
- Trigger: an I/O error (EIO, a stale NFS handle) part-way through the source model. The engine's hash
  of the sidecar catches it only when the plan pins the source
  (`header_.source_model_hash != 0`, runtime/dispatcher/update_engine.cc:1219); otherwise only an emit
  range past the short length does.
- Evidence: PLAUSIBLE (iostream semantics; check: a faulting source, or compare `size_` to an `fstat`).
- Invariant: the sidecar is the whole source, or the edit fails.

### S11-data-storage-6 — LOW — a mapped plan or source model is not a snapshot
- `source/platform/file_map.h:78-81` (`MAP_PRIVATE`), callers
  `runtime/dispatcher/update_engine.cc:66-68` (source model, hashed once, then read in place by the eval
  kernels for the whole run) and `:220` (plan, copy-on-write).
- Claim: pages not yet written privately follow the file. Another process that rewrites the same inode
  changes the bytes the kernels read after the hash was taken; one that truncates it turns the next touch
  past the new EOF into SIGBUS — a crash with no diagnostic.
- Trigger: `cp new.smf model.smf` (truncate and rewrite in place) while an update maps `model.smf`.
  A rename-replace is safe (the mapping keeps the old inode).
- Evidence: READ for the mechanism; not run.
- Invariant: the bytes hashed are the bytes executed for the life of the mapping.

### S11-data-storage-7 — LOW — sizes taken by `seekg`/`tellg` drive allocations with no exception boundary
- `runtime/storage/durable_io.cc:183-189` (`ReadFileBytes`), `:202-217` (`HashFileContent`).
- Claim: the stream's reported size is used as an allocation size unchecked. For a directory on Linux
  (`lseek(SEEK_END)` on ext4 returns 2^63−1) `std::vector(size)` throws, and no `catch` stands between
  here and `main` (grep: none in runtime/host/update_main.cc) — an abort instead of the one-line
  diagnostic every other refusal gives.
- Trigger: `--data <a directory>` on the raw-text path (update_main.cc:375) on Linux.
- Evidence: PLAUSIBLE (Linux only; not checkable on this host).

### S11-data-storage-8 — LOW — dead-sidecar collection trusts the local PID table
- `runtime/storage/durable_io.cc:93-95` with `source/platform/durable.h:354-357`.
- Claim: "dead" means `kill(pid, 0)` says ESRCH in THIS pid namespace; a live writer of the same path in
  another container, or on another host of a shared volume, is judged dead and its in-flight sidecar is
  unlinked, so its rename fails.
- Evidence: READ; needs two writers of one path across namespaces.

### Checked and found sound
- `.sds` reader on hostile headers: every product is overflow-checked and bounded by the file size before
  any allocation (dataset.cc:345-357, 387-399; `input_dim + 1` guarded; `SdsMaskBytes` cannot wrap under
  that bound); zero records or zero dim, a short file and trailing bytes are refused; v3/v4 tail rules,
  the mask (0/1, one target a record), negative ids and the soft block (ids ≥ 0 and distinct, values in
  [0, 1] NaN-safe, sum within (k+2)·2^-22) are all held at load. Upper bounds on ids and labels are the
  feeder contract's (runtime/loader/contract.cc:508-546), and its geometry rule closes the slot sizes
  `FillBatch` writes (source/contract/plan_contract.h:360-408; `batch % seq_len` at
  runtime/loader/plan_loader.cc:296).
- Shuffle: Fisher–Yates over SplitMix64, `% (i + 1)` (bias ≤ n/2^64), no `<random>`; the epoch replay in
  `RestoreServingPos` / `SkipServed` draws exactly what `FillBatch` draws (Reshuffle, then `++epoch_`).
- BatchPipeline: on each interleaving of stop against the feeder (before a fill, during one, after one)
  the destructor restores exactly an unconsumed staged batch. The unthreaded path's direct label pointer
  is safe because the engine passes null when `label_kind == 0` (update_engine.cc:494-497, 782-785).
- Checkpoint: read order is magic/version → header hash over all 240 bytes → bounds → exact length
  (overflow-checked) → plan hash → size → payload hash(es) → copy; `dst` untouched on any refusal. Write
  is sidecar (`O_EXCL | O_NOFOLLOW`) → looped write → F_FULLFSYNC → close → rename → best-effort
  directory sync, each failure closing and unlinking its own sidecar. I found no crash point at which a
  reader accepts a torn checkpoint. The model commit and its `.export.json` are NOT one atomic pair
  (update_engine.cc:1172-1196 writes the report after the commit, outside the lock); a crash between
  leaves a stale report, which the compiler-side reader is documented to verify against the model
  (compiler/frontend/ingressor/export_report.h:58 — comment only, not read): for that file's slice.

## Performance (algorithmic)

- `runtime/storage/checkpoint.cc:275` → `durable_io.cc:72-99`: every checkpoint save lists the whole
  destination directory (one `std::string` per entry) to look for dead sidecars: O(directory entries) per
  save. Win: collect once per run. Measure: syscalls per save (`dtruss -c`) against directory size.
- `runtime/pipeline/dataset.cc:247-433` then `:266-271`: the corpus is read end to end twice, to parse and
  to hash. The parse is sequential and the hash's chunk geometry depends only on the size, so the digest
  can be folded into the read: half the load I/O, and finding 3 closes. Measure: bytes read per load
  (`fs_usage`), 2× the file size today.
- `runtime/pipeline/dataset.cc:703-717`: a restore across an epoch boundary replays every permutation
  from epoch 0, O(epochs × n), once per resume and per feeder teardown; saving the generator state at the
  epoch start would make it O(n). Measure: `Reshuffle` call count on a resume at epoch E.

## Tests that cannot fail / coverage holes

By grep only — no test file was read:
- test/runtime/pipeline/batch_pipeline_test.cc never sets the thread mode (no SEEML_THREADS /
  ParallelThreadCount). With one configured thread `threaded_` is false and every "pipelined equals
  serial" comparison is `FillBatch` against `FillBatch`: it cannot fail on a feeder-thread defect on such
  a runner. With more, the unthreaded branch (batch_pipeline.cc:63-66) is not covered there.
- No test in the tree names EINTR for the durable writer: the retry branch (durable_io.cc:149) and its
  injection arm (:141) are unexercised, so treating EINTR as a failure, or spinning on it, would pass.
- `SkipServed` (the resume replay: `records % n`, `records / n`, the token remainder refusal) has no
  test in the slice's three C++ test files; any coverage is through engine-level resume tests elsewhere.
- dataset_test.cc holds no header whose size product overflows u64 (no UINT64_MAX / overflow): the false
  branches of `MulU64` (dataset.cc:348-353, 389-392) are covered, if at all, by the fuzz corpus (unchecked).
- Findings 1, 2 and 3 have no test: no write above INT_MAX, no mode assertion, no file change between
  parse and hash.

## Coverage

| File | Read |
|---|---|
| runtime/diagnostics/feeding/error.h | FULL |
| runtime/diagnostics/persisting/error.h | FULL |
| runtime/pipeline/batch_pipeline.cc | FULL |
| runtime/pipeline/batch_pipeline.h | FULL |
| runtime/pipeline/dataset.cc | FULL |
| runtime/pipeline/dataset.h | FULL |
| runtime/storage/checkpoint.cc | FULL |
| runtime/storage/checkpoint.h | FULL |
| runtime/storage/checkpoint_format.h | FULL |
| runtime/storage/durable_io.cc | FULL |
| runtime/storage/durable_io.h | FULL |
| source/language/dataset_format.h | FULL |
| source/platform/durable.h | FULL |
| source/platform/file_map.h | FULL |
| source/platform/memory.h | FULL |
| test/runtime/pipeline/batch_pipeline_test.cc | NOT READ (grep only) |
| test/runtime/pipeline/dataset_test.cc | NOT READ (grep only) |
| test/runtime/storage/storage_test.cc | NOT READ (grep only; TEST names listed) |
| test/system/runner_disk_mode.sh | NOT READ (grep only) |
| test/tool/file_mode_test.py | NOT READ (grep only) |

Not done in the time box: the engine's record building against `OutOfBounds` (can a reachable run state
make a save refuse itself), the split-count agreement between `SplitValidation` (f64 fraction) and
source/contract/split.h (f32 fraction), and the Python `.sds` writers against the C++ reader.
