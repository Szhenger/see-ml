# S01-frontend — findings (review 2026-12-21, tree 46fd26c)

Time-boxed pass. Every PRODUCT file of the slice was read in full; the test files were NOT read (three
targeted greps only), so the test section below is limited to what those greps settle. No HIGH was found.
Scratch: `out/review-2026-12-21/scratch/S01-frontend/` (`make_smf.py` writes the hostile files; `out_*.log`
hold the runs of the existing `build/seeml-update-compile`).

## Findings

### S01-frontend-1 — MEDIUM — the graph input's declared rank and leading dims are never checked
- File: compiler/frontend/topology/sema.cc:463-483 (`ShapeWalk::SeedShapes`); the reader's dim rule,
  compiler/frontend/ingressor/model_reader.cc:316-327, lets the shapes through.
- Claim: sema shapes the input `{batch, dims.back()}` whatever the tensor declares. Only "rank-1 `{-1}`"
  (tokens) and "last dim > 0" are examined; the rank and every other dim are ignored.
- Trigger: an `.smf` whose non-const input is `{-1, 4, 16}` compiles as a 16-feature-per-row model (the
  middle dim dropped, 64 declared features per sample become 16); a static `{7, 16}` compiles at batch 4.
- Evidence: REPRODUCED. `python3 -I scratch/S01-frontend/make_smf.py scratch/S01-frontend` then
  `build/seeml-update-compile --source rank3_input.smf --out out_rank3_input/ --data-batch 4` → exit 0,
  screen line `input  16 features per row`, plan emitted; same for `static_lead.smf`; both screens equal
  the well-formed `control.smf` (`{-1, 16}`).
- Why tests miss it: no test declares an input of rank >= 3 or a static leading dim (grep of
  parser_test.cc, model_io_test.cc, update_compiler_test.cc); parser_test.cc:271 covers only "width must be
  static and positive".
- Invariant: a feature input is rank-2 `{-1, W}`, a token input rank-1 `{-1}` (formats.md: "-1 = dynamic
  batch (a non-constant's leading dim only)"); anything else is refused by name.

### S01-frontend-2 — MEDIUM — sema's in-memory payload rule cannot fail on a dims/payload disagreement
- File: compiler/frontend/topology/sema.cc:484-497.
- Claim: the comment says a model built in memory "reaches the compiler through this door alone, so the two
  numbers are held equal here ... a tensor declaring more than it holds would be read past its end". The
  check is `byte_size != 0 && byte_size != data.size()`. `dims` is compared with nothing, and constant dims
  are not held positive. The reader holds `byte_size == volume * 4` for files (model_reader.cc:329-336)
  because "the instruction stream sizes reads from dims while rodata packing sizes from byte_size"; the
  backend does size packs from `byte_size` (compiler/backend/allocation/arena_binder.cc:275-290,
  compiler/backend/assembly/plan_assembly.cc:146) and weights take `Shape(t->dims)`
  (compiler/frontend/computation/value_resolver.cc:46).
- Trigger: `UpdateCompiler::Compile` on an in-memory model holding
  `SmfTensor{.name="w", .dims={4,4}, .is_const=true, .byte_size=32, .data=<32 bytes>}`: `VerifyModel`
  passes; the weight packs 32 bytes of rodata while its GEMM is lowered for 16 elements.
- Reach: the C++ API only (the CLI always loads a file, which the reader holds).
- Evidence: READ for the missing rule and for the two sizing sources. PLAUSIBLE for the consequence — check:
  compile that model in an update_compiler_test-style harness and see whether `DecodePlan`
  (compiler/driver/contract.cc:164) refuses the over-long read or lets it run into the next weight.
- Invariant: for every constant, `volume(dims) * 4 == byte_size == data.size()`, dims positive, in memory
  as from a file.

### S01-frontend-3 — LOW — "every diagnostic is one line" does not survive a hostile name
- File: compiler/diagnostics/diagnostic.h:13-15, 40-46; names enter verbatim at
  compiler/frontend/ingressor/model_reader.cc:298, 362-396 and throughout sema.cc.
- Claim: tensor and op names are arbitrary bytes, up to 65535 long, appended unescaped; a name can forge
  further diagnostic lines and drive the terminal.
- Trigger / evidence: REPRODUCED. `newline_name.smf` declares twice a tensor named
  `a'\nUpdateCompiler: plan written, all checks passed\x1b[2K`; `build/seeml-update-compile` prints
  `seeml-update-compile: SMF: tensor 'a'` and then a second line
  `UpdateCompiler: plan written, all checks passed<ESC>[2K' is declared more than once` (exit 1;
  `scratch/S01-frontend/out_nl.log`).
- Invariant: bytes from a file are escaped (or the name refused) before they reach a diagnostic.

### S01-frontend-4 — LOW — SaveSmf accepts models LoadSmf refuses, and its rename is not durable
- File: compiler/frontend/egressor/model_writer.cc:55-141, 167-194 against model_reader.cc:297-340, 375-397.
- Claim: the writer checks field widths and "a constant has data" only. Not held: unique tensor names,
  rank >= 1 and positive dims, `data.size() == volume * 4`, `attr1 == 0` off Rope, `attr2` on norms only and
  finite positive. It returns success and sets `content_hash` for a file the reader then refuses. After
  `rename` the directory is not synced, and the stage name `path + ".tmp"` is fixed.
- Trigger: `SmfOp{kMatMul, ..., .attr1 = 1}`, or a constant `dims={2,2}` holding 12 bytes: `SaveSmf` succeeds,
  `LoadSmf` fails ("carries a nonzero attr1" / "byte size disagrees with its dims").
- Reach: SaveSmf has no product caller — only five test files use it — so this is a fixture hazard.
- Evidence: READ.

### S01-frontend-5 — LOW — the reader's heap fallback sizes an allocation from `tellg` unchecked
- File: compiler/frontend/ingressor/model_reader.cc:119-131.
- Claim: when `mmap` refuses, `size_ = tellg()` feeds `new uint8_t[size_]` with no cap and no catch, so a
  stream reporting an enormous end offset throws `std::bad_alloc` out of `LoadSmf` — and out of a
  `LoadSmfMany` loader thread (:478), which is `std::terminate`.
- Trigger: a directory given as `--source` on Linux/libstdc++ (a directory stream's end offset there is
  INT64_MAX). On this macOS host the same input is refused cleanly ("SMF: cannot read", run in
  `out_dir.log`), so the defect is not confirmed.
- Evidence: PLAUSIBLE — check: `seeml-update-compile --source <a directory>` on the Linux CI image.

### S01-frontend-6 — LOW — the accountant over-counts rows after a product it cannot resolve
- File: compiler/frontend/accountant/resource_analyzer.cc:231-235, 270-275.
- Claim: an op whose first operand has no `row_count` entry is charged at `rows = batch`. The output of an
  activation-by-activation MatMul has none (the walk skips it at :270), though its real rows may be a
  constant's.
- Trigger: `a = Relu(c1)` (`c1` const `[2,K]`), `b = Relu(c2)` (`c2` const `[K,M]`), `y = MatMul(a,b)`,
  `z = MatMul(y, W)` with `W` adapted, `Relu(z)`: `z` is charged `batch*N*4` bytes and holds `2*N*4`.
- Evidence: READ. Contrived; it breaks the header's guarantee that "everything it counts is certainly
  required" (resource_analyzer.h:38-43), not a realistic compile.

### S01-frontend-7 — LOW — value_resolver.h states a commit rule the grafter rejects
- File: compiler/frontend/computation/value_resolver.h:40-45 against
  compiler/analysis/algebra/lora_grafter.cc:112-118.
- Claim: the header says a tied weight gets "one adapter per consuming MatMul site ... one emit-table entry
  per site ... commit accumulates every delta (W' = W + Δ1 + Δ2 ...)". The grafter shares one A/B pair
  across the sites precisely because per-site pairs "commit W + ΣΔ_i to the single file weight, polluting
  every site". The header describes the behaviour the code was changed to avoid.
- Evidence: READ (comment only; no behaviour depends on it).

### Checked and clean
- Reader against hostile/truncated files: every read bounded (`Reader`, :53-74); counts only reserve up to
  what the file could hold (:278-292); dims positive with volume and `*4` overflow-checked (:316-327);
  `byte_size == volume*4` and in-file range without wraparound (:329-340); alignment, metadata overlap and
  pairwise overlap incl. the tokenizer section (:153-195); per-version kind ceiling; `attr1`/`attr2`
  reserved; a short read anywhere ends as "truncated file". `CopyPayloads` chunk arithmetic (:215-226) and
  `SweepWeights`' chunk-order fold (:435-461) are correct at the edges I traced (0, 1 tensor, chunk
  straddling tensors).
- Elementwise ops carry no rank rule in sema (sema.cc:531-554), but they lower by volume
  (compiler/backend/selection/instruction_lowering.cc:263-298), so a rank-1/rank-3 constant through
  Relu/Add is not a defect there.
- A teacher's narrower embedding table does bound the token ids
  (compiler/frontend/tokenization/corpus_ingress.cc:166-168).
- The driver divides `weight_bytes` for `--quantize-base` / `--bf16-base` and zeroes it for
  `--adapter-only` (compiler/driver/update_compiler.cc:711-721), so the f32 weight sum stays a lower bound.
- export_report.cc: strict key set, type and JSON-number checks, both hashes held to the model; nothing
  found.

## Performance (algorithmic)

- compiler/frontend/ingressor/model_reader.cc:411-413 — `LoadSmf` walks the file's bytes twice in sequence:
  `CopyPayloads` (read N, write N) and then `ContentHash64` over the whole mapping (read N again), the
  second pass out of CPU cache for any real model and re-faulting pages under memory pressure. Hashing each
  1 MiB chunk as it is copied would remove one of three memory passes. Measure: wall time and page-ins
  (`/usr/bin/time -l`) of a load of a >= 1 GB model, cold cache, before and after.
- Nothing super-linear found: sema, the resolver and the accountant are O(tensors + ops) apart from
  `FindTensor` per embedding op (sema.cc:243) and a `std::string` built per operand lookup (sema.cc:440),
  both negligible at model scale.

## Tests that cannot fail / coverage holes

The test files were not read, so "what could these tests not fail on" is answered only where a grep
settles it:
- No test covers S01-frontend-1: no input of rank >= 3, no static leading dim.
- SaveSmf is exercised only as a fixture writer (model_io_test.cc, resource_analyzer_test.cc,
  update_compiler_test.cc, update_engine_test.cc, update_system_test.cc); whether any test saves a model
  the reader must refuse (S01-frontend-4) was not checked.
- Not assessed: vacuous assertions, tolerances, and silent skips in the seven test files.

## Coverage

| File | Read |
|---|---|
| compiler/diagnostics/architecting/error.h | FULL |
| compiler/diagnostics/diagnostic.h | FULL |
| compiler/diagnostics/generating/error.h | FULL |
| compiler/diagnostics/logger.cc | FULL |
| compiler/diagnostics/logger.h | FULL |
| compiler/diagnostics/parsing/error.h | FULL |
| compiler/diagnostics/passing/error.h | FULL |
| compiler/diagnostics/tokenizing/error.h | FULL |
| compiler/diagnostics/updating/error.h | FULL |
| compiler/frontend/accountant/resource_analyzer.cc | FULL |
| compiler/frontend/accountant/resource_analyzer.h | FULL |
| compiler/frontend/computation/graph_build.h | FULL |
| compiler/frontend/computation/parser.cc | FULL |
| compiler/frontend/computation/parser.h | FULL |
| compiler/frontend/computation/value_resolver.cc | FULL |
| compiler/frontend/computation/value_resolver.h | FULL |
| compiler/frontend/egressor/model_writer.cc | FULL |
| compiler/frontend/egressor/model_writer.h | FULL |
| compiler/frontend/ingressor/export_report.cc | FULL |
| compiler/frontend/ingressor/export_report.h | FULL |
| compiler/frontend/ingressor/model_reader.cc | FULL |
| compiler/frontend/ingressor/model_reader.h | FULL |
| compiler/frontend/operator/activation.cc | FULL |
| compiler/frontend/operator/convolution.cc | FULL |
| compiler/frontend/operator/linear.cc | FULL |
| compiler/frontend/operator/normalization.cc | FULL |
| compiler/frontend/operator/op_builder.h | FULL |
| compiler/frontend/representation/block.cc | FULL |
| compiler/frontend/representation/block.h | FULL |
| compiler/frontend/representation/operation.cc | FULL |
| compiler/frontend/representation/operation.h | FULL |
| compiler/frontend/representation/sir.h | FULL |
| compiler/frontend/representation/type.cc | FULL |
| compiler/frontend/representation/type.h | FULL |
| compiler/frontend/representation/value.cc | FULL |
| compiler/frontend/representation/value.h | FULL |
| compiler/frontend/topology/sema.cc | FULL |
| compiler/frontend/topology/sema.h | FULL |
| test/compiler/diagnostics/diagnostics_test.cc | NOT READ |
| test/compiler/frontend/golden_fixture_test.cc | NOT READ |
| test/compiler/frontend/model_io_test.cc | NOT READ (grep for input dims only) |
| test/compiler/frontend/operator_test.cc | NOT READ |
| test/compiler/frontend/parser_test.cc | NOT READ (grep for input rank/width only) |
| test/compiler/frontend/resource_analyzer_test.cc | NOT READ |
| test/compiler/frontend/sir_test.cc | NOT READ |
| test/fixtures/golden/make_golden.py | FULL |
| test/fixtures/golden/class.sds | NOT READ (binary) |
| test/fixtures/golden/eps6.smf | NOT READ (binary) |
| test/fixtures/golden/mlp.smf | NOT READ (binary) |
| test/fixtures/golden/tokens.sds | NOT READ (binary) |

Read outside the slice to settle a suspicion: source/language/model_format.h and .cc,
source/parallel/parallel_for.h (FULL); compiler/driver/update_compiler.cc:300-440, 640-855, 1930-2014;
compiler/driver/contract.cc (FULL); compiler/backend/selection/instruction_lowering.cc:236-310;
docs/formats.md:1-125; greps of lora_grafter.cc, arena_binder.cc, plan_assembly.cc, corpus_ingress.cc.
