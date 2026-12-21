# S12a-tools-export-pack — findings

Tree 46fd26c. Time-boxed pass. Product files read in full: tool/export_model.py, tool/pack_update.py,
tool/seeml/formats.py, tool/seeml/content_hash.py, tool/seeml/__init__.py, tool/seeml_abi.cc. Reference read in
full: source/language/model_format.h, source/language/dataset_format.h, source/plan/schema.h,
runtime/storage/checkpoint_format.h, source/identity/hash.h, compiler/frontend/ingressor/model_reader.cc,
compiler/frontend/ingressor/export_report.{h,cc}; in the relevant parts: runtime/executor/attention.cc (RoPE),
runtime/loader/contract.cc (relaxed permit), compiler/backend/packaging/native_emitter.cc (build.sh gate),
tool/certify_numerics.py:895-1205 (what pack_update calls).

Result: no HIGH. 1 MEDIUM (a gate that cannot fail on a defect class), 3 LOW. The exporter's fidelity was
checked by reproduction at the FILE level and is clean for the architectures it accepts (see the last block of
`## Findings`). Scratch: out/review-2026-12-21/scratch/S12a-tools-export-pack/.

## Findings

### S12a-1 — MEDIUM — the logits-parity "proof" never touches the SMF it is recorded against
- tool/export_model.py:1180-1208 (`hf_parity`), :1804-1813 (CLI), :1818-1823 and :995-1035 (the report).
- Claim: `--hf-parity` compares `transformers` with `reference_decoder_logits(conv[...])`, a NumPy forward over
  the in-memory converted arrays, and then writes `logits_parity_checked: true` + the delta into the report
  that is bound to the SMF by `smf_hash`; the compiler copies it into plan metadata (EXPORT_LOGITS_PARITY).
  Nothing in that proof reads the file, or the graph `_emit_decoder_graph` / `_SmfBuilder` wrote.
- Trigger: any defect in graph emission or serialization — `rope_k` reading `p+"q"`, the Qwen2 AddBias op
  dropped, attr1 / attr2 not written (θ or ε silently falling back to 10000 / 1e-5), a wrong `version` — writes
  a file whose forward is not the checkpoint's, and the report still states parity at ~6e-5.
- Why tests miss it: `reference_decoder_logits`, `hf_parity` and `hf_llama_to_seeml` are used nowhere under
  tool/ or test/ except export_model.py and test/tool/export_model_test.py (grep); that test compares two NumPy
  forwards (`_check_mapping`) and `test_the_imported_checkpoint_compiles` asserts the compiler's exit code only.
- Evidence: READ. Not a present wrong result: scratch `smf_graph_parity.py` interprets the written file's own
  op list and matches an independent HF forward to 2.7e-6 (below) — which is the measurement the gate lacks.
- Invariant: a parity figure bound to a file's hash is measured on that file's graph (ideally the compiled
  eval program), or the report names it as array-conversion parity.

### S12a-2 — LOW — `SMF_DEFAULT_NORM_EPS` and other restated seam constants are outside the manifest
- tool/seeml/formats.py:75 (`SMF_DEFAULT_NORM_EPS = 1e-5`), :328 (literal `18`, the relaxed version), :91-101
  and :135-139 (SDS / SMTK field ORDER — only the byte totals 40 / 64 / 52 are held), :145-147 and :167
  (per-feature SEEU versions), :398-402 (probe-trace record layouts); tool/seeml_abi.cc:141-146 prints
  `default_rope_base` and not `kSmfDefaultNormEps`. The default is spelled four times with no machine link:
  model_format.h:227, source/plan/instruction.h:692, compiler/frontend/operator/op_builder.h:42, formats.py:75.
- Claim: `check_against` (formats.py:427-551) cannot fail on a drift of these. For the epsilon the consequence
  is silent: the exporter elides attr2 when eps rounds to Python's default (export_model.py:447), so a C++
  default that moved is applied to every 1e-5 model.
- Trigger: change `kSmfDefaultNormEps` (or swap two same-width SDS header words in a later version):
  formats_test and CI's manifest diff both pass.
- Evidence: READ. (Today the planes agree: the committed abi.json equals a standalone build of seeml_abi.cc.)
- Invariant: every constant formats.py restates is in abi.json or pinned by a test.

### S12a-3 — LOW — the feature-corpus exporter narrows and admits what the token exporter refuses
- tool/export_model.py:1341-1348 and :1334 (`export_sds`) vs :1441-1469 (`_token_records`).
- Claim: `lab.astype("<i4")` wraps an int64 class label outside int32 and passes negatives; inputs are not
  checked for NaN / Inf; N == 0 writes a header-only file.
- Trigger / REPRODUCED (scratch `low_repros.py`): `export_sds(x, [2**32 + 1, -1, 7], p)` stores classes
  `[1, -1, 7]`; a NaN feature row exports without refusal; `export_token_sds` refuses the same id ("does not
  fit int32").
- Reach: narrow. The device refuses a negative or out-of-range class label (runtime/pipeline/dataset.cc:466)
  and an empty corpus (:310); a wrapped label that lands inside [0, classes) trains silently as that class. No
  finite check on feature rows was found in dataset.cc (grep only).
- Why tests miss it: FeatureCorpusTest feeds labels in [0, 5) and finite rows only.
- Invariant: one ingest rule for both corpus kinds — refuse what does not fit, never narrow.

### S12a-4 — LOW — `--hf` error paths that leave the exit-code contract
- tool/export_model.py:809-814: a config.json lacking a required key raises KeyError, outside the
  `(ValueError, RuntimeError)` handler at :1831 that prints `export_model.py: --hf: …` and exits 2. Same class:
  JSON-null `rope_theta` (:816, TypeError) and an unwritable output directory (:159, OSError).
- REPRODUCED (`low_repros.py`): a config with no `hidden_size` → exit 1, last line `KeyError: 'hidden_size'`.
- Invariant: a bad checkpoint is a named refusal with exit 2, as the module docstring states for bad input.

### Checked and found correct (no finding)
- REPRODUCED clean — the SMF FILE computes the checkpoint: scratch `smf_graph_parity.py` parses the bytes
  `--hf` wrote, executes the file's own op list (kernel semantics per attention.cc) and compares with the test
  suite's independent HF forward: llama GQA tied (v4) 1.3e-6, llama MHA untied θ=5e5 (v5) 5.2e-7, qwen2 with
  q/k/v biases ε=1e-6 θ=1e6 (v6) 2.8e-7, qwen2 8 heads / 2 kv heads 2.7e-6, on logits of size 2.5–4.3. So
  transposition, GQA repeat, the RoPE permutation on q and k (weights and biases), θ and ε carriage, the tied
  head and the lowest-version rule all hold in the bytes.
- READ — the NumPy reference equals the device kernel: rotation direction, interleaved pairs and the f32
  multiplicative frequency recurrence match runtime/executor/attention.cc `Rotate<false>`; 1/sqrt(d); RMSNorm
  ε inside the sqrt. Refused, not mis-exported: o_proj bias, mlp_bias, rope_scaling / non-default rope_type,
  two disagreeing θ, non-silu act, head_dim ≠ D/H, odd head width, H % Hkv ≠ 0, seq_len > max positions,
  integer-dtype tensors, model_type other than llama / qwen2.
- READ — SMF writer vs LoadSmf (preamble, strings, seq_len, v7 tokenizer words, tensor records, per-version
  attr words, 64-byte placement after the metadata); SDS v1–v4 writers vs dataset_format.h (headers, mask
  padding, soft block order, v4 tail words, the (k+2)·2^-22 tolerance); PLAN_HEADER / INSTRUCTION /
  EMIT_ENTRY / CKPT_* vs schema.h / checkpoint_format.h field by field; the export report's keys and types vs
  export_report.cc's strict reader.
- REPRODUCED clean — the manifest: `clang++ -std=c++23 -I. tool/seeml_abi.cc` into scratch prints exactly the
  committed tool/seeml/abi.json, and `python3 tool/seeml/formats.py` exits 0.
- READ — content_hash.py vs hash.h and ParallelChunkGrain / Count (lane seeds, tail bytes, chunk geometry,
  empty input, the NumPy variant's last partial chunk).
- READ — pack_update: a package is a directory, there is no archive (member path traversal does not apply);
  the certificate is checked in full before the attestation is written, a failing one removes it, a relaxed
  plan without one is refused; the plan seal itself is not verified by the packer (magic only), by design —
  the runner verifies it at load. `formats.relaxed_opcodes` returns [] for a plan newer than the tool
  (formats.py:328-330), so an old packer reports 0 relaxed instructions and asks for no certificate; the
  device gate does not depend on it (build.sh recomputes the attestation line, VerifyRelaxedPermit counts
  every program, contract.cc:446-457).
- The slice's own tests pass at this commit with NumPy + torch + transformers present: export_model_test 28,
  formats_test 13, pack_update_test 36, no skips.

## Performance (algorithmic)
- tool/export_model.py:957, :1024 (reached from :969 and again from :1819), :1229 — the tokenizer section is
  hashed with the pure-Python `content_hash64` ("about a second per megabyte", content_hash.py:11) up to four
  times per `--hf … --text-corpus` export, on a path where NumPy is already loaded and `content_hash64_np`
  exists. Hash once and pass it along, as `smf_hash` already is: three of four passes go, and the one left is
  about two orders faster on the NumPy kernel. Measure: count the calls and the wall time of `--hf` on a
  150k-token tokenizer (not timed here: battery).
- tool/export_model.py:869-873 (`kv_cols`): GQA is expanded to H query heads, so wk / wv grow by H / Hkv (7× on
  a 14-head / 2-kv model) in the SMF, the plan's rodata and every k / v GEMM. Stated in the code as a format
  limit; the win needs kv heads in the format, measured as rodata bytes and attention-projection GEMM flops.

## Tests that cannot fail / coverage holes
- test/tool/export_model_test.py: nothing executes an exported file — see S12a-1. `ref_serialize`, the byte
  oracle, writes no attr2, so SMF v6 / v7 metadata has no independent oracle in this file (v6 is pinned by
  golden eps6.smf, produced by the same writer and read by golden_fixture_test.cc).
- test/tool/pack_update_test.py: every fabricated plan is `b"SEEU" + bytes(range(256)) * 3`, whose version
  word is 0x03020100, so `relaxed_opcodes` returns [] for all of them: this file never reaches the relaxed /
  certificate / scope branches of `pack()` (pack_update.py:443-481). They are driven from
  test/tool/certify_numerics_test.py and relaxed_gate_test.py (other slices; confirmed by grep only).
- test/tool/formats_test.py:94 skips the manifest-currency test when `seeml-abi` is not built (CI's seam step
  diffs it unconditionally). What `check_against` does not hold: S12a-2. seeml_abi.cc's hand-written lists for
  fused stages, tokenizer kinds, pre-tokenizers and flags carry no count assertion (smf_ops has one, :139), so
  a new enumerator there would not change the manifest.

## Coverage
| File | Coverage |
|---|---|
| tool/export_model.py | FULL |
| tool/pack_update.py | FULL |
| tool/seeml/__init__.py | FULL |
| tool/seeml/abi.json | PARTIAL (lines 1–12 read; the whole file machine-compared with seeml_abi.cc's output and with formats.py) |
| tool/seeml/content_hash.py | FULL |
| tool/seeml/formats.py | FULL |
| tool/seeml_abi.cc | FULL |
| test/tool/export_model_test.py | FULL |
| test/tool/formats_test.py | FULL |
| test/tool/pack_update_test.py | FULL |

Not done in the time box: the soft-label validity rules were compared with the header's prose only, not with
runtime/pipeline/dataset.cc's checker; `export_smf` (the torch MLP path) was read and its tests run, not
executed against a compiled plan; tool/seeml/tokenizer_section.py (special ids, vocab padding) belongs to S06.
