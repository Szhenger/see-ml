# S06-tokenizer — findings (review 2026-12-21, tree 46fd26c)

Scope read: byte-level BPE (source/tokenizer), text ingest, SMTK format, unicode tables + generator,
compiler/frontend/tokenization/corpus_ingress, tool/seeml_tokenize.cc, tool/seeml/tokenizer_section.py, their tests.

Bottom line: **no HIGH found; 1 MEDIUM, 5 LOW.** Checked by reading against the reference's algorithm (Hugging Face
`tokenizers`: `Word::merge_all`, the `ByteLevel` regex, `Digits`, `AddedVocabulary` leftmost-longest) and found
to hold: the merge loop (min-heap by rank then position, lazy deletion — the pair-equality staleness test is
equivalent to the reference's merged-id test because symbols only grow rightwards), the GPT-2 pattern's
alternation order (contractions, ` ?` + letter / number / other runs, `\s+(?!\S)` giving all-but-last), the Digits
splitter running the pattern per piece, the special-token scan, the JSON reader (escapes, surrogate pairs, lone
surrogates refused, duplicate keys refused, nested values refused, CRLF handled, BOM refused loudly), the sanitizer
(output is well-formed UTF-8, idempotent), the window cut and the next-token mask shift (`mask[j] = target[lo+j+1]`),
the duplicate-window compare, and the Python writer against the C++ reader (SMTK_HEAD `8I 4i I` = SmtkHead; vocab
`u16 len + bytes`; merges `3×u32`; specials `u32`). The reference itself could not be run: this host's python3 has
no `tokenizers` (and no NumPy), so nothing here was compared with it by execution.

Reproductions: `out/review-2026-12-21/scratch/S06-tokenizer/repro.cc`, `repro2.cc`, built from the worktree root with
`clang++ -std=c++23 -O1 -I. <file> source/tokenizer/byte_level_bpe.cc source/tokenizer/text_ingest.cc source/parallel/parallel_for.cc`.

## Findings

### S06-tokenizer-1 — MEDIUM — the Unicode tables are pinned to the generating Python, not to the reference; the parity corpus cannot see a mismatch
- Where: source/tokenizer/unicode_tables.h:1-2,10 (Unicode 16.0.0), tool/gen_unicode_tables.py:26-37,
  source/tokenizer/byte_level_bpe.cc:63-65, test/fixtures/tokenizer/adversarial.txt.
- Claim: `\p{L}` / `\p{N}` come from Python 3.14's `unicodedata` (16.0.0); the reference's classes come from the
  Oniguruma bundled in the `tokenizers` wheel (the regex) and from Rust's std (`char::is_numeric`, Digits). Nothing
  compares the versions, and the golden corpus's newest code point is U+1F9E0 (Unicode 10.0), so a wheel whose
  tables are older — or, later, newer — than 16.0.0 passes `--tokenizer-parity` and still splits differently.
- Trigger: `"\U00031350's"` (CJK Extension H, Lo since Unicode 15.0, then `'s`). Core: pieces `[𱍐]['s]` → the `'s`
  token. A reference whose regex engine predates 15.0 classes the code point as "other": `[^\s\p{L}\p{N}]+` takes
  `𱍐'`, then `s` → ids `'`, `s`. Same shape for any letter or number added in 15.0–16.0 before a contraction
  (U+10D4A Garay letter, U+1E5F1 Ol Onal digit). Without a contraction after it the ids agree (no merge crosses the
  boundary), which is why this stays narrow.
- Why tests miss it: adversarial.txt holds nothing newer than Unicode 10.0 (ages listed with perl's Unicode::UCD:
  10.0 ×1, all others ≤ 9.0); bpe_test's expectations are hand-written, no reference in the loop.
- Evidence: core side REPRODUCED (`repro`, case 1: pieces (0,4) (4,6) for both U+31350 and U+1E5F1). Reference side
  PLAUSIBLE — check `Tokenizer.from_file(...).encode("\U00031350's").ids` against `seeml-tokenize` under each
  supported `tokenizers` wheel (which Unicode version its Oniguruma carries was not established here).
- Invariant: the table version is that of the reference the export was proven against (record the reference's
  version in the export report, or put post-15.0 letters/numbers before `'s` in the golden corpus so the gate fails).

### S06-tokenizer-2 — LOW — the prompt/response mask is cut by pre-token piece, not by token: the template's newline becomes a loss target
- Where: source/tokenizer/byte_level_bpe.cc:463-477 (EncodeSplit), source/tokenizer/text_ingest.cc:401-413,439-440;
  the rule is stated at byte_level_bpe.h:75-81 ("the token holding the response's first byte is the response's").
- Claim: `before` advances only at piece ends, so every id of the straddling piece is the response's — also an id
  holding only the template's `"\n"`.
- Trigger: a vocabulary with no merged token for the folded whitespace; record `{"prompt":"hi","response":"  yo"}`:
  rendered `…assistant\n  yo…`, piece `"\n "` → ids `\n`, ` `, both flagged, so "predict `\n` after `assistant`" is
  trained. At most one position per chat record whose response opens with two or more whitespace characters
  (indented code answers).
- Why tests miss it: bpe_test.cc:241 gives its vocabulary the merge (`"\n"`, `" "`), so the piece is one token;
  ingest_test.cc has no response with two leading whitespace characters.
- Evidence: REPRODUCED (`repro`, case 2: the `\n` after `assistant` has target flag 1 with response `"  yo"`, 0
  with `" yo"`).
- Invariant: a target flag is 1 only for an id whose bytes include a response byte (or the end marker).

### S06-tokenizer-3 — LOW — the Digits pass decodes past the span end; pieces overlap and a byte is encoded twice
- Where: source/tokenizer/byte_level_bpe.cc:367-378 (`Decode(text, k, …)` reads the whole text; SplitGpt2 gets the
  span's substring).
- Trigger: only a hand-made section (the exporter writes UTF-8 added tokens): pre_tokenizer 2, special token bytes
  `A3 78`, text `D9 A3 78` → pieces (0,2) and (1,3), ids `217 163 256` for three input bytes.
- Why tests miss it: no test has a special token that starts with a continuation byte; Load does not refuse one.
- Evidence: REPRODUCED (`repro2`, case 4). No out-of-bounds access: indices stay inside `text`.
- Invariant: the pieces partition the text (bound the decode by the span end, or have Load refuse a special token
  that is not well-formed UTF-8).

### S06-tokenizer-4 — LOW — document deduplication decides by a 64-bit FNV-family hash alone
- Where: source/tokenizer/text_ingest.cc:384-397; text_ingest.h:26 says "exact, by the sanitized bytes' hash".
- Claim: `seen.try_emplace(h, d)` drops a document on a ContentHash64 match without comparing bytes and records
  "duplicate of N"; the window drop below it compares the bytes ("the hash decides nothing on its own").
  ContentHash64 is striped FNV-1a (source/identity/hash.h), which says of itself that it is not cryptographic.
- Trigger: two different documents with equal ContentHash64 — none constructed (accidental odds ≈ n²/2^65).
- Evidence: READ for the rule; the consequence needs a constructed collision.
- Invariant: a document is dropped as a duplicate only when its sanitized bytes equal an earlier kept document's.

### S06-tokenizer-5 — LOW — a byte without a single-byte token is dropped and counted nowhere
- Where: source/tokenizer/byte_level_bpe.cc:396-399; byte_level_bpe.h:68-71 says "the ingest path counts such bytes
  first", but text_ingest.cc:193-215 counts invalid UTF-8, controls and bidi controls only.
- Trigger: a section whose vocabulary lacks byte 0xC3 (a BPE trained without the full byte alphabet), record
  `{"text":"café"}`: the byte vanishes from the ids and every manifest count is 0. Parity with the reference holds
  (it drops the same character); the manifest's "every dropped … recorded" does not.
- Evidence: READ (bpe_test.cc:221-232 asserts the drop itself as intended).
- Invariant: bytes the encoder drops are counted, or Load refuses a vocabulary without all 256 single-byte tokens.

### S06-tokenizer-6 — LOW — `Ingest` crashes on seq_len = UINT64_MAX (not reachable through the compiler)
- Where: source/tokenizer/text_ingest.cc:313,445,458-459: only zero is refused; `seq_len + 1` wraps to 0, the
  "fewer than one record" test passes, and `ids.size() / rec` divides by zero.
- Trigger: `Ingest(tok, 0, {{"abcdef"}}, {.seq_len = UINT64_MAX})`.
- Evidence: REPRODUCED in isolation (`repro2 seq`: killed, exit 138). The compiler bounds seq_len by the batch
  before IngestCorpus (compiler/driver/update_compiler.cc:396-400, call at :426); the device passes
  `header.seq_len` (runtime/host/update_main.cc:381), whose bound in the plan loader was not checked here.
- Invariant: Ingest refuses a seq_len whose record width does not fit, as Dataset::FromTokens does (`seq >= UINT64_MAX`).

## Performance (algorithmic)

- P1 source/tokenizer/byte_level_bpe.cc:388-455 — EncodePiece makes five heap allocations per piece (ids, prev,
  next, the heap's vector, vector<bool>) and there is no piece→ids cache, though prose repeats its words (the
  reference caches every word); byte_level_bpe.h:23-25 claims "no allocation beyond the output". Win: most pieces
  of a prose corpus become one hash lookup. Measure: ids/s of `seeml-tokenize` on a docs corpus with and without a
  cache; malloc counts under Instruments.
- P2 byte_level_bpe.cc:328-384,463-477 — PreTokenize materialises 16 bytes per piece for the whole document (a
  1 GB .txt is several GB of pairs), appends the specials and `std::sort`s everything (O(P log P)) though spans and
  specials come out in text order; EncodeSplit then hashes every piece (`ids_.find`, :469) only to learn whether it
  is a special, which PreTokenize knew. Win: one streaming pass, O(P), no hash per piece. Measure: peak RSS and
  wall of `seeml-tokenize` on a large .txt.
- P3 byte_level_bpe.cc:51-65,252-311,367-377 — every code point costs up to three binary searches (677 / 144 / 10
  ranges) with no ASCII fast path; an "other" run does all three per character; under Digits every code point is
  decoded and classed twice. Win: a 128-entry class table for ASCII. Measure: pieces/s on ASCII text.
- P4 text_ingest.cc:373-391,409-412,462-537 and corpus_ingress.cc:27-31 — the text is held three to four times
  (file bytes → std::string copy → Sanitize copy → a `key` copy per document just to hash it) and the token stream
  three times (ids, kept_ids, sds). Win: peak ≈ 1× text + 1× ids. Measure: peak RSS of a compile on a large corpus.
- Complexity on adversarial input is fine: a megabyte of one byte is one piece, O(n log n) in the heap (at most 3n
  entries); a megabyte of spaces is one linear scan; the special scan is O(n × specials) worst case.

## Tests that cannot fail / coverage holes

- test/tool/tokenizer_test.py tier-2 classes (TextCorpusTest, TrainedTokenizerParityTest, SmolLmSectionTest,
  SmolLmDataPathTest) skip without `tokenizers`; on this host's python3 no test compares the core with the reference.
- The parity corpus: nothing newer than Unicode 10.0, no U+0085 / U+2028 / U+2029, no Lm letter (S06-tokenizer-1).
- test/tool/runner_text_test.py compares the device's run with the compiler's corpus; both call the same vendored
  `Ingest`, so no defect inside `Ingest` or the encoder can fail it (it guards the plumbing only).
- bpe_test.cc `EncodeSplitSeesTheJoinAsOneString`: the straddling piece is one token there, so the piece rule and
  the token rule give the same count (S06-tokenizer-2).
- bpe_test.cc `TheGpt2PatternSplitsAsTheReferenceDoes`: hand-written expectations; a misreading of the regex shared
  by code and test passes.
- Load refusals with no test in bpe_test.cc: "repeats token", "repeats an earlier pair", "a special id is out of
  range" (eos/bos/unk/pad), "empty token", "vocabulary larger than the section", "more merges than the section
  holds" (test/fuzz/binary_formats.cc may reach them — not read).
- ingest_test.cc: no lone-surrogate `\u` escape, no `\u0000`, no CRLF line, no BOM line, no seq_len extreme (the
  code handles or refuses the first four; read, not tested).

## Coverage

| File | Read |
|---|---|
| compiler/frontend/tokenization/corpus_ingress.cc | FULL |
| compiler/frontend/tokenization/corpus_ingress.h | FULL |
| source/tokenizer/byte_level_bpe.cc | FULL |
| source/tokenizer/byte_level_bpe.h | FULL |
| source/tokenizer/text_ingest.cc | FULL |
| source/tokenizer/text_ingest.h | FULL |
| source/tokenizer/tokenizer_format.h | FULL |
| source/tokenizer/unicode_tables.h | PARTIAL (lines 1-40 and 260-271 read; the whole file proven byte-identical to `python3 tool/gen_unicode_tables.py`, Unicode 16.0.0) |
| test/fixtures/tokenizer/adversarial.txt | FULL (viewed; code points classed by category and by Unicode age) |
| test/source/tokenizer/bpe_test.cc | FULL |
| test/source/tokenizer/ingest_test.cc | FULL |
| test/tool/runner_text_test.py | FULL |
| test/tool/tokenizer_test.py | FULL |
| tool/gen_unicode_tables.py | FULL |
| tool/seeml/tokenizer_section.py | FULL |
| tool/seeml_tokenize.cc | FULL |

Outside the slice, read in part to check interfaces: source/identity/hash.h (FULL), source/language/dataset_format.h
(20-206), runtime/pipeline/dataset.cc (FromTokens, ValidateClassLabels), runtime/host/update_main.cc (296-416),
tool/export_model.py (tokenizer_parity, 1038-1091), tool/seeml/formats.py (SMTK constants).
