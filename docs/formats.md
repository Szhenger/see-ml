# SeeML Binary Formats

## Why bytes, and how to read this document

Every artifact SeeML produces or consumes — models, corpora, plans, checkpoints — is a binary file with a fixed layout. Why binary, when JSON exists? Because these files are mostly *tensors* — millions of floats — and the device-side loader must be tiny and paranoid. A format you can parse with bounds-checked `memcpy` is a format you can *prove* things about. Three conventions apply everywhere:

- **Little-endian, always.** `0x31464D53` is stored least-significant byte first. Rather than swap bytes on big-endian machines, the readers refuse to compile there (`static_assert`): every target is little-endian, so byte-swapping code would be untested dead weight.
- **No padding.** A compiler normally inserts invisible padding between struct fields. Here the file headers are `#pragma pack(1)` structs, and `SmtkHead`, `PlanMetadata` and `LedgerEntry` put every field on its natural alignment anyway, so `sizeof` is the wire size, pinned by a `static_assert`.
- **Magic numbers.** Each format opens with four bytes that read as its name (`"SMF1"`, `"SDS1"`, `"SEEU"`, `"SEKP"`), so a corpus fed where a model belongs dies on byte 0 with a clear message, not on byte 40,000 with a weird one.

## One statement per plane, checked by machine

Every layout is declared twice — in the C++ headers and in `tool/seeml/formats.py`. `seeml-abi` prints the C++ side's magics, versions, enums and struct offsets as JSON, committed as `tool/seeml/abi.json`; CI regenerates it and fails on a diff, and `test/tool/formats_test.py` compares `formats.py` with it. So a format change is a three-step edit: the header, `formats.py`, and `build/seeml-abi > tool/seeml/abi.json`. `seeml-seeu-dump --json` does the same for whole plans, against the Python reader.

The manifest holds every magic, version and floor, the enums and flag values, and every field (name, offset, size) of the SEEU and SEKP structs. Of the SDS and SMTK heads it holds the sizes, not the field order; and it does not hold the default normalization epsilon, the relaxed-opcode tuples (`RELAXED_ATTENTION_OPCODES` omits 57), most per-feature version constants, `DATA_FLAGS_MASK`, the attention stats constants or the probe trace's records. Those agree by review only.

## Versions: what a reader accepts, what a writer writes

Each reader accepts a range of versions, so a deployed fleet is not stranded by a format change. An **additive** change — a new opcode, flag bit or field in bytes that were zero, zero meaning "absent" — raises the current version. A **semantic break** — a field that changes meaning — raises the oldest readable one: misreading an old file is worse than refusing it. A file *newer* than its reader is refused, since forward compatibility cannot be proven, and a feature *below* the version that introduced it is corruption, refused by name.

```
format  current  reads   writers write
SMF     v7       v1-v7   tool/export_model.py: the lowest version that carries
                         the model (3, 4, 5, 6, or 7 with a tokenizer);
                         SaveSmf (compiler/frontend/egressor/model_writer.cc):
                         6, or 7 with a tokenizer
SDS     v4       v1-v4   token corpus 2, feature corpus 1; either is 3 when
                         it names a tokenizer, a token corpus also when masked;
                         a token corpus is 4 when it carries a sparse teacher
SEEU    v28      v4-v28  the compiler: 26; 27 when the plan carries opcode 58;
                         28 when it carries the ctx-kl pair (59, 60)
SEKP    v6       v6      6
```

## First, a word about hashes

Several formats carry 64-bit hashes; what are they, and what are they *not*? The workhorse is **FNV-1a**, a classic non-cryptographic hash, almost embarrassingly simple:

```
h = 0xcbf29ce484222325                    (the "offset basis")
for each byte b:  h = (h XOR b) × 0x100000001b3   (the "FNV prime")
```

Any flipped bit avalanches through the multiplications and changes the digest — exactly what detecting *corruption* needs.

For whole-file identity there is a faster sibling, **`ContentHash64`** (`source/identity/hash.h`), which fixes FNV's one weakness — it is serial — twice over. **Striping:** eight FNV lanes, byte i feeding lane i mod 8, each seeded differently (the offset basis XOR a multiple of a golden-ratio constant), keep a core's pipeline full. **Chunking:** 1 MiB chunks hashed in parallel, their digests folded *in chunk order* with the total length; the boundaries depend on the size, never the thread count, so the digest is the same on one core or eight. It deliberately does **not** equal `Fnv1a64` of the same bytes; a version says which a field uses (SEEU v3 and v4, SEKP v3). A plan's seal, `PlanSelfHash`, is the chunked form over the plan with the seal field at zero.

The caveat, as bluntly as possible: **these hashes detect accidents, not adversaries.** There are no keys and no signatures. They answer "is this the same file, uncorrupted?" — never "do I trust whoever sent this?" Authenticate plans in your update transport (TLS, signed manifests — whatever your deployment already uses).

### The numerics certificate and its attestation

One rule leans on the plan's seal, and shares its caveat. *Relaxed* instructions (`kFlagRelaxed`, from `--precision certified-bf16`) permit a backend another rounding or summation order ([runtime.md](runtime.md)), so such a plan ships only beside a granted **numerics certificate** (`numerics_certificate.json`, from `tool/certify_numerics.py`) that measured the difference on the plan's own operands. It hashes the plan, so it cannot live inside it.

- **Where the package is built,** `tool/pack_update.py` holds the certificate to the plan (`check_certificate`): schema and self-digest; the plan's SHA-256 (the corpus's and source model's are checked only by `certify_numerics.py verify --corpus/--source`); a `granted` verdict **re-derived from its own evidence** — each enforced site's error and the free run's deviations within the recorded tolerances, the gate's verdict equal in both arms; a site for every relaxed instruction; tolerances positive, finite and within their ceilings (site 1e-4, relaxed GEMM 2⁻⁷, loss 1e-2); a free run of at least 2 steps.
- **The attestation.** Beside a granted certificate, `certify` (and `pack_update.py`, after its check) writes `numerics_certificate.attest`, one line: `seeml-numerics-certificate v1 granted plan-sha256=<hex> plan-seal=<hex16> certificate-sha256=<hex>`. The package's `build.sh`, which cannot parse JSON, recomputes that line from the plan, its seal and the certificate, compares it whole, and only then compiles the seal (`PlanHeader::plan_hash`) into the runner as `-DSEEML_CERTIFIED_PLAN_HASH`.
- **The device** enforces that binding and nothing more: a plan with a relaxed instruction loads only if its seal is the one the binary was built with ([runtime.md](runtime.md)). A recompile changes the seal: re-certify and rebuild.
- **The scope.** A certificate from `certify --scope cpu` covers the CPU alone: its contract carries `"scope": "cpu"` and its attestation ends `scope=cpu`. `build.sh` reads the scope from the certificate's own bytes, so a line that drops it is a mismatch and no build, and compiles `-DSEEML_CERTIFIED_SCOPE_CPU=1` beside the seal. The runner then runs the plan relaxed on the CPU and exact on any other backend, saying so on stderr. A certificate with no scope covers every backend. The packer refuses a CPU-scoped certificate beside a `build.sh` that cannot compile the scope.

This defends against accident: a stale, edited or mismatched certificate, or a plan swapped beside the binary or named by `--plan`. Not against an adversary: the seal is a 64-bit non-cryptographic hash, so whoever can forge a collision, or rebuild the binary, is not stopped; the device never sees the certificate; and neither certificate nor attestation is keyed — both can be written by hand.

## SMF — SeeML Model Format (`.smf`, v7)

The dependency-free model container `tool/export_model.py` produces and `seeml-update-compile` consumes (source and teacher models). It answers two questions: *what are the tensors?* and *what is the computation graph over them?*

```
u32 magic  "SMF1" (0x31464D53)
u32 version; u32 num_tensors; u32 num_ops
str input_name; str output_name   (str = u16 length + bytes, no terminator)
u64 seq_len          (v3+) rows per sequence; 0 = non-sequential
u64 tokenizer_offset (v7+) absolute offset of the tokenizer section; 0 = none
u64 tokenizer_size   (v7+) its byte size
tensors[num_tensors]:
  str name; u8 rank
  u8  flags          bit 0 = constant (a weight); else graph I/O
  i64 dims[rank]     -1 = dynamic batch (a non-constant's leading dim only)
  u64 data_offset    absolute offset of the f32 payload (0 if not constant;
                     readers ignore it there)
  u64 byte_size      volume × 4 for a constant
ops[num_ops], topologically ordered:
  u8  kind           0 MatMul  1 AddBias  2 Relu
                     3 Gelu    4 Silu     5 Mul    6 LayerNorm    (v2)
                     7 Add     8 RmsNorm  9 Rope   10 Attention   (v3)
                     11 Embedding                                  (v4)
  str name; u8 num_inputs; str inputs[num_inputs]; str output
  u32 attr0          (v3+) num_heads for Rope / Attention; 0 elsewhere (unchecked)
  u32 attr1          (v5+) Rope: rotary base θ, f32 bits (0 = 10000); 0 elsewhere
  u32 attr2          (v6+) LayerNorm / RmsNorm: epsilon, f32 bits (0 = 1e-5;
                     else finite, positive); 0 elsewhere
tokenizer section    (v7) 64-aligned
payloads             each constant tensor's f32 data, 64-aligned
```

The metadata comes first, then the tokenizer section and the payloads, each proven 64-aligned, after the metadata, overlapping nothing. A nonzero `attr1` or `attr2` on a kind that does not define it is refused. The versions: v2 adds kinds 3–6; v3 kinds 7–10, `seq_len` and `attr0`; v4 kind 11 and the token-id input; v5 `attr1`; v6 `attr2`; v7 the tokenizer words and section. A file without `attr1` or `attr2` means base 10000 and epsilon 1e-5.

Op signatures: `MatMul(x, W)`, `AddBias(x, b)`, unary activations `(x)`, `Mul(x, y)` / `Add(x, y)` (same shape), `LayerNorm(x, gamma, beta)` and `RmsNorm(x, gamma)` over the last dim, `Rope(x)`, causal `Attention(q, k, v)` over `seq_len` rows, and `Embedding(tokens, table)`. A token-native model's input is a rank-1 dynamic (`{-1}`) non-constant of i32 token ids, read *only* by embedding ops gathering rows of a constant `[vocab, dim]` table. Any other model's input is a batch of feature rows, `{-1, width}`. The compiler refuses an input of any other shape, and a constant whose `byte_size` is not both its data's length and its dims' volume × 4. Three design choices worth noticing:

- **Strings are length-prefixed**, so a parser bounds-checks *before* reading; one scanning for a terminator can run off the end.
- **Ops arrive topologically ordered**: dependency resolution moves from every reader into the writer, and the reader's check is a linear scan ([compiler.md](compiler.md)).
- **Data offsets are absolute and 64-byte aligned** — aligned so a mapped tensor starts on a cache line, *absolute* because each survives compilation into the plan's emit table as the address where commit applies `W′ = W + Δ` to this very file. The format is designed to be *updated in place*.

`LoadSmf` records the file's `ContentHash64` as the model's identity; the plan carries it, and commit refuses any file that does not match.

### The tokenizer section (SMTK, v7)

A v7 file may carry its tokenizer: one self-describing blob (`source/tokenizer/tokenizer_format.h`) the exporter writes from the checkpoint's own `tokenizer.json` and `tokenizer_config.json`. The compiler's tokenizer is built from it alone; no `--tokenizer` flag exists. Its `ContentHash64` is the identity every corpus is bound to (SDS v3 and plan v22 `tokenizer_hash`).

```
u32 magic "SMTK"; u32 version (1)
u32 kind            1 = byte-level BPE (the GPT-2 family)
u32 pre_tokenizer   1 = the GPT-2 split pattern; 2 = Digits(individual), then it
u32 flags           bit 0 add_prefix_space, bit 1 NFC normalizer — both refused
u32 vocab_size; u32 num_merges; u32 num_special
i32 eos_id; i32 bos_id; i32 unk_id; i32 pad_id     (-1 = none)
u32 chat_template_len; bytes chat_template         (Jinja source, verbatim, uninterpreted)
vocab[vocab_size]:    u16 len; bytes     the token's BYTES (the byte-level string mapped
                                         back through the GPT-2 byte<->unicode table)
merges[num_merges]:   u32 a, u32 b, u32 c   in rank order; c's bytes are a's then b's
special[num_special]: u32 id              split before the pattern, longest match first
```

The fixed head, through `chat_template_len`, is 52 bytes. The core implements one family — byte-level BPE with the GPT-2 pattern, optionally after the Digits splitter, special tokens first — and both planes refuse every other construct by name: the exporter writes no normalizer, explicit `Split` pattern, byte fallback, unknown token or non-BPE model, and the reader takes no kind, pre-tokenizer or flag it does not run. The encoder is proven against the reference tokenizer at export (`tool/export_model.py --tokenizer-parity`, over `test/fixtures/tokenizer/adversarial.txt`, through `seeml-tokenize`), and the vocabulary must be the embedding table's rows and the head's width.

## SDS — SeeML Dataset (`.sds`, v4)

The corpus container — deliberately the simplest format in the family, because a dataset is just samples:

```
u32 magic "SDS1"; u32 version (1, 2, 3 or 4)
u64 num_samples; u64 input_dim
u32 label_kind      0 none | 1 class index (i32) | 2 dense (f32[label_dim])
u32 input_kind      (v2) 0 = f32 feature rows | 1 = i32 token records
                    (padding in v1, must be 0)
u64 label_dim
u64 tokenizer_hash  (v3) the SMF tokenizer section the ids came from; 0 = none
u32 flags           (v3) bit 0 = token records carry a loss mask
                    (v4) bit 1 = token records carry a sparse teacher
u32 reserved; u64 reserved   (v3) must be 0
                    (v4) the u32 is soft_k, the teacher's top-k (1..256);
                    the u64's low half the f32 bits of the temperature the
                    teacher's probabilities were taken at (in [1e-3, 1e3]),
                    its high half 0
records[num_samples]:
  input_kind 0: f32 input[input_dim], then the label
  input_kind 1: i32 tokens[input_dim + 1] and NO stored label — one
                sequence per record; inputs are tokens[0..S), the
                next-token class labels the shifted view tokens[1..S],
                derived at serving time (label_kind 1, label_dim 0);
                under the mask flag, then u8 mask[S] padded to 4 bytes:
                1 where the next token is a loss target, 0 where the
                feeder stages the label -1 the masked loss ignores
                (every record keeps at least one target);
                under the sparse-teacher flag (v4), then per record
                i32 ids[S·k], f32 probs[S·k], f32 rest[S]: for each of the
                S positions the teacher's k most probable next tokens, their
                probabilities, and the mass it left on every other token
```

A 40-byte header (64 from v3), then fixed-size records — so sample k lives at a *computable* offset, no index needed. `label_kind` covers the three training modes: a class index for cross-entropy, a dense vector for regression with MSE, none for distillation, where the teacher provides the target. Token corpora shuffle, split and replay whole records, so no sequence is ever cut or mixed. v2 gives v1's padding word meaning as `input_kind`; v3 adds the 24-byte tail; v4 gives the tail's two reserved words meaning and is written only for a corpus that carries a sparse teacher, so every earlier corpus keeps its bytes.

**The sparse teacher (v4)** is what context distillation trains against ([compiler.md](compiler.md)): a teacher model read each record *behind a context the student will not see* and left, per position, a distribution over the next token. A dense one is a float per vocabulary entry per position — 49,152 for SmolLM, 200 KB a position — so the corpus keeps the `k` largest probabilities, their ids, and one number for everything else: `rest = 1 − Σ probs`, computed as a sum over the dropped entries, never as that difference. A position costs `8k + 4` bytes (260 at k = 32), and the objective built on it is a lower bound of the dense one that is tight where the teacher is confident. A position's `k` entries are in canonical order — probability descending, ties by ascending id — so two writers of the same teacher produce the same bytes. `tool/distill_corpus.py` writes it ([usage.md](usage.md)). Beyond the rules below, a v4 corpus is refused when:

- `soft_k` is outside [1, 256] or exceeds the model's vocabulary; the temperature is not a finite value in [1e-3, 1e3]; the flag is missing (v4 exists for the teacher alone) or a loss mask rides beside it (not yet);
- a position's ids repeat or fall outside the vocabulary; a probability or a rest mass is outside [0, 1] or not finite; or `Σ probs + rest` is further from 1 than `(k + 2)·2⁻²²` — the rounding of `k + 1` floats, not a tolerance for a teacher that does not sum to one;
- `k` equals the vocabulary and a rest mass is not exactly zero (no entry is left for it to sit on);
- the plan it is fed to does not carry the ctx-kl objective, or was compiled for another `k` or temperature: the staged block has one layout and the plan's kernels read exactly that one.

For every version, refused:

- a file the records do not fill exactly — appended bytes or a short file are refused, not read around;
- a negative token id, an unknown flag bit, a mask without token records, a nonzero reserved word;
- under a plan bound to a tokenizer (v22), a corpus naming another section, whose ids would mean other strings (one naming none is taken on its geometry).

## SEEU — Update Plan (`.seeu`, v28)

The star of the show: the fully compiled update. One file holds four instruction streams — **train**, **eval** (forward and loss, for the validation gate), **merge**, and under gradient accumulation **step** (the optimizer alone; train then computes gradients only) — with the frozen weights (*rodata*), the initial image of the arena's persistent segment, and the emit table. A `PlanHeader` at offset 0 addresses every section, each 64-byte aligned; the definition is `source/plan/schema.h` (currently v28).

### The header

320 bytes; a version marks a field carved later from bytes that were zero.

```
off  type   field                       meaning
  0  u32    magic                       "SEEU" (0x55454553)
  4  u32    version                     4..28
  8  u64    arena_size                  the one device allocation, bytes
 16  u64    persistent_size             its checkpointed prefix (adapters, moments)
 24  u64×2  input_ref, input_floats     the input slot; batch × width floats
 40  u64×2  label_ref, label_bytes      the label slot; bytes per batch
 56  u32    label_kind                  0 none, 1 class indices (i32), 2 dense f32,
                                        3 sparse teacher (v28): the soft block
 60  u32    optimizer_kind              0 SGD, 1 AdamW (any other word refused)
 64  u64    loss_ref                    the scalar loss slot
 72  u64×2  train_instr_offset, _count
 88  u64×2  merge_instr_offset, _count
104  u64×2  rodata_offset, _size        frozen weights (student, and teacher)
120  u64×2  persist_init_offset, _size  the image copied to the arena's start
                                        (no larger than persistent_size)
136  u64×2  emit_table_offset, emit_count
152  f32×5  lr, beta1, beta2, eps,      each finite: lr > 0, betas in [0, 1),
            weight_decay                eps > 0, weight decay ≥ 0
172  u32    gemm_tile_k            v11  CPU GEMM K tile (multiple of 4; 0 = default)
176  u64    batch                       rows per step (nonzero)
184  u64    default_steps               steps of a run given no count
192  u64×2  eval_instr_offset, _count
208  u64    source_model_hash           ContentHash64 of the source .smf; 0 = unbound
216  u64    plan_hash                   the seal (PlanSelfHash, this field zero)
224  u32    lr_schedule                 0 constant, 1 cosine with warm-up (else refused)
228  u32    gemm_tile_n            v11  CPU GEMM N tile (0 = default)
232  u64    warmup_steps
240  f32    min_lr_factor               the cosine floor, in [0, 1]
244  f32    clip_norm                   finite, ≥ 0; informational (clipping is in the stream)
248  u32    input_kind             v7   0 f32 feature rows, 1 i32 token ids
252  u32    grad_accum_steps       v9   micro-batches per step (0, 1 = none; ≤ 65,536)
256  u64    seq_len                v7   rows per sequence
264  u64    step_instr_offset      v9   the step program
272  u64    step_instr_count       v9
280  u64    tokenizer_hash         v22  the SMF tokenizer section's hash; 0 = unbound
288  u64    corpus_hash            v22  the canonical corpus compiled over
296  u64    split_seed             v22  the held-out split's seed
304  u64    val_split_hash         v22  hash of the sorted held-out record indices
312  u32    val_frac_bits          v22  the held-out fraction, f32 bits
316  u32    data_flags             v22  bit 0 masked loss, 1 corpus pinned, 2 split,
                                        3 metadata section (v23)
```

Notice the "zeroed field" trick in `plan_hash`: a file cannot contain its own hash (writing the digest would change it), so the digest is computed with that field at zero, then patched in; the loader replays the convention. The load contract then proves the header ([runtime.md](runtime.md)). Rules a decoder should know:

- Every section lies in the file. The compiler writes an initial image of `persistent_size` bytes; the loader requires that it lie in the plan and be no larger than the persistent segment (the rest of the arena starts zeroed), and that the two slots the feeder stages, input and labels, lie above that segment: no byte of the plan or of a checkpoint stands in a staged slot.
- The input, label and loss slots are pairwise disjoint; a token plan's input slot holds one id per batch row (`input_floats = batch`), a class-label slot one i32 per row (`label_bytes = 4·batch`).
- A step program exists exactly when `grad_accum_steps > 1`, which is at most `kMaxGradAccumSteps` (`plan grad_accum_steps N exceeds the bound of 65536`): a step runs the train program that many times, and a stop is polled only between steps. The recipe's `grad_accum` holds the same maximum.
- The tile words are the compiler's choice, from the offline tuner's host-keyed table (`tool/autotune.py`) or `--gemm-tiles`; they change throughput, never bits.
- An unknown data flag, a split fraction not finite in (0, 1), split fields without the split flag, or a pin without a hash are refused. A pinned plan runs only on its corpus, a split plan only on the corpus less its held-out records, and a masked plan and a masked corpus only together.

Why do hyperparameters live in the *header* while clipping lives in the *stream*? A learning rate is a number the runtime consults; clipping changes which instructions exist ([compiler.md](compiler.md)).

### Tensor references

An operand is a 64-bit word: bit 63 selects the read-only **rodata**, bit 62 alone the read-only **source model** file, neither the mutable **arena**; the bits below are a byte offset, and all ones is the null reference (`kNullRef`). Flat address spaces and an offset — the entire memory model, and why the validator proves write-safety with a bit test. A source ref is an absolute SMF data offset, as the emit table's are: a read only, never a destination or a header I/O slot, admitted in the eval program from v17 (a narrow-base plan scores the f32 weights it ships) and in every program from v21 (`--adapter-only`: the frozen weights stay in the model file). The engine binds the file at run time (`BindSourceModel`), checked against `source_model_hash` and every extent the programs read.

### Instructions

Every instruction is exactly 64 bytes — one cache line:

```
u16 opcode | u16 flags | u32 imm | u64 in[4] | u64 out[3]
```

`in[]` holds tensor refs, `out[]` dimensions (a GEMM's M, N, K) and further refs. `seeml-seeu-dump --instrs` prints a plan's streams with the 61 opcodes' names ([usage.md](usage.md)):

```
 0 nop                      1 gemm.nn                  2 gemm.nt
 3 gemm.tn                  4 gemm.acc_nn              5 add.ew
 6 add.bias                 7 relu.fwd                 8 relu.bwd
 9 scale                   10 reduce.rows             11 softmax_xent.fwd
12 softmax_xent.bwd        13 mse.fwd                 14 mse.bwd
15 kl_distill.fwd          16 kl_distill.bwd          17 sgd.step
18 adamw.step              19 fill                    20 copy
21 mul.ew                  22 gelu.fwd                23 gelu.bwd
24 silu.fwd                25 silu.bwd                26 layer_norm.fwd
27 layer_norm.bwd          28 clip.norm               29 gemm.nn.q8
30 gemm.nt.q8              31 rms_norm.fwd            32 rms_norm.bwd
33 rope.fwd                34 rope.bwd                35 attn.fwd
36 attn.dp                 37 attn.dv                 38 softmax_rows.bwd
39 attn.dq                 40 attn.dk                 41 embed.fwd
42 accumulate              43 gemm.nn.bf16            44 gemm.nt.bf16
45 rope.table              46 fused.map               47 attn.fwd.tiled
48 attn.dq.tiled           49 attn.dk.tiled           50 attn.dv.tiled
51 softmax_xent_masked.fwd 52 softmax_xent_masked.bwd 53 sqnorm.accum
54 clip.global             55 segment.starts          56 attn.fwd.seg
57 attn.fwd.tiled.seg      58 adamw8.step             59 ctx_kl.fwd
60 ctx_kl.bwd
```

`source/plan/instruction.h` lists each opcode's operands. The encodings a decoder cannot guess:

- **Packed words** hold two 32-bit fields high-first — `B<<32|S` (sequences × positions), `H<<32|d` (heads × head width), `N<<32|D` — or, in the tiled backward and the masked forwards, four 16-bit fields, `B<<48|S<<32|H<<16|d`.
- **Float immediates** ride as f32 bits in an operand's low word, high word zero: `kGemmAccNN`'s alpha (`in[3]`), `kScale`'s (`in[2]`) and `kFill`'s value (`in[1]`) must be finite; the clip threshold of `kClipNorm` (`in[1]`), `kClipGlobal` (`in[2]`) and the optimizer steps (`out[1]`, v12; 0 = none) and a per-tensor int8 scale (`in[3]` of 29, 30) finite and positive. The KL temperature word holds T (low half, in [1e-3, 1e3]) and, from v8, the loss scale T² (high half; 0 means 1.0).
- **`imm`** is zero except on `kLayerNormFwd` / `kRmsNormFwd` from v16, the epsilon (0 = 1e-5; else finite, positive), and on `kGemmNN` / `kGemmNT` / `kGemmTN` from v19, an alpha: `C = alpha·A@B [+ D]` (0 = 1.0; else finite, nonzero, never beside `kFlagRelaxed`). On the CPU a v19 program computes the bits of the v18 program it replaced for every alpha; on Metal, for a power-of-two alpha, and otherwise equal to rounding.
- **`kFusedMap`** (46) runs up to four elementwise stages as one instruction, bit-identical to the sequence it replaces: `in[0]` x, `in[1..2]` the binary stages' tensors, `in[3]` out; `out[0]` count; `out[1]` a stage byte each, first lowest, zero-terminated — kind in the low nibble (0 end, 1 add, 2 mul, 3 scale, 4 relu, 5 gelu, 6 silu), bits 4–5 the operand slot or immediate index, bit 7 set when the running value is the right operand; `out[2]` two f32 immediates, `imm0 | imm1<<32`. The validator proves the program: known kinds, zero-terminated, every named slot present and every unnamed one absent, finite immediates.
- **Tiled attention** (47–50) keeps, instead of the cached family's `[B·H·S, S]` probability cache, a **stats row** of four floats per query row (`kAttnStatsWidth`): score max, inverse softmax denominator, the softmax-backward rowsum delta (written by dQ, read by dK, so dQ runs first), and from v26 the row's document start (0 unmasked; read clamped into `[0, i]`, NaN as 0). The forward takes q, k, v, o in `in[0..3]`, the stats row in `out[0]`, `B<<32|S` and `H<<32|d` in `out[1..2]`; a backward takes q, k, v, dO in `in[0..3]` and the stats row, its result and the 16-bit geometry in `out[0..2]`. Both families compute the same bits.
- **The segment mask** (`--segment-mask`) keeps a position from attending across the documents of a packed window. `kSegmentStarts` (55) reads i32 tokens (`in[0]`) and writes an i32 start per position (`in[1]`): one past the last occurrence before it of the separator id in `out[1]`, else 0; `out[0]` = `B<<32|S`. `kAttnFwdSeg` (56) is `kAttnFwd` with the geometry packed into `out[1]` and the starts in `out[2]`; keys before a row's start enter the probability cache as exact zeros, so the cached backward needs nothing more. `kAttnFwdTiledSeg` (57) is the tiled forward in that layout, leaving each row's start in its stats row. A starts operand must be a `kSegmentStarts` result of the same program, unwritten since.
- **The global clip** (`--clip-mode global`). `kSqNormAccum` (53) adds the squared norm of `in[0]` into a one-float slot (`in[1]`); `kClipGlobal` (54) scales `in[0]` by `min(1, max/√acc)`, threshold in `in[2]`. Every accumulation precedes the first scaling, so every gradient sees one factor, and the slot is zeroed after the steps. A non-finite norm refuses the step.
- **`kAdamW8Step`** (58): p, g (f32), the m codes (int8) and v codes (uint8) in `in[0..3]`, each `[count]`; `out[0]` count, `out[1]` the fused clip, `out[2]` the scales.
- **Context distillation** (`--loss ctx-kl`, v28). `kCtxKlFwd` (59) takes the logits `[N, C]`, the **soft block**, the loss slot and a probability buffer `[N, C]` in `in[0..3]`; `kCtxKlBwd` (60) takes those probabilities, the soft block, the seed and the logit gradient. Both carry `out[0]` = `N<<32|C`, `out[1]` = the loss scale's f32 bits (high half) over the temperature's (low half), and `out[2]` = k. Unlike the dense KL's word, the scale is always written out: a zero, non-finite or non-positive high half is refused, as is a temperature outside [1e-3, 1e3] or a k outside [1, min(256, C)]. The soft block is the plan's label slot under `label_kind` 3 — a structure of arrays over the batch's N rows, `i32 labels[N] | i32 ids[N·k] | f32 probs[N·k] | f32 rest[N]`, `label_bytes = N·(8 + 8k)` — which only the feeder writes (an instruction that names it as an output is refused, like every staged slot), from a corpus it has already held to the rules above; the kernels index logits by those ids without a second check.

The `flags` word (v5) is zero on every opcode not listed, and an unknown bit is refused:

```
bit  meaning                                               opcodes          from
0    bias epilogue, C = A@B + bias; bias ref in in[3]      1, 43            v5
1-2  activation epilogue: 0 none, 1 ReLU, 2 GELU, 3 SiLU   1, 29, 43        v5
3    kFlagGemmAddend, C = D + A@B; D's [M, N] ref in       1-3              v14
     in[3]; excludes the epilogue
4    kFlagQ8ColScale: in[3] is a rodata ref to one f32     29, 30           v17
     scale per output column
5    kFlagRelaxed; train and step programs only            1, 2, 29, 30,    v18
                                                           43, 44
                                                           47-50            v20
                                                           57               v26
```

Epilogues and the addend change memory traffic, never bits. A `--quantize-base` weight is symmetric int8 rodata, its `M` f32 column scales (v17) following the levels of `W [K, M]` — earlier, one per-tensor scale, max|w|/127. A `--bf16-base` weight is bfloat16 rodata, widened exactly in the kernel.

### 8-bit AdamW moments (v27)

`--moments int8` stores AdamW's moments in 8 bits each. A **block** is 256 consecutive values of one tensor (`kMomentBlock`; the last one short); the scales operand is f32 `[2 · blocks]`, every block's m absmax, then every block's v max. Per block the step dequantizes, runs `kAdamWStep`'s f32 expression (the parameter moves by this step's unquantized m and v) and requantizes: 2 B a value plus 8 B a block, against 8 B a value in f32 (3.94× fewer). SEKP is unchanged.

**The codes** (`MomentCodeM` / `MomentCodeV`, `MomentValueM` / `MomentValueV` in `source/plan/instruction.h`) are logarithmic, eight levels an octave below the block's scale S: level n is `S · L[n mod 8] · 2^−⌊n/8⌋`, with `L[r] = 2^(−r/8)` as f32 bit patterns. **m** is sign and magnitude in an int8: 0 is exactly 0, ±q (q in 1…127) is level `127 − q`, 15.75 octaves deep; −128 is never written. **v** is a uint8: 0 is exactly 0, q ≥ 1 is level `255 − q`, 31.75 octaves deep. A block whose scale is below `2^−80` is stored as zeros, scale 0, so no 0 / 0 occurs and every dequantized value is a normal float.

**The rounding is unbiased.** Let lo ≤ x ≤ hi bracket a new moment's magnitude x: x's nearest level (from the ratio's exponent field and a threshold table, `2^(1 − (r + ½)/8)`) and its neighbour on x's side, or 0 and the lowest level for an m below it. The code is hi's when `MomentDither < uint32(((x − lo) / (hi − lo)) · 2^24)`, else lo's, so the dequantized value's expectation is x. An x equal to a level keeps it; an x at or above S is level 0; and, the one deliberate bias, a nonzero v below the lowest level takes that level, never 0 (or the element would step by `m / eps`). Why not round to nearest? A moment moves less than a level a step — β₂ moves v by 0.1 %, a level is 9 % — so a rounded code returns to where it was and v never decays. And a linear m would leave an element a thousandth of its block's absmax between codes 0 and 1, all dither noise.

**The dither** is a stateless hash. With `Mix(x)` the bijection `x ^= x >> 16; x *= 0x7FEB352D; x ^= x >> 15; x *= 0x846CA68B; x ^= x >> 16` (mod 2³²); s the optimizer step and o the `in[2]` word, each folded to 32 bits as low xor high; c `0x9E3779B9` for m, `0x85EBCA6B` for v; i the element's index mod 2³²:

```
key          = Mix(Mix(o ^ c) + s)
MomentDither = Mix(key + i) >> 8          (24 bits)
```

The step s is the engine's 1-based optimizer step, the one bias correction reads, restored from the checkpoint, so a resumed run, any worker count and any chunking draw the same bits. With compares, single IEEE operations and 32-bit integers — no transcendental function — the CPU, Metal and the Python oracle (`tool/frontier_exec.py`) give the same f32 moment the same code (two backends' moments can differ in the last bit, where one contracts the blend's multiply-add, and their codes then by a level).

A non-finite new moment, or a stored scale that is not finite and non-negative, refuses the step before anything is written (`optimizer moments are not finite …`). The codes and scales lie in the arena's persistent prefix, disjoint from every other operand; the step runs only in the train and step programs; and a plan carrying opcode 58 must carry the metadata section with a `quantized` ledger line counting its 58s.

### The metadata section (v23)

The header's 320 bytes are the last size that moves no section, so v23's additions trail the emit table, at its first 64-aligned byte, inside the padding every plan already ends with — present exactly when `data_flags` bit 3 is set, and covered by the seal.

```
PlanMetadata (64 bytes)
  u32 magic "SEEM"; u32 format (1)
  u64 bytes                      64 + 96 × ledger_count
  u64 recipe_hash                ContentHash64 of the resolved recipe
  u64 export_report_hash         the exporter's report
  u32 export_flags               bit 0 a report was verified, bit 1 the tokenizer-
                                 parity harness ran, bit 2 the logits-parity check ran
  f32 logits_parity_max_delta    finite, ≥ 0; 0 without bit 2
  u64 tokenizer_parity_ids       0 without bit 1
  u32 ledger_count               at most 64
  u32 reserved; u64 reserved     must be 0
LedgerEntry[ledger_count] (96 bytes each)
  char pass[32]; u32 arithmetic (0 exact, 1 reordered, 2 quantized — v27)
  u32 instructions (those carrying the change; 0 if exact); char why[56]
```

The resolved recipe is the request with every decision the compile took written in (attention family, rematerialization, the mask, which weights the eval program reads) and the budgets they consumed dropped, so two requests that resolve to one plan share its hash. With the header's `source_model_hash`, `tokenizer_hash`, `corpus_hash`, `val_split_hash`, `split_seed` and masked-loss flag, these words are the **identity manifest**: every input of the fine-tune, hashed. The **reduction-order ledger** has one line per compiler pass, in order: `exact` (output bit-identical to input), `reordered` (reduction order may change, under the numerics certificate) or `quantized` (state stored in fewer bits by a rule every backend shares, so no certificate measures it). The loader proves the section before a step runs (`PlanMetadataViolation`, `source/plan/metadata.h`):

- in bounds and sized by its ledger; reserved words zero; flags known; export fields only under their flags;
- every text field NUL-padded printable ASCII;
- the `reordered` count equal to the `kFlagRelaxed` instructions of the train and step programs, and the `quantized` count to the opcode-58 instructions.

### The emit table

`EmitEntry[]`, 24 bytes each — `u64 smf_data_offset`, `u64 byte_size`, `u64 arena_offset` — is the bridge back to the model file: each adapter's **delta** (`Δ = (α/r)·A@B`, materialized by the merge program at `arena_offset`) maps to the f32 byte range of its weight in the source `.smf`. Commit applies `W′ = W + Δ` to the file's pristine weights — so a quantized plan never bakes quantization error into the committed model: the int8 copy trains, the original floats get patched.

### Layout, and the versions

Rodata starts on a 16 KiB boundary and the plan is padded to a 16 KiB multiple (`kSeeuRodataAlignment`), so a page-aligned plan — embedded in the binary, or `update_plan.seeu` mapped copy-on-write when too large to embed — lets the Metal backend wrap the frozen weights without a copy. The offsets describe this, so it needs no version; the loader requires only 16-byte alignment.

Each addition below is corruption in a plan older than its version, and a runtime older than a plan refuses it:

```
v4   the readable floor: opcodes 0-30, the eval program, source_model_hash
     as ContentHash64 (v3), the PlanSelfHash seal (v4); v1-v3 are refused
v5   the flags word: fused GEMM epilogues
v6   31-40: RMSNorm, RoPE, cached causal attention and its backward
v7   input_kind, seq_len; 41, the embedding gather over a rodata table
v8   the KL loss scale (zero reads as 1.0)
v9   grad_accum_steps, the step program; 42 (dst += src)
v10  43-44: GEMMs over bf16 rodata
v11  the GEMM tile words
v12  45, the RoPE angle table [S, d/2, 2], built on the device; RoPE's
     table operand in[2]; the optimizer steps' fused clip. Same bits as
     v11 (--no-rope-table, --no-fuse-clip compile the old shapes)
v13  46, the fused elementwise chain
v14  flag bit 3, the GEMM addend
v15  47-50, tiled attention
v16  imm: the normalization epsilon
v17  source refs in the eval program; flag bit 4
v18  flag bit 5 on the six frozen-weight GEMMs
v19  imm: the GEMM alpha
v20  flag bit 5 on 47-50
v21  source refs in every program (an adapter-only plan has no rodata)
v22  the header grows from 280 to 320 bytes, into padding every plan had
     before its first section: the data contract; 51-52, the masked
     cross-entropy (11-12's operands; label -1 = ignored: the mean runs
     over target rows, 0 with none, probabilities written for every row,
     an ignored row's gradient zero), present exactly when the masked-loss
     flag is
v23  the metadata section
v24  53-54, the global-norm clip
v25  55-56, the attention segment mask
v26  57; the stats row's fourth float becomes the row's start
     (kAttnFwdTiled writes 0, so unmasked plans keep their bits)
v27  58 and the quantized ledger line; a plan without 58 is still v26
v28  59-60, the context-distillation KL against a sparse teacher, and
     label_kind 3, the soft block they read; a plan without them is still
     v26 or v27
```

## Checkpoint (`SEKP`, v6)

Training state you can power-cycle through:

```
u32 magic "SEKP"; u32 version = 6      (any other is refused, naming both)
u64 plan_hash        must match the plan's PlanHeader::plan_hash
u64 step             1-indexed AdamW timestep at save
u64 persistent_size  payload length
u64 payload_hash     ContentHash64 of the payload (v3; v2 used serial FNV-1a)
u64 horizon_steps    v4: the LR-schedule horizon of the run that saved it
v5 tail (64 bytes):
  u64 shuffle_origin       the training set's shuffle stream (0 = sequential)
  u64 train_samples        the split: training samples ...
  u64 val_samples          ... and validation samples (0 = no split)
  u64 best_step            the step of the best evaluated state
  u64 best_payload_hash    ContentHash64 of the best payload, when present
  u32 flags                1 val_initial present, 2 accuracy present,
                           4 best payload follows, 8 best_* are live,
                           16 the run binding is live, 32 the windows are live
  u32 val_initial_loss     f32 bits: the SOURCE model's validation loss
  u32 val_initial_accuracy f32 bits
  u32 best_loss            f32 bits
  u32 best_accuracy        f32 bits
  u32 stale_evals          evaluations since the best (patience)
v6 tail (128 bytes):
  u64 corpus_hash          ContentHash64 of the corpus the run trained on
  u64 split_hash           the compiled validation split's hash (0 = none)
  u64 window_count         training losses the windows have seen
  u64 first_window_sum     f64 bits: the first window's running sum
  u32 backend              1 cpu, 2 metal (0 = saved outside any run)
  u32 window               the window length, 1..20 (0 = none)
  u32 last_losses[20]      f32 bits: the last window, a ring by index % window
  u64 header_hash          ContentHash64 of the 240 header bytes, this word 0
payload              the arena's persistent segment (adapters + moments)
best payload         flag 4: the best evaluated segment, same length
```

The payload is a raw copy of the arena's persistent segment — possible only because the compiler put everything resumable (LoRA parameters *and* optimizer moments) contiguously at offset 0. Saving `step` matters more than it looks: AdamW's bias correction depends on t, so resuming at the wrong step would silently distort the next updates. The **horizon** does the same for the schedule: a resume with no step count trains exactly the remainder, at the uninterrupted run's learning rates. The **best payload** is the state the update will commit, so it must survive an interruption too; it is written exactly when it differs from the main payload.

A checkpoint has no key, so nothing in it can be *authenticated*. Instead it trusts nothing that can be checked or recomputed, and binds itself to everything the run depends on:

- **`header_hash`** covers every header byte and, through the payload hashes, the payloads, checked right after the magic and version.
- **Every field is bounded** before use, a refusal naming the field: flags known and consistent (a best payload only with a best state and exactly when `best_step` ≠ `step`; an accuracy only with a score); `step` ≤ `horizon_steps` when a horizon is recorded; flagged losses finite; `best_step` and `stale_evals` ≤ `step` (and the engine holds `stale_evals` ≤ `--patience`); `backend` known; under the windows flag `window` in 1..20 and `window_count` ≤ `step`, without it both zero; and the file exactly as long as the header says.
- **`plan_hash`** refuses the wrong plan (offsets into another arena layout would be garbage), **`persistent_size`** a layout drift, **`payload_hash`** bit rot — before a byte reaches the arena.
- **The run binding** — shuffle stream and split counts — refuses a resume with another `--seed` or `--val-frac`, which would move the boundary and train on the first run's validation rows. Counts are not records, so **`corpus_hash` and `split_hash`** name the corpus and split, and **`backend`** whose bits the stored losses are: another corpus, split or backend is refused by name.
- **The train-loss windows.** Without a validation split the gate compares the mean training loss of the run's first and last windows of steps; carried in every checkpoint, they give a resume the uninterrupted run's verdict. They cannot be re-measured, so the header hash is all that guards them.

**The gate's losses are re-measured, not read.** `val_initial_*` is the source model's score, so a resumed gate still measures the whole update against it. On resume the engine re-scores the source model on the held-out records (the plan's initial image, where LoRA's B is zero) and requires `val_initial_loss` and its accuracy bit for bit; the best state is re-scored from the best payload alike. Bit for bit holds only on the measuring backend — which is why another backend is refused rather than compared at a tolerance: a tolerance is a band a forged number fits in.

**An older checkpoint is refused**, naming both versions: a v3–v5 file cannot carry the bindings, and a resume that silently restarted would overwrite it at its first periodic checkpoint. Run again without `--resume` (or remove the file) to start afresh.

## Durability

Commits, checkpoints and reports go to a sidecar created exclusively under a unique name (`<path>.tmp.<pid>.<n>`), synced, atomically renamed over the destination, then the directory synced; the next write to the path collects a dead writer's sidecar, never a live one's ([runtime.md](runtime.md)). A power cut leaves the old file or the new one, never a torn one.

## To recap

- Four formats, one philosophy: layouts you can bounds-check before trusting, magic numbers so mix-ups die at byte 0, versions so a reader refuses what it cannot prove, hashes so corruption dies at load — and authentication left to the transport.
- SMF is a model designed to be *patched*; SDS is samples at computable offsets; SEEU is the whole training job as data; SEKP is the resumable slice of the arena, bound to its plan, corpus and backend.
