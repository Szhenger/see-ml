# Using SeeML

## The Shape of the Workflow

How do you fine-tune a model on a phone without shipping PyTorch to it? You do the hard part *ahead of time*. SeeML grafts LoRA adapters onto a frozen model, synthesizes the backward pass and the optimizer as a fixed instruction stream bound to a pre-planned arena, and hands the device a zero-dependency VM that executes it. One `.seeu` plan is one complete update: gated, resumable, committed atomically.

The workflow has three steps on two machines:

```
build host:  1. export   PyTorch model  ──▶  model.smf (+ corpus.sds)
             2. compile  model.smf      ──▶  pkg/  (plan + vendored runtime + build.sh)
device:      3. update   model.smf + corpus.sds  ──▶  updated.smf, or no change at all
```

Notice what does *not* travel to the device: PyTorch, Python, this repository. The device receives a folder that builds with any C++23 compiler. [compiler.md](compiler.md) explains the compile, [runtime.md](runtime.md) the device, [formats.md](formats.md) the files, the [glossary](../README.md#glossary) the terms; this document is the reference for every flag, exit code and screen.

## Step 1: Export the Model (build host, PyTorch)

The exporter, `tool/export_model.py`, needs Python 3.9 or later with NumPy, and PyTorch for a PyTorch model (`tool/requirements.txt` states the floors; `pip install -r tool/requirements-pinned.txt` installs the tested stack). It streams the weights straight to disk, so a 500 MB model needs about 500 MB. Nothing on the device touches Python. The quickest start is a demo:

```bash
python3 tool/export_model.py --demo out/
```

This writes `model.smf` (a `Linear(16,32) → ReLU → Linear(32,4)` classifier), `teacher.smf` (a wider sibling, for distillation) and `corpus.sds` (2,048 labeled samples). `--demo-decoder out/` writes a token-native decoder instead, `decoder.smf` and `decoder_corpus.sds`, with NumPy only; pass those names to the later steps. Every demo dimension is a flag, and the defaults reproduce the classic demos byte for byte. For `--demo`: `--width` (32), `--depth` (1 hidden layer), `--samples` (2048), `--seed` (0) and `--corpus-kind class|dense|none` (class; `none` is the unlabeled corpus `--loss kl` wants). For `--demo-decoder`: `--vocab` (50), `--heads` (4), `--seq-len` (8), `--blocks` (2), `--ffn` (2 × width), `--width` (32), `--samples` (192 records), `--seed` (0) and `--rope-base` (the rotary θ, 10000; 500000 for Llama 3, 1000000 for Qwen). A flag that cannot apply to the requested mode is an error (exit 2). `--corpus data.npz out.sds` converts saved NumPy arrays (`records` for a token corpus; `inputs` + optional `labels` for a feature corpus) into an SDS.

**Your own model.** Use the two functions the script exports:

```python
from export_model import export_smf, export_sds
export_smf(sequential_model, "model.smf")   # Linear/ReLU/GELU/SiLU/LayerNorm
export_sds(inputs, labels, "corpus.sds")    # labels: int32 classes, dense f32, or None
```

The exporter accepts an `nn.Sequential` of `Linear`, `ReLU`, `GELU`, `SiLU` and `LayerNorm`; anything else is a loud `ValueError`. It refuses a model the device would compute differently: the device's GELU is the tanh approximation, so PyTorch's default erf `nn.GELU()` is an error that names the fix — `nn.GELU(approximate='tanh')`, or `export_smf(..., gelu_tanh_ok=True)` to accept a drift of up to 4.7e-4 per activation. A `LayerNorm`'s `eps` is written into the file when it is not 1e-5. PyTorch stores a `Linear`'s weight as `[out, in]` and SMF's `MatMul(x, W)` wants `[in, out]`, so the exporter transposes. A distillation corpus has no labels: the teacher provides the targets.

**Token-native decoders.** A decoder that consumes token ids is exported with its frozen embedding table, and its corpus is plain ids:

```python
from export_model import export_token_decoder_smf, export_token_sds
export_token_decoder_smf(embedding, blocks, head, "decoder.smf",
                         seq_len=S, num_heads=H)   # embedding: [V, D] f32
export_token_sds(records, "decoder_corpus.sds")    # records: [N, S+1] i32
```

The writer stamps the lowest SMF version that can carry the model (v4 for a token-native one). Each record is `S + 1` ids: the runtime feeds the first `S` and takes next-token labels from the shifted view. Because `--data-batch` counts *rows* (tokens), it must be a multiple of `seq_len`.

**Importing a Hugging Face decoder.** A local Llama-class checkpoint directory — `llama`, `qwen2` or SmolLM2, with `config.json` and `model.safetensors` or its shard index — becomes a token-native SMF with NumPy alone (`--seq-len` is required):

```bash
huggingface-cli download HuggingFaceTB/SmolLM-135M            # once; any local dir works
python3 tool/export_model.py --hf <model_dir> smollm.smf --seq-len 128 \
  --text-corpus docs.txt docs.sds --hf-parity
```

The walk transposes every Linear, repeats grouped-query k/v heads (the format has no KV heads yet), and permutes q/k features from rotate-half RoPE pairs `(c, c + d/2)` to SeeML's interleaved `(2c, 2c+1)` — exact, since both sides of the dot product are permuted alike. It carries `rope_theta` and `rms_norm_eps` (SMF v6), adds Qwen2's q/k/v biases, and ties `w_head` to the embedding when the checkpoint does. It refuses a non-SwiGLU block, `rope_scaling`, MLP biases, and a `--seq-len` past `max_position_embeddings`. `--allow-eps-drift` is accepted for old scripts and ignored.

**The tokenizer travels with the model (SMF v7).** The import writes `tokenizer.json` into the SMF as a *tokenizer section*, so the compiler and the device turn raw text into this model's ids with no Python. The core implements byte-level BPE with the GPT-2 split pattern (SmolLM, SmolLM2, GPT-2-class checkpoints); a tokenizer that needs anything else — a normalizer, an explicit split regex, byte fallback, a non-BPE model, a stored `truncation` or `padding` — is refused by name (exit 2). Qwen2's is one (its `NFC` normalizer is named first), so a `qwen2` checkpoint imports only with `--no-tokenizer`: the weights alone, for pre-tokenized corpora. Three tier-2 extras are optional. `--text-corpus TEXT OUT_SDS` tokenizes a UTF-8 file into `S + 1`-token records (needs `tokenizers`), always the whole text, stamped with the section's hash (SDS v3) so the plan and the device refuse another tokenizer's ids. `--tokenizer-parity` runs the core's encoder (`build/seeml-tokenize`) and `tokenizers` over `test/fixtures/tokenizer/adversarial.txt` and withdraws the export on the first id that differs. `--hf-parity` compares a NumPy forward with SeeML's semantics against `transformers` (needs torch); a max logit delta above `1e-3 × (1 + max |logits|)` is a wrong conversion, and the export is withdrawn (exit 2). `seeml-tokenize model.smf --info` prints the section's summary, hash and document separator; `seeml-tokenize model.smf text.txt` prints the ids.

**The export is verified, not trusted.** Beside the SMF the import writes `<model>.smf.export.json`: the file's ContentHash64, the section's hash, and the parity checks run. `--hf-parity` is measured on the file itself: the import reads the SMF it wrote back, runs that file's own op list in SeeML's arithmetic, and compares the logits with `transformers`; a difference above 1e-3 × (1 + max |logits|) withdraws the export, and so does a file it cannot run or one that disagrees with the checkpoint's vocabulary or the export's `--seq-len` (the parity takes both from there, not from the file). The compiler holds both hashes to the model it loaded and records the report in the plan (`identity.export_report_hash` in `--report`). A model with a tokenizer section is **refused without its report**, and a report describing other bytes is refused wherever it is found: keep the two files together. The runner writes `<out>.export.json` beside the committed model, so a second fine-tune compiles from it.

## Step 2: Compile the Update Plan (build host)

Here's a full-featured invocation:

```bash
seeml-update-compile \
  --source model.smf --out pkg/ \
  --data-batch 32 --loss xent \
  --lora-rank 8 --lora-alpha 16 \
  --optimizer adamw --lr 1e-3 --clip-norm 1.0 \
  --lr-schedule cosine --warmup 100 --min-lr-factor 0.1 \
  --quantize-base \
  --steps 1000 --report pkg/report.json --build
```

Shapes are compile-time facts in SeeML, so most of what a framework decides at run time is decided here and baked into the plan. Each section explains one idea, then lists its flags, defaults and the plan versions they need. The parser is strict: an unknown, repeated or inapplicable flag, a missing value or trailing garbage is an error, never a silent default.

### Inputs, outputs and diagnostics

| Flag | Default | Meaning |
|---|---|---|
| `--source model.smf`, `--out dir/` | required | the model to update; the package directory |
| `--recipe recipe.json` | | the recipe fields as one JSON object ([below](#one-file-instead-of-forty-flags-the-recipe)) |
| `--teacher t.smf` | | the teacher, for `--loss kl` or `xent+kl` only |
| `--report out.json` | | the machine-readable compile report |
| `--dump-sir out.txt` | | the final SIR, as text |
| `--no-embed` | off | no C-array plan ([below](#what-comes-out)) |
| `--build` | off | run `build.sh`; refused with `--no-embed` or a relaxed plan |
| `--verbose` | off | every screen row and detail table, each pass's note |
| `--peak-gflops G` | unstated | the target's peak: the screens predict a step's time |
| `--gpu-peak-gflops G` | unstated | the target GPU's peak, which a Metal run measures against |
| `--version`, `--help` / `-h` | | print, exit 0 |

### What to train on

Training drives down a **loss**, a measure of how wrong the model is. `xent` (softmax cross-entropy) wants class labels and `mse` (mean squared error) dense targets. `kl` is **distillation**: the model learns to imitate a teacher's output probabilities instead of hard labels, so it needs `--teacher` and an unlabeled corpus; `xent+kl` blends the two. The temperature softens both distributions, and the KL term is scaled by `T²` so the blend weight means the same at every temperature ([runtime.md](runtime.md)).

With a tokenizer section in the model, `--data` hands the compiler the **training data itself**. A `.txt` is one document, sanitized (invalid UTF-8, control characters other than tab / newline / CR, and bidi controls removed and counted; nothing normalized), so a clean file in which no window repeats gives the ids `--text-corpus` writes. A `.jsonl` is one `{"text": ...}` per line, empty and duplicated documents dropped, joined by the **document separator**: the model's EOS, or `<|endoftext|>` when the EOS is the ChatML turn end `<|im_end|>`. A `.sds` is pre-tokenized and used as is. Raw text becomes `<out>/corpus.sds` beside `<out>/corpus_manifest.json` (what was dropped and why), byte-identical windows dropped (`dropped_duplicate_windows`; near-duplicates are not detected). The plan is then **pinned**: the device refuses any other corpus. The compile also refuses token ids past the narrowest table they index — the student's embedding table, the teacher's, or the head's classes.

**The validation set is compiled.** `--val-frac` beside `--data` draws the held-out records at compile time, by a seeded shuffle of the deduplicated records, and writes the seed, the fraction and a hash of the indices into the plan. The device recomputes the split and refuses a corpus that does not yield it, so the gate scores the set the compile chose. For a given `.sds`, the frontend's `held-out twins` row (`data.held_out_twins`) counts held-out records with a twin in training.

**Instruction data.** A `.jsonl` line may be `{"prompt": ..., "response": ...}`, rendered through the ChatML template (`<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n`, the response, `<|im_end|>\n`; the section must name both markers as special tokens) with the response's positions as the loss targets. A record whose response has no ids of its own is dropped (`dropped_degenerate`), as is a window with no target. The plan then carries the **masked cross-entropy**: the mean over targets alone, zero gradient at the prompt; plan and corpus must agree on the mask.

**The segment mask.** A packed window can hold several documents; with the mask, no position attends to another document, in training and evaluation, on both backends and attention families. `auto` masks when some window of the `--data` corpus holds a separator before its last input position, and otherwise compiles the unmasked plan, saying why; with no `--data` it never masks. The decision is the compile's alone: the corpus the device later feeds cannot change it, and a `.sds` packed elsewhere with the turn end as joiner holds no separator, so it is never split falsely. A model whose EOS is `<|im_end|>` with no `<|endoftext|>` in its vocabulary is never masked — a turn end and a document end are one id there, and masking would hide each response from its prompt — so `on` is refused. The analysis screen's `segment mask` row gives the decision; [benchmarks.md](benchmarks.md) the measurement behind the default.

**Context distillation.** `ctx-kl` trains the model to answer *without* a context as it answers *with* it — a system prompt, a manual, a page of facts — so that what the context did moves into the adapter and the window is free again ([compiler.md](compiler.md) has the objective). The teacher is the same model reading each record behind the context, and it runs once, on the build host, before the compile:

```bash
python3 tool/distill_corpus.py --teacher MODEL_DIR --context context.txt \
    --text corpus.txt --seq-len 128 --out soft.sds --k 32 --device mps
seeml-update-compile --source model.smf --out pkg/ \
    --loss ctx-kl --data soft.sds --val-frac 0.1 --data-batch 512 --build
pkg/model_update --model model.smf --data soft.sds --out tuned.smf
```

The first command writes `soft.sds`, an SDS v4 corpus: the records, and for every position the teacher's `k` most probable next tokens, their probabilities and the mass it left on all the others ([formats.md](formats.md)). `--text` cuts the file into the records `export_model.py --text-corpus` would write; `--sds` takes a token corpus that already exists, so the student can train on exactly the records of an earlier run (`--help` defines each option). `soft.sds.distill.json` beside it records what made the corpus and what the teacher left out ([tool/README.md](../tool/README.md)). A mean rest mass of 0.27 at k = 32 (SmolLM-135M on technical prose) means a quarter of the teacher's probability is known to the student only as a total; a larger `--k` names more of it, at 8 bytes a position per token. Size the corpus to the machine that will read it: the teacher pass writes as it goes, but the compiler and the runner each hold a corpus in memory — `8k + 4` bytes a position beside the tokens ([formats.md](formats.md)), 33.8 kB a record at 128 positions and k = 32, so 34 GB for a million records.

The compile takes `k` and the temperature from the corpus, so there is nothing to keep in step by hand, and pins the plan to it: the device refuses any other corpus. `--teacher` is refused (the teacher already ran), and so is a corpus with a loss mask or without a teacher. The loss the runner prints and the gate weighs is the divergence itself, in nats per position: 0 means the student, without the context, puts the teacher's probability on each of the teacher's k tokens and the teacher's total on the rest. `xent+ctx-kl` adds the next-token cross-entropy on the same records, `(1 − w)·xent + w·ctx-kl`. Every temperature the teacher pass takes trains, cold ones included; what a temperature asks of the student, what to hold fixed when comparing two, and where the printed loss — and so the gate — stops meaning much are in [compiler.md](compiler.md).

**The mixed objective, without its cost.** `xent+ctx-kl` runs both loss pairs and adds their gradients: about 5 % on SmolLM-135M's Metal step (2026-12-14, from two clean timings: an indication), where `ctx-kl` alone is within 1.3 % of the cross-entropy step. At temperature 1 the same training signal can be stored instead of computed: `distill_corpus.py --distill-weight W` mixes each position's next token into the teacher before the top-k cut — the stored target is `W·teacher + (1 − W)·onehot(next token)` — and plain `--loss ctx-kl` on that corpus descends the gradient of `(1 − W)·xent + W·ctx-kl` at the `ctx-kl` step's cost. Two things differ, neither in the gradient's form: the loss printed is the divergence from the mixed target (the composite's value less a constant of the corpus), and where the next token was not among the teacher's k it takes the k-th place — for any `W` up to `k / (k + 1)`; above that (0.97 at k = 32) its share can fall short of the teacher's k-th, and it counts in the rest.

**The teacher saw the whole window, so the student does.** A corpus's teacher attended across the documents of a packed window; a student compiled with the segment mask could not see what its targets were conditioned on. Under `ctx-kl` and `xent+ctx-kl`, `--segment-mask auto` therefore compiles the unmasked plan and says why, and `on` is refused.

| Flag | Default | Meaning |
|---|---|---|
| `--data-batch N` | 32 | rows per compiled batch (tokens, for a token model) |
| `--loss xent\|mse\|kl\|xent+kl\|ctx-kl\|xent+ctx-kl` | `xent` | the objective |
| `--distill-weight W` | 0.5 | the KL term's weight in [0, 1]; `xent+kl` and `xent+ctx-kl` only |
| `--temperature T` | 2.0 | in [1e-3, 1e3]; `kl` or `xent+kl`. Under `ctx-kl` the corpus names it, and the flag may only repeat it |
| `--data corpus.txt\|.jsonl\|.sds` | any corpus of the plan's geometry | the training data, pinned (plan v22) |
| `--val-frac F` | none | the compiled held-out fraction in (0, 1); needs `--data` |
| `--split-seed S` | 0 | the split's seed; needs `--val-frac` |
| `--masked-loss` | off | the masked objective, for a masked corpus fed later; implied by a masked `--data` |
| `--segment-mask auto\|off\|on` | `auto` | the segment mask (plan v25; v26 under tiled attention); `on` refuses a model with no EOS |

### What to adapt

LoRA trains a small correction beside each frozen weight instead of the weight itself: `r·(K+M)` parameters per adapted matmul instead of `K·M` ([compiler.md](compiler.md) does the math). The **rank** `r` sets its capacity, and `α` with the scaling rule sets what multiplies each delta: LoRA's own `α/r`, or the rank-stabilized `α/√r` ([benchmarks.md](benchmarks.md) compares them). The analysis screen's `adapter scale` row states the number and the rule.

Every eligible frozen matmul is adapted unless `--targets` narrows the set by substring. Each substring must match a weight LoRA can adapt, or the compile fails and says why. A weight read any other way — above all an LM head tied to the embedding table — cannot take `W + Δ` without changing that other site, so `--targets emb` on a tied model is an error, not a silently unmet filter.

| Flag | Default | Meaning |
|---|---|---|
| `--lora-rank R` | 8 | the adapter rank, in [1, 4096] |
| `--lora-alpha A` | 16 | the scale's numerator, in (0, 1e6]; under AdamW it also sets B's effective learning rate against A's: λ times alpha behaves as the LoRA+ ratio λ, with no clip and away from epsilon (checked on a PyTorch toy; docs/ledger/lora-dynamics-2026-12-18) |
| `--lora-scaling alpha_over_r\|alpha_over_sqrt_r` | `alpha_over_r` | `α/r` or `α/√r` |
| `--lora-seed S` | 42 | seed of the adapters' initial values |
| `--lora-streams sum\|independent` | `sum` | how each adapter's start values are keyed. `sum` is seed + adapter index, every earlier plan's rule: seed S + 1 then starts from seed S's matrices moved one site along, so consecutive seeds are not independent starts. `independent` gives each (seed, adapter) pair its own stream |
| `--targets substr,...` | every eligible weight | adapt only weights whose names contain a substring |

### How to optimize

The **optimizer** turns gradients into steps, the **learning rate** sets their size, **weight decay** pulls parameters toward zero, and **clipping** caps a gradient's norm so one bad batch cannot throw the run. The **schedule** varies the rate: cosine warms up linearly, then glides to a floor ([runtime.md](runtime.md)), over **the steps the run actually trains** — `model_update --steps 200` on a plan compiled with `--steps 1000` reaches the floor at step 200. A floor of 0 needs `--allow-zero-lr`. The defaults were measured on SmolLM-135M ([benchmarks.md](benchmarks.md)); `--lr 1e-3 --lr-schedule const` compiles the older recipe. A run that does not outlast the warmup is refused (`model_update --steps 10` on the default 1,000-step plan, whose warmup is 50): compile with the run's own `--steps`, or `--warmup 0`.

**Gradient accumulation** trades time for memory: the plan sums `G` micro-batch gradients per optimizer step, so the effective batch is `data-batch × G` while activation memory stays one micro-batch's; a stop is honored only between optimizer steps, so `G` is bounded. **8-bit moments** keep AdamW's moments block-wise in 8 bits (3.94× fewer bytes), rounded without bias by a dither hashed from the step and the element, so runs stay bit-identical across thread counts and checkpoints ([formats.md](formats.md)). That changes the arithmetic, so it is never a default, and on a LoRA plan the saving is small.

| Flag | Default | Meaning |
|---|---|---|
| `--optimizer adamw\|sgd` | `adamw` | the update rule (β₁ 0.9, β₂ 0.999, ε 1e-8) |
| `--lr LR` | 2e-3 | the peak learning rate, in (0, 10] |
| `--weight-decay WD` | 0.01 | decoupled weight decay, in [0, 10] |
| `--clip-norm C` | 0 (off) | the gradient-norm clip threshold |
| `--clip-mode per_tensor\|global` | `per_tensor` | each tensor's norm, or one norm over all (`global`: plan v24, needs `--clip-norm` > 0) |
| `--moments f32\|int8` | `f32` | AdamW's moment storage (`int8`: plan v27, `adamw` only; the `8-bit moments` and `step-0 moments` rows and the ledger's `quantized` line show it) |
| `--lr-schedule cosine\|const` | `cosine` | the learning-rate schedule |
| `--warmup N` | 5 % of `--steps` | warmup steps, shorter than `--steps`; cosine only |
| `--min-lr-factor F` | 0.1 | the cosine floor, a fraction of `--lr`; cosine only |
| `--allow-zero-lr` | off | admit a floor of exactly 0 |
| `--steps N` | 1000 | the step budget baked into the plan, in [1, 2⁴⁰] (the device may override it) |
| `--grad-accum G` | 1 | micro-batches per optimizer step, in [1, 65536] (plan v9) |

### How big

A training step holds the frozen weights, the adapters with their optimizer state, and the **activations** the backward pass reads, held across the whole forward — the bulk of a decoder's arena. Beyond gradient accumulation there are three levers.

*Narrow the weights.* `--quantize-base` stores eligible frozen weights as int8 (4× smaller, one scale per output column); `--bf16-base` as bfloat16 (2× smaller, float32's exponent range — gentler on outlier-heavy weights). Both are widened to f32 inside the GEMM; teacher weights stay f32. The commit patches the *original file's* floats, so storage rounding never reaches the committed model, and by default the gate scores that model too. `--adapter-only` goes further: the plan carries no frozen weights and reads them from the model file it is bound to by hash.

*Recompute instead of keeping.* **Rematerialization** recomputes cheap forward values — norm outputs, `silu(gate)`, the SwiGLU product, folded elementwise chains, never a GEMM or attention output — in the backward: the same bits in a smaller arena, for a longer train program.

*Tile the attention.* The cached family keeps a `[B·H·S, S]` probability cache from forward to backward; the tiled family keeps four floats per query row and recomputes the rest, at a compute cost ([benchmarks.md](benchmarks.md)), with identical bits.

The `auto` decisions never consult the compiling host's memory, so identical inputs give identical plans on every host. Without `--memory-budget-mib`, `auto` rematerialization stays off, and `auto` attention tiles only when every layer's caches, the teacher's included, exceed the cache budget. The memory gate still refuses a compile the host cannot run, and says when `--attention tiled` would fit. The report records each decision: `remat: {policy, applied, recomputed_values, bytes_saved}`, `effective_batch`, `step_instructions`, `validation_scores`, and the arena's `persistent_bytes`, `io_bytes` and `transient_bytes`.

| Flag | Default | Meaning |
|---|---|---|
| `--quantize-base` | off | int8 frozen weights; exclusive with `--bf16-base` |
| `--bf16-base` | off | bfloat16 frozen weights |
| `--validation-scores shipped\|plan` | `shipped` for a narrow base from a file | what a narrow-base eval program reads (plan v17): the shipped f32 file, or the plan's copies (for a device that cannot hold both). An f32-base plan reports `plan`: the same weights |
| `--adapter-only` | off | frozen weights read from the model file by every program (plan v21); needs an f32 base, exact arithmetic, a model from a file, no teacher, and not `--validation-scores plan` |
| `--remat auto\|off\|on` | `auto` | rematerialize: `auto` when arena + plan would exceed the budget, `on` always |
| `--attention auto\|cached\|tiled` | `auto` | the attention family (tiled: plan v15) |
| `--attention-cache-budget-mib N` | 256 | the cache budget `auto` tiles above; `--attention auto` only |
| `--memory-budget-mib N` | none (the gate uses this host's memory) | the budget plan-changing decisions weigh (`UpdateConfig::memory_budget_bytes` in C++) |

### How precise

By default every kernel is exact, and each backend reproduces its own bits. `--precision certified-bf16` (plan v18) is a *permission*: it marks the frozen-weight GEMMs of training as *relaxed*, so a backend may run them on a faster kernel. On Metal that is the tensor-op family, which rounds the activation to bfloat16 once at the GEMM input. On an Apple host's CPU it is Accelerate's SGEMM, in f32 with a different summation order, for an f32 or int8 weight; a bf16 base stays on the portable kernels, and `SEEML_NO_ACCELERATE=1` at build time keeps them for every base. A tiled-attention plan relaxes its training attention too (plan v20, Metal only). Adapter GEMMs, norms, losses and the optimizer stay exact, and the eval program scores in exact arithmetic.

A relaxed kernel is bitwise run-to-run on its device, but its bits are not the reference's. So: *no certificate, no relaxed plan*. `tool/certify_numerics.py certify pkg/ --corpus corpus.sds [--source model.smf]` trains the plan both ways on its own operands and grants or refuses against tolerances it records (by default 2⁻⁷ for the relaxed GEMM, 1e-5 for tiled attention, 1e-3 for the loss, which a toy run loosens with `--max-loss-deviation`; ceilings in [tool/README.md](../tool/README.md)). `tool/pack_update.py` re-derives the verdict from the evidence and refuses to package without a grant. `--scope cpu` certifies the CPU route alone: it models Accelerate's SGEMM, which rounds no input, so a plan Metal's bf16 rounding cannot certify may still certify here (SmolLM-135M's f32-base plan: 3.95e-5 against 2⁻⁷ over 20 steps, where the all-backend model read 8.15e-3), and the runner then runs it exact on Metal. The compiler refuses `--build` for a relaxed plan, and the emitted `build.sh` will not compile without `numerics_certificate.attest`, the line `certify` and the packer write beside a granted certificate — the plan's SHA-256, its seal and the certificate file's SHA-256, recomputed and compared whole (ship both files if the package builds on the device). The build compiles the certified seal into `model_update`, which refuses any other relaxed plan at load (exit 1), so a recompile needs a new certificate. Neither file is keyed: they guard against accident, not forgery ([formats.md](formats.md)).

| Flag | Default | Meaning |
|---|---|---|
| `--precision f32\|certified-bf16` | `f32` | the frozen-weight products' arithmetic; the report's `precision`, `relaxed_gemms` and `relaxed_attention` count it, and `seeml-seeu-dump` shows `relaxed` |

### How it's optimized

Fusion passes remove memory traffic without changing a bit: a fused instruction applies the same per-element expressions as the ones it replaces. Each has a switch that turns it off for a bit-for-bit comparison — useful when diffing `seeml-seeu-dump` output across compiler versions or isolating a kernel. The LoRA scale costs no instruction: it is the rank-r GEMMs' own alpha (plan v19). `--report` lists every pass under `"passes"`, with its op count and wall time.

| Flag | Default | Meaning |
|---|---|---|
| `--no-fuse-epilogue` | fused | frozen `X@W → +bias → activation` chains (only those no backward reads are fused) as separate instructions |
| `--no-fuse-elementwise` | fused | elementwise chains apart, not one `kFusedMap` (plan v13) |
| `--no-fuse-addend` | fused | each LoRA site's activation-sized sums as separate adds (plan v14) |
| `--no-rope-table` | table | RoPE angles recomputed in every rotation (plan v12) |
| `--no-fuse-clip` | fused | a standalone clip, not folded into the optimizer step, which refuses a non-finite gradient norm (plan v12) |

### How fast

The CPU GEMM's tile geometry is a throughput knob only, never a bit, and it travels in the plan (v11). By default it is the runtime's own; `tool/autotune.py` measures a host into a table keyed on its identity. A table with no entry for the host is a note and the defaults; one that does not parse, or names tiles the kernels reject, is an error — unless `--gemm-tiles` is given, which wins and leaves the table unread.

| Flag | Default | Meaning |
|---|---|---|
| `--kernel-policy table.json` | the runtime's tiles | look this host up in the tuner's table |
| `--target-host KEY` | this host | look up another host; needs `--kernel-policy` |
| `--gemm-tiles K,N` | | the tiles outright (K a multiple of 4) |

### One file instead of forty flags: the recipe

Every flag that configures the fine-tune — not the paths, diagnostics, pass switches or kernel policy — is a *recipe field*, and `--recipe recipe.json` supplies them as one flat JSON object:

```json
{"loss": "xent", "lora_rank": 8, "lora_alpha": 16, "targets": ["wq", "wv"],
 "lr": 1e-4, "lr_schedule": "cosine", "warmup": 100, "steps": 2000,
 "quantize_base": true, "clip_norm": 1.0}
```

A field is its flag without the dashes (`--lora-rank` ↔ `lora_rank`), and a flag overrides the field it names. A boolean flag has a `--no-` form, so `--no-quantize-base` clears what a file set; both at once is refused. A recipe file compiles the same plan, byte for byte, as the flags that say the same thing. Every value is held to a published bound and the fields to each other, and a refusal names the flag, the field and the bound: `--lora-rank (recipe field lora_rank) must be an integer in [1, 4096], got '5000'`. The resolved recipe, defaults included, hashes to `recipe_hash` in `--report`; the schema is the `recipe` block of `tool/seeml/abi.json`.

### What comes out

The emitted `pkg/` is **self-contained**: the plan (`update_plan.seeu`), the same plan embedded as a C array, a generated driver `main`, the vendored runtime sources and a `build.sh`. On any machine, `sh pkg/build.sh` builds the `model_update` binary with nothing but a C++23 compiler; set `CXX` to cross-compile. Archive the `--report` with each release.

**Big plans: embed with `.incbin` instead.** The C array costs about 4 characters of C++ per plan byte — fine at kilobytes, but a 135M-parameter plan becomes a ~950 MB translation unit and a 16-minute `--build`. Past a few tens of megabytes, pass `--no-embed` and let the packer splice the `.seeu` in through an assembly stub:

```bash
seeml-update-compile --source model.smf --out pkg/ ... --no-embed
python3 tool/pack_update.py pkg/ --build          # writes update_plan_embedded.S, runs build.sh
```

The package stays dependency-free C++, the `.seeu` untouched, the bits the same. The embedded plan is page-aligned (`--page-align`, default 16 KiB) and, on Apple, writable, so the Metal backend uses its pages without a copy. A hand-edited `build.sh` is refused rather than guessed at.

**Very big plans: the plan stays beside the binary.** On macOS arm64 an embedded plan stops working near 1.8 GB: the linker fails, or the image runs past where dyld maps the shared cache. So from **1 GiB** (`pack_update.EMBED_LIMIT`) the packer writes no stub, and `model_update` maps `update_plan.seeu` **beside itself** — found through the OS, never the working directory — copy-on-write, validated exactly as an embedded plan; a missing file is exit 1. Ship the two files together. The f32 Qwen2.5-0.5B plan (2,724,184,064 bytes) packs this way, builds in 11 s and trains and commits on the CPU. `pack_update.py --no-embed` forces this mode, `--embed` forces the stub, and the pack report (schema 2) records `mode`, `mode_forced` and `embed_limit`.

Curious what was generated? Disassemble any plan:

```bash
seeml-seeu-dump pkg/update_plan.seeu            # header, integrity check, emit table
seeml-seeu-dump pkg/update_plan.seeu --instrs   # every program's instruction stream
```

Reading a training loop as straight-line opcodes shows what the compiler did — and whether, say, your clip instructions exist.

### Exit codes of the build-host tools

Compilation is your first line of defense: an infeasible memory footprint, a shape mismatch, a loss that cannot see any trainable parameter all fail *here*, with a one-line `"<unit>: <message>"` diagnostic. `seeml-update-compile`, `seeml-seeu-dump`, `seeml-plan-probe`, `seeml-tokenize`, `seeml-abi` and `seeml-bench` share one table, so a script can tell a wrong invocation from a wrong input (`test/tool/cli_exit_codes_test.py` pins it):

| Code | Meaning |
|---|---|
| `0` | the work was done (for `seeml-seeu-dump`: printed *and* the seal verifies) |
| `1` | the work failed: an unreadable or malformed input (model, recipe file, kernel-policy table, plan), a compile refusal, a failed write or build |
| `2` | a bad command line, refused before any model or plan is read: an unknown or repeated flag, a stray argument, a missing or out-of-bounds value, contradictory flags |

A recipe field out of bounds is `2` whether a flag or the file set it. Some contradictions surface only after the model is read, as `1` — for example `--min-lr-factor 0` without `--allow-zero-lr`, a distillation loss without `--teacher`, `--adapter-only` with a narrow base, `--precision certified-bf16`, a teacher or `--validation-scores plan`, and `--masked-loss` with a loss other than `xent`. `--help` exits `0` from any slot that is not another flag's value; `--out -h` is `--out` without a value (`2`). `seeml-bench` exits `2`, not `1`, when a run itself fails, except an unwritable `--attention-sweep` output (`1`).

## What the Compiler Tells You

Every compile prints four screens — what the frontend read, what the analysis passes did, the plan the backend emitted, and the runtime as planned — and nothing else unless you ask. Each line is a number, its unit, and the clause it comes from; `--report` carries the same rows under `"screens"`, and `build/seeml-abi` publishes their schema. `--verbose` adds rows, tables of every pass and adapter site, the reduction-order ledger, the largest arena tensors and the GEMM census; `--data` adds the corpus rows (records, tokens, loss targets, epochs covered, the labels' entropy). SmolLM-135M, `--data-batch 512 --lora-rank 8 --lora-alpha 16 --quantize-base --steps 300 --lr 1e-4 --lr-schedule const`, on an Apple M5:

```
frontend — the model the compiler read
  parameters               176,097,600                   weight elements: the payload ÷ 4 B (f32)
  adapted weights          211                           frozen weights LoRA will adapt: read only as a MatMul's weight
  step-0 bound             1,600,448,832 B (1.5 GiB)     the accountant's lower bound the early gate proved fits
  bound ÷ exact            0.8533                        the step-0 bound ÷ arena + plan: the accountant's honesty, ≤ 1
analysis — what the passes did
  adapters                 211                           LoRA adapters grafted, one per targeted matmul weight
  trainable share          1.717 %                       trainable ÷ the model's parameters
  narrow weights           211 int8                      frozen weights stored int8 or bf16 in rodata
backend — the plan it emitted
  arena                    1,576,898,688 B (1.5 GiB)     the one allocation the device makes
  rodata                   262,048,512 B (249.9 MiB)     frozen weights packed into the plan
  arena + plan             1,875,529,856 B (1.7 GiB)     what the device holds: the arena and the mapped plan
runtime — planned by the compiler, measured by the device
  work per step            324,440,948,736 FLOP          GEMM + attention work of one optimizer step
```

Those are a few rows of each screen. The frontend also names the model's shape, the identity hashes (model, tokenizer, recipe, exporter report) and the memory budget; the analysis screen the passes, each fusion's count, the attention family, rematerialization, the activations saved, the work per pass and, under `--lora-streams independent`, the stream rule; the backend each program's length, the plan file, the GEMM and attention work, the target GPU, the kernel policy and the plan hash.

Three rows reward a second look. **bound ÷ exact** is the accountant's honesty: the step-0 bound, proven to fit before any pass ran, was 85 % of what the device turned out to hold, and it is never above it (it counts only frozen weights some operator reads). **rodata** is 250 MiB against the file's 672 MiB because `--quantize-base` stored the adapted weights as int8. The **work** rows are model FLOPs (causal masking not discounted), the unit the runtime screen and `seeml-bench` share; `--peak-gflops 1000` would add a `target peak` row and a predicted step of 324.441 ms. The compiler never guesses a peak.

The identity manifest and the reduction-order ledger (one line per pass: is its output bit-identical to its input?) are also *in the plan* ([formats.md](formats.md)). The suite pins the screens as golden blocks (`test/fixtures/golden/screens/`); after a deliberate change, `SEEML_UPDATE_GOLDEN=1 ./build/seeml_screens_test` rewrites them for review.

## Step 3: Run the Update (device)

```bash
model_update --model model.smf --data corpus.sds --out updated.smf \
  --val-frac 0.1 --seed 7 \
  --checkpoint state.ckpt --checkpoint-every 100 --resume \
  --loss-log curve.csv
```

The runner verifies the plan, trains, gates and commits ([runtime.md](runtime.md) walks through each stage). Its flags (`--data`, `--steps`, `--val-frac`, `--report` and `--peak-gflops` share a compiler flag's name, not its meaning):

| Flag | Default | Meaning |
|---|---|---|
| `--model source.smf` | required | the model the plan was compiled from; must hash-match |
| `--data corpus` | required | a `.sds`, or a `.txt` / `.jsonl` ingested as at compile time, with the model's (the plan's) tokenizer section |
| `--out updated.smf` | `updated_model.smf` | the committed model |
| `--steps N` | 0 = the plan's | optimizer steps; a fresh run's must exceed the plan's warmup |
| `--seed S` | 0 | the shuffle seed |
| `--val-frac F` | 0.1 | the held-out tail fraction, in [0, 1); 0 gates on the training-loss trend. Refused for a plan that compiled its split |
| `--eval-every N` | a tenth of the run, at least 1 | evaluate every N steps, commit the **best** state; 0: before and after only. Needs a split |
| `--patience K` | 0 = never | stop after K evaluations without a new best; needs `--eval-every` > 0 and a split |
| `--min-improvement F` | 0 | the gated loss must fall by this fraction, in [0, 1) |
| `--require-accuracy` | off | held-out accuracy must not drop; needs class labels and a split (`xent+ctx-kl` counts next-token accuracy; `ctx-kl` alone counts none, and the flag is then a usage error, exit 2) |
| `--force` | off | commit even if the gate rejects |
| `--checkpoint FILE` | none | the checkpoint, bound to the plan by hash |
| `--checkpoint-every N` | 0 = off | steps between checkpoints; needs `--checkpoint` |
| `--keep-checkpoints` | off | keep each periodic checkpoint as `FILE.step-<step>` too, the run's trajectory; needs both flags above |
| `--resume` | off | continue the run `--checkpoint` holds; needs `--checkpoint` |
| `--loss-log curve.csv` | none | the per-step training loss, as CSV: the run's own step numbers (a resume continues them), nine significant digits |
| `--report report.json` | none | the run as JSON (schema 3) |
| `--plan FILE` | embedded, else `update_plan.seeu` beside the binary | the plan to run, validated in full |
| `--backend cpu\|metal\|auto` | `cpu`, or `$SEEML_BACKEND` | `metal` is an error where no Apple GPU exists; `auto` takes one when present |
| `--threads N` | `$SEEML_THREADS`, else the hardware's | the pool width, 1 to 4096 |
| `--peak-gflops G` | the compile's | the peak the runtime screen predicts against |
| `--help` / `-h` | | the usage, exit 0 |

Each "needs", and a `--steps` inside the warmup, is a usage error (exit 2) found before anything loads; `--val-frac` against a compiled split is exit 2 too, but only after the plan, the model and the corpus are loaded. A flag given twice is a usage error as well, as it is to the compiler: the runner used to take its first value without a word, and to start a fresh run when `--resume` came without `--checkpoint`.

**`--resume` is strict.** No file at the `--checkpoint` path starts a fresh run. A file that *is* there and cannot be resumed — corrupt, truncated, an older format, another plan's, written over another corpus, split, `--seed`, `--val-frac` or backend, or one whose stored losses this run does not re-measure to the bit — is refused, exit 1, and left as it was. Without `--steps` the resume trains exactly the **remainder** of the interrupted run, bit-identical to the uninterrupted run; `--steps N` trains N *further* steps, the schedule stretched to end there. A resume re-measures the gate's starting numbers and runs on the checkpoint's backend. A run whose last evaluation spent its `--patience` resumes to train no step: it reports the patience stop and commits its best state, exit 0, as the uninterrupted run did.

**`--report`** holds the backend, the gate, the loss and accuracy pairs (`validation_loss[1]` is the committed state's), `best_state`, `relaxed_executions`, the runtime screen (`"runtime"`), the verdict and whether the commit landed. **`--loss-log`** is written once training ends, one row per step this run trained (its numbering: the table above).

**`--keep-checkpoints` records the run's trajectory.** A checkpoint file is replaced by the next one; with this flag each periodic checkpoint also stays, as `FILE.step-<step>`. The run does not change by a bit. The files at one path are one run's: a fresh run is refused where any stand, and a `--resume` where they are another run's, or stand past its checkpoint on another schedule (`--steps N` stretches it); one that finishes the run it resumes writes the same bytes again. `--checkpoint` refuses a kept copy that stands beside its `FILE`, so to branch from step 40, copy `FILE.step-40` to a name of its own and resume that. `tool/lora_dynamics.py` reads them back as a trajectory — how far each adapter has moved, in how many directions, how straight — and lays two runs side by side ([tool/README.md](../tool/README.md)):

```bash
model_update --model model.smf --data soft.sds --out tuned.smf \
  --checkpoint run/state --checkpoint-every 10 --keep-checkpoints
python3 tool/lora_dynamics.py pkg/ run/state --against other_pkg/ other/state
```

The tool reads the compile's report (`--report pkg/report.json`) beside the plan for the adapters' names. A kept file is the size of the adapters and their optimizer moments — 36 MB for SmolLM-135M at rank 8 — and twice that when it carries a best state other than its own. Binaries built before #288 (2026-12-23) wrote a call's last-step checkpoint before scoring that step, so where the step was the best their file carries a second payload: a run's last kept file then differs from the one a later binary writes for the same run, while its adapters do not.

After the gate, the device prints the runtime screen: the plan's own rows beside what this run measured. The `--demo` package, compiled and run with every default on the CPU of an Apple M5:

```
runtime — planned by the compiler, measured by the device
  planned memory           65,216 B (63.7 KiB)           arena + plan: the resource contract the device checks
  measured step            0.021 ms                      training wall time ÷ steps, evaluations excluded
  achieved                 7.9 GFLOP/s                   the work per step ÷ the measured step
  peak RSS                 10,027,008 B (9.6 MiB)        the process's resident peak, as the OS reports it
  validation loss, end     0.1078 nats                   the held-out loss of the state the gate weighed
  input-blind loss         1.3261 nats                   the training labels' entropy: an input-blind predictor's loss
```

The full screen adds the hashes, the backend, threads, steps, the losses at start and end, accuracy, the energy meter and the verdict (accepted, rejected, forced or stopped).

Peak RSS is the whole process, so a 64 KiB plan sits under 9.6 MiB. The input-blind loss is a reference level, not a bound: ending at 0.1078 nats against 1.3261, this run learned from its inputs. A stated peak (`--peak-gflops`, or on Metal the compile's `--gpu-peak-gflops`) adds the predicted step and utilization; a Metal run adds the GPU's energy per token; checkpointing adds `checkpoints`, `per checkpoint` and `fsyncs per checkpoint`.

Exit codes are the API for your update orchestrator:

| Code | Meaning |
|---|---|
| `0` | committed |
| `1` | failed, the model untouched (a refused plan, model, corpus or checkpoint, a non-finite loss, a failed merge or commit) |
| `2` | a bad command line, or a flag that cannot apply to this plan |
| `3` | rejected by the gate, the model untouched |
| `4` | committed, but `--report`, `--loss-log` or `<out>.export.json` could not be written |
| `5` | stopped by SIGINT or SIGTERM at a step boundary: nothing committed; with `--checkpoint`, `--resume` finishes the run |

An output lost on another path leaves the code as it was: a rejection is still `3`, a stop `5`.

## Threading and Determinism

The compiler's byte-heavy passes and the runtime's kernels run in parallel, and a feeder thread stages the next batch while a step computes. `--threads` or one variable sets the width:

```bash
SEEML_THREADS=1 model_update ...   # fully serial: no thread is ever created
SEEML_THREADS=4 model_update ...   # pin the pool width; default = all cores
SEEML_METAL_PROFILE=1 model_update --backend metal --val-frac 0 --eval-every 0 ...   # per-kernel GPU time, train-only: the profile to decide on
SEEML_METAL_SPANS=1 model_update --backend metal ...     # per command buffer: GPU busy vs CPU wall
```

What makes the width safe to turn: on the CPU, parallel execution is **bitwise-deterministic**. Chunk boundaries depend only on the problem shape and reductions combine in a fixed order, so the same plan, data and seed give the *same bits* at any width — a loss curve from an 8-core dev board reproduces exactly on a single-core target. A Metal run is bitwise run-to-run on its device; CPU and Metal agree at tolerance ([runtime.md](runtime.md)). `ParallelFor.OrderedPartialReductionIsBitwiseThreadCountInvariant` (`test/source/parallel/parallel_for_test.cc`) and the `ParallelDeterminism` suite (`test/runtime/executor/kernels_test.cc`) test it.

## Development

Working on SeeML itself:

```bash
cmake -S . -B build && cmake --build build -j && ctest --test-dir build
# without CMake (builds every per-module SeeTest suite):
sh build/build.sh && for t in build/seeml_*_test; do "$t"; done
# one suite, one test:
./build/seeml_update_engine_test --filter=UpdateEngineCheckpoint
# sanitizers / fuzzing:
cmake -B build -DSEEML_SANITIZE="address;undefined"
cmake -B build -DSEEML_SANITIZE="thread"   # proves the pool + feeder sync
cmake -B build-fuzz -DSEEML_FUZZ=ON && cmake --build build-fuzz --target seeml_fuzz_formats
# start the fuzzer from the checked-in seeds (a copy: it writes its corpus):
cp -r test/fuzz/seeds corpus && ./build-fuzz/seeml_fuzz_formats -timeout=25 -rss_limit_mb=2048 corpus
```

The test tree mirrors the source tree; [test/README.md](../test/README.md) explains it. The thread-sanitizer build proves the pool and feeder race-free; the fuzzer feeds the format parsers hostile bytes.
