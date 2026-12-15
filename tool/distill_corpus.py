#!/usr/bin/env python3
"""The context-distillation teacher pass: an SDS v4 corpus of what a model
predicts WITH a context, for a student trained WITHOUT it (docs/usage.md,
"Context distillation"; the loss is --loss ctx-kl, plan v28).

The teacher reads [context ; record] and is asked, at each of the record's
S positions, for its next-token distribution. Run once, offline, on the
build host: its probabilities at temperature T are taken in float64 on the
CPU, the k most probable kept in canonical order (probability descending,
ties by ascending id), and the rest mass summed directly over every other
class — never 1 minus the kept mass, which cancels when the top-k holds
nearly everything. The corpus stores, per position, the k ids, their
probabilities and the rest (export_model.export_token_sds(..., soft=)).

The context is global and the same for every record, so its keys and
values are computed once and reused: each batch starts from a copy of the
context's KV cache. The reuse is verified, not assumed — the first
--verify-records records, and the last batch's, also run uncached over
[context ; record], and the largest logit difference is reported and
held to --cache-tolerance.

Usage:
    distill_corpus.py --teacher MODEL_DIR --context CONTEXT.txt
                      (--text CORPUS.txt --seq-len S | --sds tokens.sds)
                      --out corpus.sds [--k 32] [--temperature 1.0]
                      [--distill-weight 1.0] [--device cpu|mps] [--batch 4]
                      [--verify-records 2] [--cache-tolerance 1e-3]

--distill-weight W (in (0, 1], default 1: the teacher alone) stores the
MIXED target W * teacher + (1 - W) * onehot(next token) — mixed before the
top-k cut, at T = 1 only. A student trained on it with --loss ctx-kl
descends the gradient of (1 - W) * cross-entropy + W * KL(teacher), the
objective --loss xent+ctx-kl --distill-weight W computes with two loss
pairs every step: here the cross-entropy's share is in the corpus and the
step is the ctx-kl step. (The reported loss is then the KL to the mixed
target, the composite's value less a constant of the corpus; where the
label was not among the teacher's k, the kept set is the mix's.)

--text takes exactly export_model.py --text-corpus's records (the
teacher's tokenizer.json, no BOS / EOS, consecutive S + 1-id windows, the
remainder dropped); --sds an unmasked token corpus (SDS v2 / v3). Beside
the corpus, <out>.distill.json records the provenance: the teacher's
files' hashes, the context's hash and length, k, T, the device, the
records' digest, the counts, the cache check and the library versions.

Tier 2: torch, transformers, tokenizers. Exit 0 done, 1 refused, 2 a bad
command line.
"""

import argparse
import copy
import glob
import hashlib
import json
import os
import platform
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seeml import content_hash, formats  # noqa: E402
from seeml import tokenizer_section  # noqa: E402


class DistillError(Exception):
    """An input this pass refuses (exit 1)."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def records_digest(records):
    """frontier_run.py's digest of a record array: the first 16 hex digits
    of the SHA-256 of its i32 ids."""
    return hashlib.sha256(records.astype("<i4").tobytes()).hexdigest()[:16]


def encoder(model_dir):
    from tokenizers import Tokenizer
    path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.isfile(path):
        raise DistillError(f"{model_dir}: no tokenizer.json")
    tok = Tokenizer.from_file(path)
    tok.no_truncation()  # whole texts, as export_model.py encodes them
    tok.no_padding()
    return tok, path


def text_records(model_dir, tok_path, text, seq_len, vocab):
    """--text: export_model.py --text-corpus's records, and the tokenizer
    hash its corpus would carry (0 where no section can be built)."""
    import export_model
    try:
        records, _ = export_model.text_corpus_records(tok_path, text, seq_len,
                                                      vocab)
    except ValueError as e:
        raise DistillError(str(e)) from e
    return records, teacher_tokenizer_hash(model_dir)


def teacher_tokenizer_hash(model_dir):
    """The identity of the teacher's tokenizer as an SMF section would
    carry it (the hash an exported corpus names), or 0 where no section
    can be built for it."""
    try:
        section = tokenizer_section.build_section(model_dir)
    except tokenizer_section.UnsupportedTokenizer:
        return 0
    return content_hash.content_hash64(section)


def sds_records(np, path):
    """--sds: the records of an unmasked token corpus without soft labels,
    and its tokenizer hash."""
    import frontier_exec
    try:
        corpus = frontier_exec.Corpus(np, path)
    except frontier_exec.PlanError as e:
        raise DistillError(str(e)) from e
    if corpus.input_kind != 1 or corpus.masked or corpus.soft_k:
        raise DistillError(f"{path}: --sds takes an unmasked token corpus "
                           "without soft labels")
    return np.ascontiguousarray(corpus.tokens), corpus.tokenizer_hash


def load_teacher(torch, model_dir, device):
    """The teacher in float32 on `device`: a checkpoint stored in bfloat16
    (SmolLM's) is widened, not run narrow (the sidecar records the
    parameters' dtypes as loaded)."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True)
    return model.float().to(device).eval()


def _canonical_rows(np, p, k):
    """canonical_top_k one row at a time: every class above the k-th
    largest value, then the lowest ids among those equal to it. The rule
    itself, for the rows whose k-th and (k + 1)-th values tie."""
    n, v = p.shape
    kth = np.partition(p, v - k, axis=1)[:, v - k]
    out = np.empty((n, k), np.int64)
    for r in range(n):
        above = np.flatnonzero(p[r] > kth[r])
        ties = np.flatnonzero(p[r] == kth[r])[:k - above.size]
        kept = np.concatenate([above, ties])
        out[r] = kept[np.lexsort((kept, -p[r, kept]))]
    return out


def canonical_top_k(np, p, k):
    """Each row's k most probable classes, probability descending, ties by
    ascending id. Selection compares values only, so any exact selector
    finds the set wherever it is unique — wherever the k-th largest value
    is strictly above the (k + 1)-th: torch.topk takes the k + 1 largest
    of every row at once, over p's own memory, and those rows sort their k
    by (-p, id). A row whose k-th and (k + 1)-th values tie has a choice
    to make among the tied ids, and makes it by the rule, row by row
    (_canonical_rows): the lowest ids."""
    import torch
    n, v = p.shape
    if k >= v:
        ids = np.broadcast_to(np.arange(v), (n, v))
        return np.take_along_axis(ids, np.lexsort((ids, -p), axis=1), 1)
    p = np.ascontiguousarray(p)
    vals, idx = torch.topk(torch.from_numpy(p), k + 1, dim=1, sorted=True)
    vals, idx = vals.numpy(), idx.numpy()
    ids, top = idx[:, :k], vals[:, :k]
    out = np.take_along_axis(ids, np.lexsort((ids, -top), axis=1), 1)
    tied = np.flatnonzero(vals[:, k] == vals[:, k - 1])
    if tied.size:
        out[tied] = _canonical_rows(np, p[tied], k)
    return out


# Rows per float64 block: the softmax and the rest sum are row-wise, so a
# block of rows computes exactly what the whole batch would, in 1/8 of
# SmolLM's 2,048-row batch's memory.
ROW_BLOCK = 256


def sparse_teacher(np, logits, temperature, k, labels=None, weight=1.0):
    """(ids [N, k], probs [N, k], rest [N]) from float32 logits [N, V]:
    softmax(logits / T) in float64, the canonical top-k, and the rest
    summed directly over the classes not kept: the kept entries are
    zeroed and the row summed as it stands, the same array and the same
    sum as masking them out. Each step is the elementwise or row-wise
    operation it always was, run in place over a block of rows.

    With `labels` [N] (each row's next token) and `weight` < 1 the
    distribution cut is the mixed target, weight * teacher + (1 - weight)
    on the row's label (--distill-weight): what --loss xent+ctx-kl trains
    against at T = 1, stored instead of computed every step."""
    logits = np.asarray(logits)
    n = logits.shape[0]
    ids = np.empty((n, k), np.int64)
    probs = np.empty((n, k))
    rest = np.empty(n)
    for lo in range(0, n, ROW_BLOCK):
        hi = min(n, lo + ROW_BLOCK)
        p = logits[lo:hi].astype(np.float64)
        p /= temperature
        if not np.isfinite(p).all():
            raise DistillError("the teacher's logits are not finite")
        p -= p.max(axis=1, keepdims=True)
        np.exp(p, out=p)
        p /= p.sum(axis=1, keepdims=True)
        if labels is not None:
            p *= weight
            p[np.arange(hi - lo), labels[lo:hi]] += 1.0 - weight
        kept = canonical_top_k(np, p, k)
        rows = np.arange(hi - lo)[:, None]
        ids[lo:hi], probs[lo:hi] = kept, p[rows, kept]
        p[rows, kept] = 0.0
        rest[lo:hi] = p.sum(axis=1)
    return ids, probs, rest


def cache_check(check, plain, cached, tolerance):
    """Fold one sample of the cache check into `check` (its largest
    |uncached - cached| logit and the records compared), and refuse at
    once past the tolerance. A NaN on either path is refused by name:
    Python's max(delta, nan) keeps delta, so a NaN would pass as 0."""
    x = float((plain - cached).abs().max())
    check["records"] += plain.shape[0]
    if x != x:
        raise DistillError("the logits compared by the context cache check "
                           "are not finite (NaN)")
    check["delta"] = max(check["delta"], x)
    if not check["delta"] <= tolerance:
        raise DistillError(f"the reused context cache moved the logits by "
                           f"{check['delta']:.3g} (> --cache-tolerance "
                           f"{tolerance:g}): not written")


def cached_logits(torch, model, cache, start, inputs):
    """The teacher's logits over `inputs` [B, S] after the context: a copy
    of the context's cache, widened to the batch, at positions start..."""
    b, s = inputs.shape
    past = copy.deepcopy(cache)
    past.batch_repeat_interleave(b)
    positions = torch.arange(start, start + s, device=inputs.device)
    with torch.no_grad():
        out = model(input_ids=inputs, past_key_values=past, use_cache=True,
                    position_ids=positions.unsqueeze(0).expand(b, s))
    return out.logits.float().cpu()


def uncached_logits(torch, model, context, inputs):
    """The same positions' logits from one pass over [context ; record]."""
    b = inputs.shape[0]
    full = torch.cat([context.expand(b, -1), inputs], dim=1)
    with torch.no_grad():
        out = model(input_ids=full, use_cache=False)
    return out.logits[:, context.shape[1]:].float().cpu()


def distill(args):
    import numpy as np
    import torch
    start_time = time.time()
    # The temperature the corpus stores is an f32 (the header's bits) and
    # the student divides by that f32: the teacher takes the same value.
    temperature = struct.unpack("<f", struct.pack("<f", args.temperature))[0]
    tok, tok_path = encoder(args.teacher)
    with open(os.path.join(args.teacher, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    model = load_teacher(torch, args.teacher, args.device)
    vocab = int(model.config.vocab_size)
    max_positions = int(getattr(model.config, "max_position_embeddings", 0))
    if args.k > vocab:
        raise DistillError(f"--k {args.k} exceeds the teacher's {vocab} "
                           "classes")
    if args.text:
        records, tokenizer_hash = text_records(
            args.teacher, tok_path, args.text, args.seq_len, vocab)
    else:
        records, tokenizer_hash = sds_records(np, args.sds)
        # A corpus that names its tokenizer is the teacher's own, or its
        # ids mean other strings to this teacher (one that names none is
        # taken on its ids' range, below).
        own = teacher_tokenizer_hash(args.teacher)
        if tokenizer_hash and own and tokenizer_hash != own:
            raise DistillError(
                f"{args.sds} names another tokenizer ({tokenizer_hash:016x}) "
                f"than the teacher's ({own:016x}): its ids would mean other "
                "strings")
    n, seq_len = records.shape[0], records.shape[1] - 1
    if records.max() >= vocab:
        raise DistillError(f"a record id of {int(records.max())} lies outside "
                           f"the teacher's {vocab}-token vocabulary")
    with open(args.context, "rb") as f:
        context_bytes = f.read()
    context_ids = tok.encode(context_bytes.decode("utf-8")).ids
    if not context_ids:
        raise DistillError(f"{args.context}: the context encodes to no tokens")
    if max_positions and len(context_ids) + seq_len > max_positions:
        raise DistillError(
            f"the context ({len(context_ids)} tokens) and a record "
            f"({seq_len}) exceed the teacher's {max_positions} positions")
    device = torch.device(args.device)
    context = torch.tensor([context_ids], device=device)
    with torch.no_grad():
        cache = model(input_ids=context, use_cache=True).past_key_values
    check = {"delta": 0.0, "records": 0, "head": 0}
    last_lo = (n - 1) // args.batch * args.batch  # the last batch's start
    rest_stats = {"min": float("inf"), "max": float("-inf"), "sum": 0.0}
    mixed = args.distill_weight < 1.0

    def blocks():
        """The teacher batch by batch, written as it comes: nothing
        corpus-sized is held (export_token_sds_soft_blocks). The cache
        check runs on the first --verify-records records and again on the
        last batch's — a cache copy that stopped isolating one batch from
        the next would pass a check that only ever saw the first; a
        refusal raises here, inside the writer, which then leaves no
        file."""
        for lo in range(0, n, args.batch):
            hi = min(n, lo + args.batch)
            inputs = torch.tensor(records[lo:hi, :seq_len], device=device)
            logits = cached_logits(torch, model, cache, len(context_ids),
                                   inputs)
            head = check["head"] < args.verify_records
            if head or lo == last_lo:
                sample = min(args.verify_records - check["head"] if head
                             else args.verify_records, hi - lo)
                plain = uncached_logits(torch, model, context, inputs[:sample])
                cache_check(check, plain, logits[:sample],
                            args.cache_tolerance)
                if head:
                    check["head"] += sample
            flat = logits.reshape(-1, logits.shape[-1]).numpy()
            # --distill-weight: each position's label is its next token,
            # the class the student's cross-entropy would be scored on.
            labels = (records[lo:hi, 1:].reshape(-1) if mixed else None)
            i, p, r = sparse_teacher(np, flat, temperature, args.k, labels,
                                     args.distill_weight)
            rest_stats["min"] = min(rest_stats["min"], float(r.min()))
            rest_stats["max"] = max(rest_stats["max"], float(r.max()))
            rest_stats["sum"] += float(r.sum())
            yield (i.reshape(hi - lo, seq_len, args.k),
                   p.reshape(hi - lo, seq_len, args.k),
                   r.reshape(hi - lo, seq_len))
    import export_model
    export_model.export_token_sds_soft_blocks(
        records, args.out, args.k, temperature, blocks(),
        tokenizer_hash=tokenizer_hash)
    delta, checked = check["delta"], check["records"]
    provenance = {
        "schema": 1, "tool": "tool/distill_corpus.py",
        "teacher": {
            "dir": os.path.abspath(args.teacher),
            "config_sha256": sha256_file(os.path.join(args.teacher,
                                                      "config.json")),
            "weights_sha256": {
                os.path.basename(path): sha256_file(path)
                for pattern in ("*.safetensors", "*.bin")
                for path in sorted(glob.glob(os.path.join(args.teacher,
                                                          pattern)))},
            "tokenizer_sha256": sha256_file(tok_path),
            "stored_dtype": config.get("torch_dtype", config.get("dtype")),
            "run_dtypes": sorted({str(p.dtype).replace("torch.", "")
                                  for p in model.parameters()}),
            "vocab": vocab,
            "max_positions": max_positions,
            "attention": getattr(model.config, "_attn_implementation", None)},
        "context": {"path": os.path.abspath(args.context),
                    "sha256": hashlib.sha256(context_bytes).hexdigest(),
                    "tokens": len(context_ids)},
        "records": {"source": "text" if args.text else "sds",
                    "path": os.path.abspath(args.text or args.sds),
                    "digest": records_digest(records), "count": n,
                    "seq_len": seq_len, "positions": n * seq_len,
                    "tokenizer_hash": f"{tokenizer_hash:016x}"},
        "k": args.k, "temperature": temperature,
        "temperature_bits": formats.f32_bits(temperature),
        # 1.0: the teacher alone. Below it, the stored target is
        # weight * teacher + (1 - weight) on each position's next token.
        "distill_weight": args.distill_weight,
        "device": args.device, "batch": args.batch,
        "cache_check": {"records": checked, "max_abs_delta": delta,
                        "tolerance": args.cache_tolerance},
        # float64 throughout; the mean is the batches' running sum over
        # the positions (summed batch by batch, not as one array).
        "rest": {"min": rest_stats["min"], "max": rest_stats["max"],
                 "mean": rest_stats["sum"] / (n * seq_len)},
        "corpus": {"path": os.path.abspath(args.out),
                   "sha256": sha256_file(args.out),
                   "bytes": os.path.getsize(args.out)},
        "versions": {"python": platform.python_version(),
                     "torch": torch.__version__,
                     "transformers": __import__("transformers").__version__,
                     "tokenizers": __import__("tokenizers").__version__,
                     "numpy": np.__version__},
        "wall_seconds": round(time.time() - start_time, 3)}
    with open(args.out + ".distill.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"distill_corpus: {n} records x {seq_len} positions, k {args.k}, "
          f"T {temperature:g}, context {len(context_ids)} tokens, "
          f"cache max |delta| {delta:.3g} over {checked} records, "
          f"{provenance['wall_seconds']} s -> {args.out}", file=sys.stderr)
    return provenance


def build_parser():
    p = argparse.ArgumentParser(
        prog="distill_corpus.py",
        description="The context-distillation teacher pass (SDS v4).")
    p.add_argument("--teacher", required=True, metavar="MODEL_DIR")
    p.add_argument("--context", required=True, metavar="FILE")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", metavar="CORPUS.txt")
    source.add_argument("--sds", metavar="tokens.sds")
    p.add_argument("--seq-len", type=int, metavar="S")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--distill-weight", type=float, default=1.0, metavar="W")
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--verify-records", type=int, default=2)
    p.add_argument("--cache-tolerance", type=float, default=1e-3)
    return p


def parse(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.text and (args.seq_len is None or args.seq_len < 1):
        parser.error("--text needs --seq-len S >= 1")
    if args.sds and args.seq_len is not None:
        parser.error("--seq-len belongs to --text (an SDS corpus has its own)")
    if not 1 <= args.k <= formats.SDS_SOFT_K_MAX:
        parser.error(f"--k must lie in [1, {formats.SDS_SOFT_K_MAX}]")
    t = args.temperature
    if not formats.KL_TEMPERATURE_MIN <= t <= formats.KL_TEMPERATURE_MAX:
        parser.error("--temperature must lie in [1e-3, 1e3]")
    w = args.distill_weight
    if not 0.0 < w <= 1.0:
        parser.error("--distill-weight must lie in (0, 1]: the teacher's "
                     "share of the stored target (at 0 the corpus would hold "
                     "the labels alone: that is --loss xent)")
    if w < 1.0 and t != 1.0:
        parser.error("--distill-weight below 1 needs --temperature 1: the "
                     "mixed target stands for (1 - W) xent + W ctx-kl only "
                     "where both read the student at one temperature")
    if args.batch < 1 or args.verify_records < 1:
        parser.error("--batch and --verify-records must be at least 1")
    if not args.cache_tolerance >= 0.0:
        parser.error("--cache-tolerance must be a non-negative number")
    return args


def main(argv=None):
    args = parse(argv)
    try:
        distill(args)
    except (DistillError, OSError) as e:
        print(f"distill_corpus: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
