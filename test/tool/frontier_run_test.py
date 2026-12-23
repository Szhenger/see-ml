"""tool/frontier_run.py — the frontier harness (F1, #129).

What is held here without a framework or a checkpoint (tier 0 / 1):
  * the adapted-set rule: the adapter parameter count every row must show,
    for the frameworks and for SeeML (whose k/v repeat differs), and that a
    wrong rank is refused loudly;
  * the parity checks: different records, different tokens per step, a
    step-0 validation loss that disagrees among the f32 / bf16 rows — each a
    refusal — while an int8-base row is exempt from the loss rule;
  * the split rule, byte for byte the feeder's (tail floor(0.1 n), clamped);
  * the report's shape and the CLI's strictness.
The records rule is checked against a real tokenizer when `tokenizers` is
installed (tier 2) and skipped otherwise.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool"))

import frontier_run as fr  # noqa: E402

try:
    import numpy as np
except ImportError:  # the bare-interpreter tier
    np = None

SMOLLM = {"layers": 30, "dim": 576, "heads": 9, "kv_heads": 3, "ffn": 1536,
          "vocab": 49152, "tied": True}
QWEN = {"layers": 24, "dim": 896, "heads": 14, "kv_heads": 2, "ffn": 4864,
        "vocab": 151936, "tied": True}


def a_row(system, precision, **over):
    r = {"system": system, "backend": "gpu", "precision": precision,
         "records_digest": "abc", "tokens_per_step": 512, "tokens_per_s": 1000.0,
         "val_loss": [4.5744, 4.0], "adapter_params": None}
    r.update(over)
    return r


class AdaptedSetTest(unittest.TestCase):
    def test_the_counts_the_2026_09_22_harness_measured(self):
        # SmolLM-135M at r8: torch / MLX 2,840,064; SeeML 3,024,384 (k/v
        # repeated 3 -> 9 heads). Qwen2.5-0.5B: 5,621,760 / 5,916,672.
        self.assertEqual(fr.expected_adapter_params(SMOLLM, 8), 2840064)
        self.assertEqual(fr.expected_adapter_params(SMOLLM, 8, seeml=True), 3024384)
        self.assertEqual(fr.expected_adapter_params(QWEN, 8), 5621760)
        self.assertEqual(fr.expected_adapter_params(QWEN, 8, seeml=True), 5916672)

    def test_a_wrong_rank_is_refused_by_name(self):
        rows = [a_row("torch.compile", "f32", adapter_params=2840064),
                a_row("SeeML", "f32 math, int8 base",
                      adapter_params=fr.expected_adapter_params(SMOLLM, 4, True))]
        problems = fr.parity_problems(rows, SMOLLM, 8)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("SeeML", problems[0])
        self.assertIn("expected 3024384 at rank 8", problems[0])
        self.assertEqual(fr.parity_problems(rows[:1], SMOLLM, 8), [])


class ParityTest(unittest.TestCase):
    def test_one_comparison_passes(self):
        rows = [a_row("torch.compile", "f32"), a_row("MLX-LM LoRA", "bf16",
                                                     val_loss=[4.5570, 4.04]),
                a_row("SeeML", "f32 math, int8 base", val_loss=[4.7024, 4.06])]
        self.assertEqual(fr.parity_problems(rows), [])

    def test_each_rule_refuses_alone(self):
        base = [a_row("torch.compile", "f32")]
        self.assertTrue(any("not a measurement" in p for p in fr.parity_problems(
            base + [a_row("SeeML", "f32", suspect=True)])))
        self.assertTrue(any("not a measurement" in p for p in fr.parity_problems(
            base + [a_row("SeeML", "f32", val_loss=None)])))
        self.assertTrue(any("different records" in p for p in fr.parity_problems(
            base + [a_row("MLX-LM LoRA", "bf16", records_digest="xyz")])))
        self.assertTrue(any("tokens per step" in p for p in fr.parity_problems(
            base + [a_row("MLX-LM LoRA", "bf16", tokens_per_step=516)])))
        loss = fr.parity_problems(base + [a_row("MLX-LM LoRA", "f32", val_loss=[4.61, 4.0])])
        self.assertEqual(len(loss), 1, loss)
        self.assertIn("step-0 validation loss 4.6100", loss[0])
        # An int8 base sits above the f32 rows by design: labelled, exempt.
        self.assertEqual(fr.parity_problems(
            base + [a_row("SeeML", "f32 math, int8 base", val_loss=[4.7024, 4.0])]), [])

    def test_the_scale_is_one_across_the_rows(self):
        # Rule 2: --scaling is the compiler's --lora-scaling, same default.
        args = fr.build_parser().parse_args(
            ["torch", "--model-dir", "m", "--corpus", "c", "--report", "r"])
        self.assertEqual(args.scaling, "alpha_over_r")
        self.assertEqual(fr.lora_scale(args), 2.0)
        args.scaling = "alpha_over_sqrt_r"
        self.assertAlmostEqual(fr.lora_scale(args), 16 / 8 ** 0.5)
        # The SeeML report prints the scale with %g: the same scale.
        torch_rs = a_row("torch.compile", "f32", config={"scale": fr.lora_scale(args)})
        seeml_rs = a_row("SeeML", "f32 math, int8 base", val_loss=[4.7024, 4.0],
                         config={"scale": 5.65685})
        self.assertEqual(fr.parity_problems([torch_rs, seeml_rs]), [])
        # A row at alpha / r beside one at alpha / sqrt(r) is two comparisons.
        seeml_r = dict(seeml_rs, config={"scale": 2.0})
        scale = fr.parity_problems([torch_rs, seeml_r])
        self.assertEqual(len(scale), 1, scale)
        self.assertIn("scale their adapters differently", scale[0])
        # A row that records no scale (an older report) is unknown, not a mismatch.
        self.assertEqual(fr.parity_problems([torch_rs, a_row("SeeML", "f32 math, int8 base",
                                                             val_loss=[4.7024, 4.0])]), [])


class SplitTest(unittest.TestCase):
    @unittest.skipIf(np is None, "needs NumPy")
    def test_tail_split_is_the_feeders(self):
        # dataset.cc: val_n = floor(n * 0.1), at least 1, at most n - 1.
        for n, want in ((501, 50), (467, 46), (5, 1), (2, 1)):
            recs = np.arange(n * 3).reshape(n, 3)
            train, val = fr.split_tail(recs, 0.1)
            self.assertEqual(len(val), want)
            self.assertEqual(len(train), n - want)
            self.assertTrue((val == recs[n - want:]).all())


class RecordsTest(unittest.TestCase):
    @unittest.skipIf(np is None, "needs NumPy")
    def test_the_corpus_digest_is_over_the_token_ids_alone(self):
        # A SeeML row proves its records by sds_records_digest; the frameworks
        # by records_digest of the ids they tokenized. A masked corpus (v3) and
        # a distilled one (v4, context distillation) carry more than the ids
        # per record, and the digest still reads the ids alone.
        import export_model as em
        rng = np.random.default_rng(3)
        n, s, k = 5, 6, 3
        records = rng.integers(0, 50, (n, s + 1)).astype("<i4")
        probs = np.full((n, s, k), 0.25)
        soft = (np.tile(np.arange(k), (n, s, 1)), probs, np.full((n, s), 0.25),
                2.0)
        want = fr.records_digest(records)
        with tempfile.TemporaryDirectory() as d, \
                contextlib.redirect_stdout(io.StringIO()):
            for name, extra in (("v2", {}), ("v3", {"tokenizer_hash": 9}),
                                ("masked", {"mask": np.ones((n, s))}),
                                ("soft", {"soft": soft}),
                                ("soft_named", {"soft": soft,
                                                "tokenizer_hash": 9})):
                path = os.path.join(d, name + ".sds")
                em.export_token_sds(records, path, **extra)
                with self.subTest(corpus=name):
                    self.assertEqual(fr.sds_records_digest(path), want)
            # ... and a different record is a different digest.
            other = records.copy()
            other[2, 3] += 1
            path = os.path.join(d, "other.sds")
            em.export_token_sds(other, path, soft=soft)
            self.assertNotEqual(fr.sds_records_digest(path), want)

    def test_records_match_the_exporters_rule(self):
        try:
            from tokenizers import Tokenizer, models, pre_tokenizers
        except ImportError:
            self.skipTest("needs tokenizers (tier 2)")
        # A whitespace tokenizer with a tiny vocabulary, written as the
        # tokenizer.json a checkpoint directory carries.
        vocab = {w: i for i, w in enumerate(["[UNK]", "a", "b", "c", "d"])}
        tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        with tempfile.TemporaryDirectory() as d:
            tok.save(os.path.join(d, "tokenizer.json"))
            text = os.path.join(d, "corpus.txt")
            with open(text, "w") as f:
                f.write("a b c d " * 8)  # 32 ids -> 7 records of 4 + remainder
            recs = fr.load_records(d, text, 3)
            self.assertEqual(recs.shape, (8, 4))
            self.assertEqual(recs[0].tolist(), [1, 2, 3, 4])
            self.assertEqual(recs.dtype, np.int64)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(fr.main(["records", d, text, "--seq-len", "3"]), 0)
            self.assertIn("8 records of 4 ids (7 train, 1 held out)", out.getvalue())


class TwinOptionsTest(unittest.TestCase):
    """The torch row's options for holding a SeeML row to the same
    parametrization and batch order (2026-12-01): on Qwen2.5-0.5B a 0.039-nat
    gap over three batch orders did not replicate over five more, and neither
    question it left — do SeeML's larger k/v adapters matter, does the order —
    could be run without them."""

    def test_the_seeml_order_is_the_oracles_feeder(self):
        sys.path.insert(0, os.path.join(REPO, "tool"))
        import frontier_exec as fe
        for n, seed in ((7, 0), (53, 7), (53, 43)):
            feeder = fe.Corpus.__new__(fe.Corpus)
            feeder.num_samples, feeder.cursor, feeder.order = n, 0, None
            feeder.enable_shuffle(seed)
            want = [feeder._next() for _ in range(3 * n + 2)]
            order = fr.seeml_order(n, seed)
            got = [next(order) for _ in range(3 * n + 2)]
            self.assertEqual(got, want)
            # an epoch is a permutation, and the next one is another
            self.assertEqual(sorted(got[:n]), list(range(n)))
            self.assertEqual(sorted(got[n:2 * n]), list(range(n)))
        a, b = fr.seeml_order(53, 7), fr.seeml_order(53, 43)
        self.assertNotEqual([next(a) for _ in range(53)],
                            [next(b) for _ in range(53)])

    def test_the_twin_start_values_are_the_compilers(self):
        # seeml_lora_a ports SeedPersistentImage. The words below are read
        # from a compiled Qwen2.5-0.5B plan's persistent image (--lora-seed
        # 42; adapters l0.wq, l0.w_down and w_head: first three elements and
        # the last); on 2026-12-01 the port matched that image and a
        # --lora-seed 43 one on all 169 adapters, every bit.
        if np is None:
            self.skipTest("needs numpy (tier 1)")
        golden = {(0, 896): (0xBC3B53E3, 0x3D422D01, 0x3B658975, 0x3D788B9F),
                  (6, 4864): (0xBC514213, 0x3A0310DD, 0xBCBB9949, 0x3B8E5139),
                  (168, 896): (0x3D24972C, 0xBC9EEDAD, 0xBC9182D2, 0x3CB85DF1)}
        for (index, k), words in golden.items():
            a = fr.seeml_lora_a(np, 42, index, k, 8)
            self.assertEqual(a.shape, (k, 8))
            self.assertEqual(a.dtype, np.float32)
            flat = a.reshape(-1).view(np.uint32)
            got = [int(flat[0]), int(flat[1]), int(flat[2]), int(flat[-1])]
            # numpy's log / cos may round the double differently from the
            # C library's: at most the f32's last bit.
            for g, w in zip(got, words):
                self.assertLessEqual(abs(g - w), 1)
        # one adapter per seed + index: the next seed's adapter 0 is this
        # seed's adapter 1
        self.assertTrue(np.array_equal(fr.seeml_lora_a(np, 43, 0, 16, 2),
                                       fr.seeml_lora_a(np, 42, 1, 16, 2)))
        # --lora-streams independent mixes the pair: the next seed's adapter
        # is no neighbour of this seed's. The keys are the ones the compiler's
        # AdapterStreamSeed is pinned to (update_passes_test.cc).
        self.assertEqual(fr.seeml_stream_key(42, 5), 47)
        self.assertEqual(fr.seeml_stream_key(42, 0, "independent"),
                         0x57E1FABA65107204)
        self.assertEqual(fr.seeml_stream_key(42, 1, "independent"),
                         0xFA4F945599F9054A)
        self.assertEqual(fr.seeml_stream_key(43, 0, "independent"),
                         0xD8005CDD08A0D146)
        self.assertFalse(np.array_equal(
            fr.seeml_lora_a(np, 43, 0, 16, 2, "independent"),
            fr.seeml_lora_a(np, 42, 1, 16, 2, "independent")))
        with self.assertRaises(ValueError):
            fr.seeml_stream_key(42, 0, "mixed")
        # the compiler's order: a block's seven, block by block, the head last
        self.assertEqual(fr.seeml_adapter_index(0, "q_proj", 24), 0)
        self.assertEqual(fr.seeml_adapter_index(0, "down_proj", 24), 6)
        self.assertEqual(fr.seeml_adapter_index(1, "k_proj", 24), 8)
        self.assertEqual(fr.seeml_adapter_index(0, "lm_head", 24), 168)

    def test_a_seeml_checkpoints_adapters_are_read_and_a_wrong_one_refused(self):
        # read_seeml_adapters: the persistent segment begins with the
        # adapters in order, A then B, and a checkpoint's payload is that
        # segment. A plan and its checkpoint are assembled here by hand (no
        # C++ tools): two adapters, optimizer state after them.
        if np is None:
            self.skipTest("needs numpy (tier 1)")
        from frontier_exec_test import assemble
        from seeml import formats
        shapes = [{"weight": "l0.wq", "k": 6, "m": 5, "rank": 2},
                  {"weight": "w_head", "k": 6, "m": 9, "rank": 2}]
        seed = 11
        a = [fr.seeml_lora_a(np, seed, i, d["k"], d["rank"])
             for i, d in enumerate(shapes)]
        b0 = [np.zeros((d["rank"], d["m"]), "<f4") for d in shapes]
        tail = np.arange(7, dtype="<f4").tobytes()  # moments, counters, ...

        def segment(bs):
            return b"".join(x.astype("<f4").tobytes()
                            for pair in zip(a, bs) for x in pair) + tail

        start = segment(b0)
        trained_a = [x + 0.5 for x in a]
        trained_b = [np.full_like(x, i + 1.25) for i, x in enumerate(b0)]
        trained = b"".join(x.astype("<f4").tobytes() for pair in
                           zip(trained_a, trained_b) for x in pair) + tail

        def checkpoint(path, payload, step=66, plan_hash=0, magic=formats.SEKP_MAGIC):
            head = formats.CKPT_HEADER.pack(magic, formats.SEKP_VERSION, plan_hash,
                                            step, len(start), 0)
            with open(path, "wb") as f:
                f.write(head.ljust(formats.SEKP_HEADER_BYTES, b"\0") + payload)

        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "update_plan.seeu"), "wb") as f:
                f.write(assemble(len(start) + 64, persistent=start))
            with open(os.path.join(d, "report.json"), "w") as f:
                json.dump({"adapters": shapes}, f)
            ck = os.path.join(d, "c.sekp")
            checkpoint(ck, trained)
            step, got = fr.read_seeml_adapters(np, d, ck, seed)
            self.assertEqual(step, 66)
            self.assertEqual(len(got), 2)
            for (ga, gb), wa, wb, shape in zip(got, trained_a, trained_b, shapes):
                self.assertEqual(ga.shape, (shape["k"], shape["rank"]))
                self.assertEqual(gb.shape, (shape["rank"], shape["m"]))
                self.assertTrue(np.array_equal(ga, wa.astype("<f4")))
                self.assertTrue(np.array_equal(gb, wb))

            def refused(**over):
                bad = os.path.join(d, "bad.sekp")
                payload = over.pop("payload", trained)
                checkpoint(bad, payload, **over)
                with self.assertRaises(SystemExit) as e:
                    fr.read_seeml_adapters(np, d, bad, over.pop("seed", seed))
                return str(e.exception)

            self.assertIn("not a SeeML checkpoint", refused(magic=1))
            self.assertIn("another plan", refused(plan_hash=7))
            self.assertIn("truncated payload", refused(payload=trained[:40]))
            # the layout is checked against the plan's own start image: the
            # wrong --lora-seed means the A at offset 0 is not this draw's
            with self.assertRaises(SystemExit) as e:
                fr.read_seeml_adapters(np, d, ck, seed + 100)
            self.assertIn("start image", str(e.exception))
            # ... and a report whose shapes put B where A's values are
            with open(os.path.join(d, "report.json"), "w") as f:
                json.dump({"adapters": [dict(shapes[0], k=5, m=6), shapes[1]]}, f)
            with self.assertRaises(SystemExit):
                fr.read_seeml_adapters(np, d, ck, seed)

    def test_q_and_k_adapters_change_column_order_between_the_stacks(self):
        # SeeML stores q_proj / k_proj output features in the rotary
        # table's interleaved order within a head (export_model.py's
        # _rope_interleave_order). Reading a checkpoint without this put
        # l10.wq 98 % away from its twin and the next batch's f64 loss 8e-3
        # off (2026-12-01); with it, 1e-5.
        if np is None:
            self.skipTest("needs numpy (tier 1)")
        import export_model as em
        d, heads = 8, 2
        b = np.arange(3 * heads * d, dtype=np.float32).reshape(3, heads * d)
        order = em._rope_interleave_order(d)
        for name in ("q_proj", "k_proj"):
            s_layout = fr.seeml_b_columns(np, name, b, d, to_seeml=True)
            for h in range(heads):  # SeeML column j of a head is HF column order[j]
                self.assertTrue(np.array_equal(
                    s_layout[:, h * d:(h + 1) * d], b[:, h * d + order]))
            self.assertTrue(np.array_equal(
                fr.seeml_b_columns(np, name, s_layout, d, to_seeml=False), b))
        for name in ("v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                     "lm_head"):
            self.assertIs(fr.seeml_b_columns(np, name, b, d, to_seeml=True), b)

    def test_eval_at_is_strict(self):
        self.assertEqual(fr.parse_eval_at("", 300), [])
        self.assertEqual(fr.parse_eval_at("200,100,100", 300), [100, 200])
        for bad in ("0", "300", "100,400", "x"):
            with self.assertRaises(SystemExit):
                fr.parse_eval_at(bad, 300)

    def test_the_torch_order_is_the_rule_it_replaced(self):
        # The loop this generator replaced: a randperm per epoch, reshuffled
        # when the next batch would not fit. Existing reports stay comparable.
        try:
            import torch
        except ImportError:
            self.skipTest("needs torch (tier 2)")
        n, batch, seed = 23, 4, 7
        gen = torch.Generator().manual_seed(seed)
        perm, cursor, want = torch.randperm(n, generator=gen).numpy(), 0, []
        for _ in range(17):
            if cursor + batch > n:
                perm, cursor = torch.randperm(n, generator=gen).numpy(), 0
            want.extend(int(j) for j in perm[cursor:cursor + batch])
            cursor += batch
        order = fr.torch_order(n, seed, batch)
        self.assertEqual([next(order) for _ in range(17 * batch)], want)

    def test_expanding_grouped_heads_changes_shapes_not_the_function(self):
        try:
            import torch
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError:
            self.skipTest("needs torch and transformers (tier 2)")
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=64, hidden_size=48, intermediate_size=96,
            num_hidden_layers=2, num_attention_heads=6, num_key_value_heads=2,
            max_position_embeddings=32, attention_bias=True,
            bos_token_id=None, eos_token_id=None, pad_token_id=None)
        model = LlamaForCausalLM(config).to(torch.float64).eval()
        ids = torch.randint(0, 64, (2, 11))
        with torch.no_grad():
            before = model(input_ids=ids, use_cache=False).logits
        self.assertEqual(fr.expand_kv_heads(model), 4)  # k and v, two layers
        with torch.no_grad():
            after = model(input_ids=ids, use_cache=False).logits
        self.assertLess((after - before).abs().max().item(), 1e-12)
        for layer in model.model.layers:
            attn = layer.self_attn
            self.assertEqual(attn.num_key_value_groups, 1)
            for proj in (attn.k_proj, attn.v_proj):
                self.assertEqual(tuple(proj.weight.shape), (48, 48))
                self.assertFalse(any(q.requires_grad for q in proj.parameters()))
        # already multi-head: nothing to do, and the second call says so
        self.assertEqual(fr.expand_kv_heads(model), 0)


class SynthTest(unittest.TestCase):
    def test_a_named_shape_is_one_reproducible_checkpoint(self):
        # F1 (#129): the dec_wide column needs a checkpoint every stack loads.
        # `synth` writes it: two runs give the same bytes (the tokenizer's
        # training and the seeded initialization are both deterministic),
        # the geometry is the shape's with the head tied and no k/v repeat,
        # the rotary base is stated where every reader looks for it, and the
        # records rule reads the corpus through the trained tokenizer.
        try:
            import tokenizers  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("needs torch, transformers and tokenizers (tier 2)")
        with tempfile.TemporaryDirectory() as d:
            corpus = os.path.join(d, "corpus.txt")
            with open(os.path.join(REPO, "docs", "usage.md"),
                      encoding="utf-8") as src, open(corpus, "w") as f:
                f.write(src.read())
            outs = []
            for run in range(2):
                out = os.path.join(d, f"m{run}")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(fr.main([
                        "synth", "--shape", "dec_wide", "--corpus", corpus,
                        "--out", out, "--vocab", "320", "--hidden", "32",
                        "--ffn", "64", "--layers", "1", "--heads", "4"]), 0)
                self.assertIn("frontier_run synth: dec_wide", buf.getvalue())
                outs.append(out)
            for name in ("tokenizer.json", "model.safetensors", "config.json"):
                self.assertEqual(fr.sha256_16(os.path.join(outs[0], name)),
                                 fr.sha256_16(os.path.join(outs[1], name)),
                                 name)
            self.assertEqual(fr.hf_geometry(outs[0]), {
                "layers": 1, "dim": 32, "heads": 4, "kv_heads": 4, "ffn": 64,
                "vocab": 320, "tied": True})
            with open(os.path.join(outs[0], "config.json")) as f:
                cfg = json.load(f)
            self.assertEqual(cfg["rope_theta"], fr.SYNTH_ROPE_THETA)
            self.assertEqual(cfg["model_type"], "llama")
            recs = fr.load_records(outs[0], corpus, 16)
            self.assertGreater(len(recs), 10)
            self.assertLess(int(recs.max()), 320)
            # The full dec_wide shape is the one F1's column is taken at.
            self.assertEqual(fr.SHAPES["dec_wide"], {
                "vocab": 4096, "hidden": 512, "ffn": 1024, "layers": 4,
                "heads": 8, "seq": 256})


class SoftLabelsTest(unittest.TestCase):
    """--soft-labels: the torch row trains a ctx-kl package's objective — the
    bucket KL against an SDS v4 corpus's sparse teacher — so a SeeML ctx-kl
    run and this row compare step by step. Its loss and autograd gradient
    are held to the oracle's reference (frontier_exec's ctx-kl forward and
    backward, float64) on a synthetic Llama's logits; a twin run's first
    loss and held-out loss are the oracle's on the batches SeeML's feeder
    serves. Tier 2 (torch, transformers, tokenizers)."""
    S, K, T = 8, 6, 1.25

    @classmethod
    def setUpClass(cls):
        try:
            import tokenizers  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("needs torch, transformers and tokenizers")
        import export_model as em
        cls.tmp = tempfile.mkdtemp(prefix="seeml-soft-labels-")
        cls.corpus = os.path.join(cls.tmp, "corpus.txt")
        with open(os.path.join(REPO, "docs", "usage.md"),
                  encoding="utf-8") as src, open(cls.corpus, "w") as f:
            f.write(src.read()[:20000])
        cls.model = os.path.join(cls.tmp, "m")
        with contextlib.redirect_stdout(io.StringIO()):
            assert fr.main(["synth", "--shape", "dec_wide", "--corpus",
                            cls.corpus, "--out", cls.model, "--vocab", "320",
                            "--hidden", "32", "--ffn", "64", "--layers", "1",
                            "--heads", "4"]) == 0
        cls.records = fr.load_records(cls.model, cls.corpus, cls.S)
        n, rows = len(cls.records), len(cls.records) * cls.S
        rng = np.random.default_rng(17)
        ids = np.argsort(rng.random((rows, 320)), axis=1)[:, :cls.K]
        w = rng.dirichlet(np.ones(cls.K + 1), rows)
        w[::5, cls.K] = 0.0   # no rest mass
        w[1::4, 3] = 0.0      # a zero slot
        w /= w.sum(axis=1, keepdims=True)
        cls.soft = os.path.join(cls.tmp, "soft.sds")
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(cls.records, cls.soft, soft=(
                ids.reshape(n, cls.S, cls.K), w[:, :cls.K].reshape(
                    n, cls.S, cls.K), w[:, cls.K].reshape(n, cls.S), cls.T))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def oracle(self, logits, ids, probs, rest, t):
        """(loss, dL/dlogits) of frontier_exec's ctx-kl pair in float64."""
        import frontier_exec as fx
        x = fx.NumpyBackend("float64")
        loss, q, _ = fx.ctx_kl_forward(x, x.host(logits), ids, probs, rest, t,
                                       t * t)
        return float(loss[0]), fx.ctx_kl_backward(
            x, q, ids, probs, rest, t, t * t, np.ones(1))

    def torch_side(self, logits, ids, probs, rest, t, dtype):
        import torch
        z = torch.tensor(logits, dtype=dtype, requires_grad=True)
        loss = fr.soft_bucket_kl(
            torch, z, torch.from_numpy(np.asarray(ids, np.int64)),
            torch.tensor(probs, dtype=dtype), torch.tensor(rest, dtype=dtype),
            t).mean()
        loss.backward()
        return loss.item(), z.grad.double().numpy()

    def base_logits(self, rows):
        import torch
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            self.model, dtype=torch.float64).eval()
        with torch.no_grad():
            out = model(input_ids=torch.from_numpy(
                self.records[rows, :self.S]), use_cache=False).logits
        return out.reshape(-1, out.shape[-1]).numpy()

    def test_the_loss_and_its_gradient_are_the_oracles(self):
        ids, probs, rest, t = fr.load_soft_labels(np, self.soft, self.records)
        self.assertEqual((ids.shape[-1], t), (self.K, self.T))
        rows = np.arange(3)
        logits = self.base_logits(rows)
        args = (ids[rows].reshape(-1, self.K), probs[rows].reshape(-1, self.K),
                rest[rows].reshape(-1), t)
        want, grad = self.oracle(logits, *args)
        self.assertGreater(want, 0.0)
        # Float64, the claim: the loss within 1e-6 relative, the gradient
        # within 1e-5 of its largest element (max |delta| / max |reference|).
        # And float32, the row's default loss dtype, at f32's own resolution.
        for dtype, loss_tol, grad_tol in (("float64", 1e-6, 1e-5),
                                          ("float32", 1e-5, 1e-4)):
            import torch
            got, g = self.torch_side(logits, *args, getattr(torch, dtype))
            with self.subTest(dtype=dtype):
                self.assertLess(abs(got - want) / want, loss_tol)
                self.assertLess(np.abs(g - grad).max() / np.abs(grad).max(),
                                grad_tol)

    def test_an_empty_rest_bucket_has_a_finite_gradient(self):
        # k = C (every class kept, r = 0): the masked logsumexp is over no
        # class, and neither its value nor its gradient may leak a NaN.
        rng = np.random.default_rng(4)
        logits = rng.standard_normal((5, 6)) * 3
        ids = np.argsort(rng.random((5, 6)), axis=1)
        probs = rng.dirichlet(np.ones(6), 5)
        probs[2, 1] = 0.0
        probs /= probs.sum(axis=1, keepdims=True)
        rest = np.zeros(5)
        want, grad = self.oracle(logits, ids, probs, rest, 0.75)
        import torch
        got, g = self.torch_side(logits, ids, probs, rest, 0.75, torch.float64)
        self.assertTrue(np.isfinite(g).all())
        self.assertLess(abs(got - want) / want, 1e-12)
        self.assertLess(np.abs(g - grad).max() / np.abs(grad).max(), 1e-12)

    def test_a_corpus_of_other_records_or_no_teacher_is_refused(self):
        import export_model as em
        with contextlib.redirect_stdout(io.StringIO()):
            plain = os.path.join(self.tmp, "plain.sds")
            em.export_token_sds(self.records, plain)
        with self.assertRaisesRegex(SystemExit, "carries no teacher"):
            fr.load_soft_labels(np, plain, self.records)
        other = self.records.copy()
        other[0, 0] = (other[0, 0] + 1) % 320
        with self.assertRaisesRegex(SystemExit, "other records"):
            fr.load_soft_labels(np, self.soft, other)
        with self.assertRaisesRegex(SystemExit, "other records"):
            fr.load_soft_labels(np, self.soft, self.records[:-1])

    def test_a_segment_masked_package_is_refused(self):
        # The lead's rule (round 2): --data lets --segment-mask auto mask the
        # attention of a ctx-kl package, and this row has no mask, so a
        # --seeml-package whose train program masks is not a twin.
        from frontier_exec_test import assemble
        for opcode, name in ((56, "attn.fwd.seg"),
                             (57, "attn.fwd.tiled.seg"), (1, None)):
            pkg = os.path.join(self.tmp, f"pkg{opcode}")
            os.makedirs(pkg, exist_ok=True)
            with open(os.path.join(pkg, "update_plan.seeu"), "wb") as f:
                f.write(assemble(256, train=[
                    (opcode, 0, (0, 64, 128, 192), (0, 0, 0))]))
            with self.subTest(opcode=opcode):
                if name is None:
                    fr.refuse_segment_mask(pkg)  # an unmasked plan passes
                    continue
                with self.assertRaisesRegex(SystemExit,
                                            f"{name}.*--segment-mask off"):
                    fr.refuse_segment_mask(pkg)
        # ... and the row runs the check before training anything.
        with self.assertRaisesRegex(SystemExit, "--segment-mask off"), \
                contextlib.redirect_stdout(io.StringIO()):
            fr.main(["torch", "--model-dir", self.model, "--corpus",
                     self.corpus, "--seq-len", str(self.S), "--steps", "1",
                     "--compile", "0", "--soft-labels", self.soft,
                     "--seeml-package", os.path.join(self.tmp, "pkg56"),
                     "--report", os.path.join(self.tmp, "never.json")])

    def package(self, name, scale=None, **header):
        """A hand-built package: a one-instruction plan with `header`'s
        fields, and a report whose one adapter was compiled at `scale`."""
        from frontier_exec_test import N, assemble
        pkg = os.path.join(self.tmp, name)
        os.makedirs(pkg, exist_ok=True)
        with open(os.path.join(pkg, "update_plan.seeu"), "wb") as f:
            f.write(assemble(64, train=[(19, 0, (0, 0, N, N), (4, 0, 0))],
                             **header))
        with open(os.path.join(pkg, "report.json"), "w") as f:
            json.dump({"adapters": [{"weight": "l0.wq", "scale": scale}]}, f)
        return pkg

    def test_a_package_that_compiled_its_own_split_is_refused(self):
        # docs/usage.md's own ctx-kl command compiles --val-frac 0.1: the
        # plan's held-out records are a seeded draw and this row's are the
        # tail, so the two train on different records.
        from seeml import formats
        own = self.package("own-split", data_flags=formats.DATA_FLAG_SPLIT,
                           val_frac_bits=formats.f32_bits(0.1))
        fr.refuse_compiled_split(self.package("tail-split"))
        with self.assertRaisesRegex(SystemExit, "its own held-out split"):
            fr.refuse_compiled_split(own)
        # ... and the row runs the check before training anything.
        with self.assertRaisesRegex(SystemExit, "its own held-out split"), \
                contextlib.redirect_stdout(io.StringIO()):
            fr.main(["torch", "--model-dir", self.model, "--corpus",
                     self.corpus, "--seq-len", str(self.S), "--steps", "1",
                     "--compile", "0", "--soft-labels", self.soft,
                     "--seeml-package", own, "--report",
                     os.path.join(self.tmp, "never.json")])

    def test_a_checkpoint_is_read_at_the_scale_it_was_compiled_with(self):
        # A and B alone do not say how large the update is: a package of
        # --lora-alpha 4 under this harness's default --alpha 16 once ran,
        # its first loss 1.1 % off.
        pkg = self.package("scaled", scale=0.5)
        fr.refuse_another_scale(pkg, 0.5)
        rounded = self.package("rs", scale=5.65685)  # as a report prints it
        fr.refuse_another_scale(rounded, 16 / 8 ** 0.5)
        with self.assertRaisesRegex(SystemExit, "l0.wq was compiled at scale "
                                    "0.5 and this row applies 2"):
            fr.refuse_another_scale(pkg, 2.0)
        # ... and the row compares them before it loads the model.
        real = fr.read_seeml_adapters
        fr.read_seeml_adapters = lambda *args: (4, [])
        try:
            with self.assertRaisesRegex(SystemExit, "compiled at scale 0.5"):
                fr.main(["torch", "--model-dir", "absent", "--corpus",
                         "absent", "--alpha", "16", "--rank", "8",
                         "--seeml-package", pkg, "--seeml-checkpoint",
                         "absent", "--report", "never.json"])
        finally:
            fr.read_seeml_adapters = real

    def test_a_twin_run_trains_the_objective_on_seemls_batches(self):
        # The twin options and the soft labels together: SeeML's start
        # values (B = 0, so step 1's logits are the base model's), its feeder
        # order and the k/v expansion. The first loss is then the oracle's
        # on the first batch SeeML's feeder serves, and the step-0 held-out
        # loss the oracle's over every held-out record — the soft block is
        # indexed with the records, not beside them.
        report = os.path.join(self.tmp, "torch.json")
        dumps = os.path.join(self.tmp, "dumps")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(fr.main([
                "torch", "--model-dir", self.model, "--corpus", self.corpus,
                "--seq-len", str(self.S), "--batch", "2", "--steps", "2",
                "--rank", "2", "--compile", "0", "--dtype", "f64",
                "--threads", "1", "--lora-init", "seeml", "--order", "seeml",
                "--expand-kv-heads", "--soft-labels", self.soft,
                "--dump-dir", dumps, "--dump-adapters-at", "1",
                "--report", report]), 0)
        with open(report) as f:
            r = json.load(f)
        self.assertEqual((r["config"]["objective"], r["config"]["soft_k"],
                          r["config"]["soft_temperature"]),
                         ("ctx-kl", self.K, self.T))
        self.assertTrue(os.path.isfile(os.path.join(dumps, "adapters_1.npz")))
        ids, probs, rest, t = fr.load_soft_labels(np, self.soft, self.records)
        train, val = fr.split_tail(self.records, 0.1)
        order = fr.seeml_order(len(train), 7)
        first = np.array([next(order), next(order)])

        def oracle_on(rows):
            return self.oracle(self.base_logits(rows),
                               ids[rows].reshape(-1, self.K),
                               probs[rows].reshape(-1, self.K),
                               rest[rows].reshape(-1), t)[0]
        self.assertLess(abs(r["loss_curve"][0] - oracle_on(first)) /
                        r["loss_curve"][0], 1e-9)
        held = np.arange(len(train), len(self.records))
        self.assertLess(abs(r["val_loss"][0] - oracle_on(held)) /
                        r["val_loss"][0], 1e-9)
        self.assertGreater(r["val_xent"][0], 0.0)


class GenerateTest(unittest.TestCase):
    """`generate`: a SeeML checkpoint's adapters merged into the Hugging Face
    model the package was imported from, end to end on the C++ tools. A
    synthetic Llama with grouped key/value heads and a tied head is
    imported, SeeML trains four steps and checkpoints the last; merged, the
    Hugging Face model scores the held-out records at the loss SeeML
    recorded for that state, and the saved model at the same loss. Tier 2
    (torch, transformers, tokenizers) and the built tools."""
    S, SEED = 8, 11

    @classmethod
    def setUpClass(cls):
        try:
            import tokenizers  # noqa: F401
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("needs torch, transformers and tokenizers")
        build = os.path.join(REPO, "build")
        cls.compiler = os.path.join(build, "seeml-update-compile")
        runner = os.path.join(build, "seeml-model-update")
        if not (os.path.isfile(cls.compiler) and os.path.isfile(runner)):
            raise unittest.SkipTest(
                "needs the built seeml-update-compile and seeml-model-update")
        import export_model as em
        cls.tmp = tempfile.mkdtemp(prefix="seeml-generate-")
        corpus = os.path.join(cls.tmp, "corpus.txt")
        with open(os.path.join(REPO, "docs", "usage.md"),
                  encoding="utf-8") as src, open(corpus, "w") as f:
            f.write(src.read()[:20000])
        cls.model = os.path.join(cls.tmp, "m")
        with contextlib.redirect_stdout(io.StringIO()):
            assert fr.main(["synth", "--shape", "dec_wide", "--corpus",
                            corpus, "--out", cls.model, "--vocab", "320",
                            "--hidden", "32", "--ffn", "64", "--layers", "2",
                            "--heads", "4", "--kv-heads", "2"]) == 0
        smf = os.path.join(cls.tmp, "m.smf")
        cls.records = fr.load_records(cls.model, corpus, cls.S)
        sds = os.path.join(cls.tmp, "corpus.sds")
        with contextlib.redirect_stdout(io.StringIO()):
            em.export_token_sds(cls.records, sds)
        cls.pkg = os.path.join(cls.tmp, "pkg")
        cls.ckpt = os.path.join(cls.tmp, "run.sekp")
        report = os.path.join(cls.tmp, "run.json")
        for cmd in (
                [sys.executable, os.path.join(REPO, "tool", "export_model.py"),
                 "--hf", cls.model, smf, "--seq-len", str(cls.S),
                 "--no-tokenizer"],
                [cls.compiler, "--source", smf, "--out", cls.pkg,
                 "--data-batch", str(2 * cls.S), "--loss", "xent",
                 "--lora-rank", "2", "--lora-alpha", "4", "--lr", "1e-2",
                 "--lr-schedule", "const", "--steps", "4", "--lora-seed",
                 str(cls.SEED), "--no-embed", "--report",
                 os.path.join(cls.pkg, "report.json")],
                # --eval-every 0 commits the last state, the one checkpointed
                # at the last step: the state generate merges.
                [runner, "--plan", os.path.join(cls.pkg, "update_plan.seeu"),
                 "--model", smf, "--data", sds, "--out",
                 os.path.join(cls.tmp, "out.smf"), "--val-frac", "0.1",
                 "--seed", "7", "--steps", "4", "--eval-every", "0",
                 "--checkpoint", cls.ckpt, "--checkpoint-every", "4",
                 "--report", report, "--force"]):
            done = subprocess.run(cmd, capture_output=True, text=True)
            if done.returncode != 0:
                raise AssertionError(f"{cmd[0]}: {done.stderr[-1500:]}")
        with open(report) as f:
            cls.seeml_val = json.load(f)["validation_loss"]

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def held_out(self, model):
        """The held-out records' mean next-token cross-entropy, as SeeML's
        eval program scores them (the positional tail split)."""
        import torch
        import torch.nn.functional as F
        _, val = fr.split_tail(self.records, 0.1)
        with torch.no_grad():
            logits = model(input_ids=torch.from_numpy(val[:, :-1]),
                           use_cache=False).logits
            return F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).double(),
                torch.from_numpy(val[:, 1:]).reshape(-1)).item()

    def base(self):
        import torch
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(
            self.model, dtype=torch.float64).eval()

    def test_the_merged_model_scores_what_seeml_recorded(self):
        import torch
        model = self.base()
        # The records and the split are SeeML's: the base model's loss is the
        # run's step-0 loss.
        self.assertLess(abs(self.held_out(model) - self.seeml_val[0]) /
                        self.seeml_val[0], 1e-6)
        step, merged = fr.merge_seeml_adapters(np, torch, model, self.pkg,
                                               self.ckpt, self.SEED)
        self.assertEqual((step, merged), (4, 15))  # 2 x 7 sites + the head
        self.assertLess(abs(self.held_out(model) - self.seeml_val[1]) /
                        self.seeml_val[1], 1e-6)
        # SeeML's shape: the key/value heads repeated, the head untied (its
        # adapter never reached the embedding).
        self.assertEqual(model.config.num_key_value_heads, 4)
        self.assertNotEqual(model.lm_head.weight.data_ptr(),
                            model.get_input_embeddings().weight.data_ptr())
        self.assertTrue(torch.equal(model.get_input_embeddings().weight,
                                    self.base().get_input_embeddings().weight))

    def test_generate_writes_a_model_any_stack_loads(self):
        import torch
        from transformers import AutoModelForCausalLM
        saved = os.path.join(self.tmp, "saved")
        report = os.path.join(self.tmp, "generate.json")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(fr.main([
                "generate", "--model-dir", self.model, "--seeml-package",
                self.pkg, "--seeml-checkpoint", self.ckpt, "--lora-seed",
                str(self.SEED), "--prompt", "The compiler",
                "--max-new-tokens", "6", "--dtype", "f64", "--save", saved,
                "--report", report]), 0)
        with open(report) as f:
            r = json.load(f)
        self.assertEqual((r["step"], r["adapters_merged"]), (4, 15))
        self.assertEqual(len(r["new_tokens"]), 6)
        self.assertTrue(out.getvalue().startswith("The compiler"))
        loaded = AutoModelForCausalLM.from_pretrained(
            saved, dtype=torch.float64).eval()
        self.assertEqual(loaded.config.num_key_value_heads, 4)
        self.assertLess(abs(self.held_out(loaded) - self.seeml_val[1]) /
                        self.seeml_val[1], 1e-6)

    def test_greedy_is_the_argmax_whatever_the_checkpoint_asks_of_sampling(
            self):
        """What a generation_config asks of sampling reaches
        model.generate() under do_sample=False as well — a repetition
        penalty of 1.1 read another text for 22 of 60 prompts; here a
        suppressed token, which changes the first token whatever the
        weights; the continuation here is the argmax of a full pass at
        every position, and ends at an end token."""
        import torch
        model = self.base()
        # A head of its own: the tied head of an untrained model repeats the
        # last token, and a loop that lost its place would read the same.
        torch.manual_seed(3)
        model.lm_head.weight = torch.nn.Parameter(
            torch.randn_like(model.lm_head.weight))
        ids = torch.from_numpy(self.records[:1, :self.S])
        want, seen = [], ids
        with torch.no_grad():
            for _ in range(12):
                logits = model(input_ids=seen, use_cache=False).logits
                want.append(int(logits[0, -1].argmax()))
                seen = torch.cat([seen, torch.tensor([want[-1:]])], dim=1)
        self.assertGreater(len(set(want)), 4)
        # (A penalty alone could change nothing where the argmax repeats no
        # token; a suppressed first choice changes the first token, always.)
        model.generation_config.repetition_penalty = 2.0
        model.generation_config.suppress_tokens = [want[0]]
        asked = model.generate(ids, attention_mask=torch.ones_like(ids),
                               do_sample=False, max_new_tokens=12,
                               pad_token_id=0)[0, self.S:].tolist()
        self.assertNotEqual(asked[0], want[0])  # what the config does to it
        self.assertEqual(fr.greedy(torch, model, ids, 12), want)
        self.assertEqual(fr.greedy(torch, model, ids, 0), [])
        end = want[3]
        for eos in (end, [end, 319]):
            model.generation_config.eos_token_id = eos
            self.assertEqual(fr.greedy(torch, model, ids, 12),
                             want[:want.index(end) + 1])

    def test_the_merged_model_never_replaces_its_base(self):
        link = os.path.join(self.tmp, "link-to-m")
        os.symlink(self.model, link)
        weights = os.path.join(self.model, "model.safetensors")
        with open(weights, "rb") as f:
            before = f.read()
        for save in (self.model, self.model + os.sep, link):
            with self.subTest(save=save), \
                    self.assertRaisesRegex(SystemExit, "replace the base"):
                fr.main(["generate", "--model-dir", self.model,
                         "--seeml-package", self.pkg, "--seeml-checkpoint",
                         self.ckpt, "--lora-seed", str(self.SEED), "--prompt",
                         "x", "--save", save])
        with open(weights, "rb") as f:
            self.assertEqual(f.read(), before)

    def test_a_package_without_its_report_is_refused_by_name(self):
        import shutil
        import torch
        bare = os.path.join(self.tmp, "bare")
        os.makedirs(bare, exist_ok=True)
        shutil.copy(os.path.join(self.pkg, "update_plan.seeu"), bare)
        with self.assertRaisesRegex(SystemExit, "has no report.json"):
            fr.merge_seeml_adapters(np, torch, self.base(), bare, self.ckpt,
                                    self.SEED)


class LossRuleTest(unittest.TestCase):
    """Rule 5 needs a number from every row it compares."""
    NAN = [float("nan"), float("nan")]

    def test_a_nan_step0_loss_is_a_refusal_naming_the_row(self):
        later = fr.parity_problems([a_row("torch.compile", "f32"),
                                    a_row("SeeML", "f32", val_loss=self.NAN)])
        self.assertEqual(len(later), 1, later)
        self.assertIn("SeeML / gpu / f32", later[0])
        self.assertIn("step-0 validation loss is nan", later[0])
        # A NaN on the first row is not the base the others answer to: the
        # rows that carry a number are compared with each other.
        base = fr.parity_problems([
            a_row("torch.compile", "f32", val_loss=self.NAN),
            a_row("MLX-LM LoRA", "bf16", val_loss=[1.0, 1.0]),
            a_row("SeeML", "f32", val_loss=[4.0, 4.0])])
        self.assertEqual(len(base), 2, base)
        self.assertIn("torch.compile / gpu / f32: step-0 validation loss "
                      "is nan", base[0])
        self.assertIn("SeeML / gpu / f32: step-0 validation loss 4.0000 vs "
                      "MLX-LM LoRA's 1.0000", base[1])
        # The runner writes a non-finite loss as JSON null.
        null = fr.parity_problems([a_row("torch.compile", "f32"),
                                   a_row("SeeML", "f32",
                                         val_loss=[None, None])])
        self.assertEqual(len(null), 1, null)
        self.assertIn("step-0 validation loss is None", null[0])
        # An int8 row's loss is exempt from the comparison, not from being
        # a number.
        self.assertEqual(len(fr.parity_problems([
            a_row("torch.compile", "f32"),
            a_row("SeeML", "f32 math, int8 base", val_loss=self.NAN)])), 1)

    def test_a_skip_eval_row_is_excluded_and_said_to_be(self):
        rows = [a_row("torch.compile", "f32", val_loss=self.NAN,
                      skip_eval=True),
                a_row("MLX-LM LoRA", "bf16"),
                a_row("SeeML", "f32", val_loss=[4.5800, 4.0])]
        self.assertEqual(fr.parity_problems(rows), [])
        notes = fr.loss_rule_exclusions(rows)
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("torch.compile / gpu / f32", notes[0])
        self.assertIn("excluded from the step-0 loss rule", notes[0])
        # Excluded, so not the base: the other rows still answer to each
        # other.
        rows[2]["val_loss"] = [1.0, 1.0]
        self.assertEqual(len(fr.parity_problems(rows)), 1)
        with tempfile.TemporaryDirectory() as d:
            rep = os.path.join(d, "report.json")
            rows[2]["val_loss"] = [4.5800, 4.0]
            with open(rep, "w") as f:
                json.dump({"schema": fr.REPORT_SCHEMA, "rows": rows}, f)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(fr.main(["check", rep]), 0)
            self.assertIn("NOTE torch.compile / gpu / f32", out.getvalue())


RUNNER = r"""#!/bin/sh
# A model_update that trains nothing: it logs the thread count it was
# handed and writes the report a run of --steps steps would.
echo "$SEEML_THREADS" >> "$(dirname "$0")/threads.log"
while [ $# -gt 0 ]; do
  case "$1" in --report) report="$2";; --steps) steps="$2";; esac
  shift
done
case "$steps" in 2) clock=100.0;; 6) clock=104.0;; *) clock=102.0;; esac
runtime='"runtime": {"measured_step_ms": '$clock'},'
[ -e "$(dirname "$0")/no_clock" ] && runtime=
loss='[2.0, 1.0]'
[ -e "$(dirname "$0")/null_loss" ] && loss='[null, null]'
life=
[ -e "$(dirname "$0")/lifecycle" ] && life='"lifecycle": {"wall_s": 0.5},'
echo "{$runtime $life \"validation_loss\": $loss}" > "$report"
"""


class SeemlRowTest(unittest.TestCase):
    """cmd_seeml over a stub runner: which threads the runner is handed and
    which clock the row's step_ms is, with no model and nothing timed —
    each run's wall time is `self.wall(steps)`."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name
        self.pkg = os.path.join(self.dir, "pkg")
        os.makedirs(self.pkg)
        runner = os.path.join(self.pkg, "model_update")
        with open(runner, "w") as f:
            f.write(RUNNER)
        os.chmod(runner, 0o755)
        with open(os.path.join(self.pkg, "report.json"), "w") as f:
            json.dump({"effective_batch": 512, "quantized_base": False,
                       "bf16_base": False, "seeml_version": "test",
                       "plan_version": 27, "plan_hash": "0", "adapters": [],
                       "arena_bytes": 0, "plan_bytes": 0}, f)
        self.data = os.path.join(self.dir, "corpus.sds")
        with open(self.data, "wb") as f:
            f.write(b"\0" * 64)
        saved = os.environ.pop("SEEML_THREADS", None)
        if saved is not None:
            self.addCleanup(os.environ.__setitem__, "SEEML_THREADS", saved)
        self.addCleanup(os.environ.pop, "SEEML_THREADS", None)
        self.wall = lambda steps: 1.0 + 0.2 * steps  # a 200 ms slope

        self.first_launch = 0.05  # the untimed --help launch's wall time

        def timed(cmd, env=None):
            if "--help" in cmd:
                return 0, "usage", self.first_launch, 0
            done = subprocess.run(cmd, env=dict(os.environ, **(env or {})),
                                  capture_output=True, text=True)
            steps = int(cmd[cmd.index("--steps") + 1])
            return done.returncode, done.stdout + done.stderr, self.wall(steps), 0
        patch = mock.patch.object(fr, "_timed", timed)
        patch.start()
        self.addCleanup(patch.stop)

    def row(self, *extra):
        """(the row, what the harness printed, the thread counts the runner
        was handed) of one `seeml` invocation: lo 2, hi 6, quality 9."""
        log = os.path.join(self.pkg, "threads.log")
        if os.path.exists(log):
            os.remove(log)
        rep = os.path.join(self.dir, "row.json")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(fr.main(
                ["seeml", "--package", self.pkg, "--model", "m.smf", "--data",
                 self.data, "--lo", "2", "--hi", "6", "--repeats", "1",
                 "--quality-steps", "9", "--report", rep, *extra]), 0)
        with open(rep) as f, open(log) as seen:
            return json.load(f), out.getvalue(), set(seen.read().split())

    def test_a_metal_row_carries_its_gpu_clock_and_each_run_its_own(self):
        # tool/seeml/gpu_state.py: each run's reading, and the row's merged
        # one; unavailable with a reason where IOReport is (a Linux runner).
        row, _, _ = self.row()
        self.assertEqual(len(row["runs"]), 3)
        for r in row["runs"]:
            self.assertIn("available", r["gpu_state"])
        self.assertEqual(row["gpu_state"]["runs"], 3)
        self.assertIn("available", row["gpu_state"])

    def test_a_slow_launch_is_taken_untimed_first_and_named_when_timed(self):
        # The first launch of a new executable (macOS scans it) is taken
        # before the timed runs and recorded; a timed run whose process
        # wall time exceeds the runner's own wall_s by over a second is a
        # warning, and each run carries its overhead.
        row, said, _ = self.row()
        self.assertEqual(row["first_launch_s"], 0.05)
        self.assertNotIn("first launch", said)
        self.assertTrue(all(r["launch_s"] is None for r in row["runs"]))
        self.first_launch = 6.7
        open(os.path.join(self.pkg, "lifecycle"), "w").close()
        row, said, _ = self.row()
        self.assertEqual(row["first_launch_s"], 6.7)
        self.assertIn("first launch took 6.7 s", said)
        # wall 1.0 + 0.2 steps against a lifecycle wall_s of 0.5: lo (2
        # steps) 0.9 s, hi (6) 1.7 s, quality (9) 2.3 s.
        self.assertEqual([round(r["launch_s"], 6) for r in row["runs"]],
                         [0.9, 1.7, 2.3])
        self.assertIn("the 6-step run spent 1.7 s", said)
        self.assertIn("the 9-step run spent 2.3 s", said)
        self.assertNotIn("the 2-step run", said)

    def test_launch_overhead_is_wall_less_the_runners_own(self):
        self.assertAlmostEqual(
            fr.launch_overhead_s(19.0, {"lifecycle": {"wall_s": 12.55}}),
            6.45)
        self.assertIsNone(fr.launch_overhead_s(19.0, {}))
        self.assertIsNone(fr.launch_overhead_s(19.0, None))
        self.assertIsNone(
            fr.launch_overhead_s(19.0, {"lifecycle": {"wall_s": None}}))

    def test_an_explicit_threads_wins_and_the_environment_is_the_default(self):
        os.environ["SEEML_THREADS"] = "3"
        row, _, seen = self.row()
        self.assertEqual((row["threads"], seen), (3, {"3"}))
        row, _, seen = self.row("--threads", "2")
        self.assertEqual((row["threads"], seen), (2, {"2"}))
        del os.environ["SEEML_THREADS"]
        row, _, seen = self.row()
        self.assertEqual((row["threads"], seen),
                         (os.cpu_count(), {str(os.cpu_count())}))
        # The torch row resolves the same way.
        torch_args = fr.build_parser().parse_args(
            ["torch", "--model-dir", "m", "--corpus", "c", "--report", "r"])
        os.environ["SEEML_THREADS"] = "3"
        self.assertEqual(fr.resolve_threads(torch_args.threads), 3)
        torch_args = fr.build_parser().parse_args(
            ["torch", "--model-dir", "m", "--corpus", "c", "--report", "r",
             "--threads", "2"])
        self.assertEqual(fr.resolve_threads(torch_args.threads), 2)
        # A count is a positive integer. The runner reads any other value
        # as "every core" and torch refuses it, so a zero on the row would
        # name a width neither system ran at: refused, flag or environment.
        for env in ("many", "0", "-2"):
            os.environ["SEEML_THREADS"] = env
            with self.assertRaises(SystemExit) as refused:
                fr.resolve_threads(None)
            self.assertIn(f"SEEML_THREADS={env!r} is not a thread count",
                          str(refused.exception))
            self.assertEqual(fr.resolve_threads(2), 2)  # the flag still wins
        for asked in (0, -2):
            with self.assertRaises(SystemExit) as refused:
                fr.resolve_threads(asked)
            self.assertIn(f"--threads {asked} is not a thread count",
                          str(refused.exception))

    def test_a_null_loss_reaches_the_parity_check_not_a_traceback(self):
        # The runner writes a non-finite loss as JSON null. The row's own
        # summary line used to format it as a float and die after the row
        # was written, so `matrix` saw a failed row and never reached the
        # parity check that refuses the row by name.
        with open(os.path.join(self.pkg, "null_loss"), "w"):
            pass
        row, said, _ = self.row()
        self.assertEqual(row["val_loss"], [None, None])
        self.assertIn("val not finite -> not finite", said)
        problems = fr.parity_problems([row])
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("SeeML / cpu / f32: step-0 validation loss is None",
                      problems[0])

    def test_the_step_is_the_runners_own_clock(self):
        # The runs report 100, 104 and 102 ms on their own clocks while
        # their wall times differ by 200 ms a step: the slope is recorded
        # and said to disagree, and it does not set step_ms.
        row, said, _ = self.row()
        self.assertEqual(row["step_ms"], 102.0)
        self.assertEqual(row["step_ms_source"], "runner clock")
        self.assertEqual(row["step_ms_clock"], [100.0, 104.0, 102.0])
        self.assertAlmostEqual(row["tokens_per_s"], 512 / 0.102)
        self.assertAlmostEqual(row["it_per_s"], 1 / 0.102)
        self.assertAlmostEqual(row["step_ms_slope"], 200.0)
        self.assertFalse(row["suspect"])
        self.assertIn("NOTE the steps-regression slope (200.0 ms) and the "
                      "runner's step clock (102.0 ms)", said)
        self.assertEqual(fr.parity_problems([row]), [])
        # Within 10 % the two agree and nothing is said.
        self.wall = lambda steps: 1.0 + 0.1 * steps
        row, said, _ = self.row()
        self.assertEqual(row["step_ms"], 102.0)
        self.assertAlmostEqual(row["step_ms_slope"], 100.0)
        self.assertNotIn("NOTE", said)
        # A slope that is not positive is the cross-check's finding, not
        # the row's: the clock still measured the steps.
        self.wall = lambda steps: 5.0 - 0.1 * steps
        row, said, _ = self.row()
        self.assertEqual(row["step_ms"], 102.0)
        self.assertFalse(row["suspect"])
        self.assertIn("NOTE the steps-regression slope (-100.0 ms)", said)

    def test_a_runner_without_a_step_clock_is_timed_by_the_slope(self):
        with open(os.path.join(self.pkg, "no_clock"), "w"):
            pass
        row, said, _ = self.row()
        self.assertEqual(row["step_ms_source"], "steps-regression")
        self.assertAlmostEqual(row["step_ms"], 200.0)
        self.assertEqual(row["step_ms"], row["step_ms_slope"])
        self.assertEqual(row["step_ms_clock"], [])
        self.assertFalse(row["suspect"])
        self.assertNotIn("NOTE", said)
        self.wall = lambda steps: 5.0 - 0.1 * steps
        row, said, _ = self.row()
        self.assertTrue(row["suspect"])
        self.assertIn("WARNING the steps-regression slope is not positive",
                      said)

    def test_a_run_with_no_slope_is_refused_before_anything_runs(self):
        # No repeat, or one step count for both ends, leaves the slope
        # nothing to be taken from: a usage refusal, where the median of no
        # slopes (or a division by zero steps) was a traceback after the
        # runs had been paid for.
        base = ["seeml", "--package", self.pkg, "--model", "m.smf", "--data",
                self.data, "--report", os.path.join(self.dir, "row.json")]
        for extra in (["--repeats", "0"], ["--lo", "6", "--hi", "6"]):
            with self.subTest(extra=extra):
                with self.assertRaises(SystemExit) as refused:
                    fr.main(base + extra)
                self.assertIn("gives no steps-regression slope",
                              str(refused.exception))
                self.assertFalse(os.path.exists(
                    os.path.join(self.pkg, "threads.log")))  # nothing ran

    def test_the_clocks_agreement_with_the_slope(self):
        self.assertEqual(fr.runner_step_ms([
            {"report": {"runtime": {"measured_step_ms": 228.0}}},
            {"report": {"runtime": {"measured_step_ms": 230.0}}},
            {"report": {"runtime": {}}}, {"report": {}}]), [228.0, 230.0])
        self.assertTrue(fr.clocks_disagree(144.0, 228.0))
        self.assertTrue(fr.clocks_disagree(481.0, 627.0))
        self.assertFalse(fr.clocks_disagree(638.5, 627.0))
        self.assertTrue(fr.clocks_disagree(-3.0, 627.0))


class CliTest(unittest.TestCase):
    def test_check_reads_a_matrix_report_and_refuses_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            rep = os.path.join(d, "report.json")
            rows = [a_row("torch.compile", "f32"),
                    a_row("MLX-LM LoRA", "f32", records_digest="other")]
            with open(rep, "w") as f:
                json.dump({"schema": fr.REPORT_SCHEMA, "rows": rows}, f)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(fr.main(["check", rep]), 3)
            self.assertIn("REFUSED", out.getvalue())
            with open(rep, "w") as f:
                json.dump({"schema": fr.REPORT_SCHEMA, "rows": rows[:1]}, f)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(fr.main(["check", rep]), 0)

    def test_unknown_subcommands_and_flags_are_hard_errors(self):
        for argv in (["frontier"], ["torch", "--model-dir", "x"], ["check"]):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    fr.main(argv)
            self.assertEqual(e.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
