"""RI A4 (class P): --hf-parity measures the file the export wrote. Applies to a tree at origin/main
(46fd26c) and gives the three files of PR #289 (claude/ri-a4-file-parity, ea6d2ea), line for line. As
first committed here it was an earlier draft: its teeth test failed on the demo decoder and it left the
document out."""
def edit(path, old, new, count=1):
    s = open(path).read()
    if s.count(old) != count:  # not an assert: `python -O` strips those, and the edit would be skipped
        raise SystemExit(f"{path}: {old[:70]!r} occurs {s.count(old)} times, not {count}")
    open(path, 'w').write(s.replace(old, new))
E = 'tool/export_model.py'

edit(E,
'''# What --hf-parity accepts: max |Δ logits| within this fraction of
''',
'''def read_smf_graph(path: str):
    """A written SMF file as its own bytes state it: {"version", "input",
    "output", "seq_len", "tensors": {name: the float32 array of its dims,
    for every constant}, "ops": [dicts with the builder's keys]}. The
    product's reader is compiler/frontend/ingressor/model_reader.cc; this
    one exists so that --hf-parity measures the file an export wrote and
    not the arrays it was written from. The arrays are views of a
    read-only mapping of the file."""
    import mmap
    import numpy as np

    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < formats.SMF_PREAMBLE.size:
            raise ValueError(f"{path} is too short to be an SMF file")
        blob = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    at = [formats.SMF_PREAMBLE.size]

    def rd(fmt):
        st = struct.Struct("<" + fmt)
        if at[0] + st.size > size:
            raise ValueError(f"{path} ends inside its metadata")
        values = st.unpack_from(blob, at[0])
        at[0] += st.size
        return values if len(values) > 1 else values[0]

    def text():
        n = rd("H")
        if at[0] + n > size:
            raise ValueError(f"{path} ends inside its metadata")
        s = bytes(blob[at[0]:at[0] + n]).decode("utf-8")
        at[0] += n
        return s

    magic, version, n_tensors, n_ops = formats.SMF_PREAMBLE.unpack_from(blob, 0)
    if magic != SMF_MAGIC:
        raise ValueError(f"{path} is not an SMF file")
    if not 3 <= version <= SMF_VERSION:
        raise ValueError(f"{path} is SMF v{version}: this reader knows v3 "
                         f"to v{SMF_VERSION}")
    graph = {"version": version, "input": text(), "output": text(),
             "seq_len": rd("Q"), "tensors": {}, "ops": []}
    if version >= 7:
        rd("QQ")  # the tokenizer section's place and size
    for _ in range(n_tensors):
        name = text()
        rank, flags = rd("BB")
        dims = [rd("q") for _ in range(rank)]
        offset, nbytes = rd("QQ")
        if not flags & 1:
            continue
        count = 1
        for d in dims:
            count *= d
        if (not dims or min(dims) <= 0 or nbytes != 4 * count
                or offset + nbytes > size):
            raise ValueError(f"{path}: tensor '{name}' is not {dims} f32 "
                             "values inside the file")
        graph["tensors"][name] = np.frombuffer(blob, "<f4", count,
                                               offset).reshape(dims)
    for _ in range(n_ops):
        op = {"kind": rd("B"), "name": text()}
        op["inputs"] = [text() for _ in range(rd("B"))]
        op["output"] = text()
        op["attr0"] = rd("I")
        op["attr1"] = rd("I") if version >= 5 else 0
        op["attr2"] = rd("I") if version >= 6 else 0
        graph["ops"].append(op)
    return graph


def smf_decoder_logits(path: str, tokens):
    """float32 logits [B, S, V]: the forward of the FILE's own op list, each
    op in the arithmetic of reference_decoder_logits — RMSNorm at the op's
    eps, interleaved RoPE at the op's base by the kernel's frequency
    recurrence, causal softmax, SiLU. Where reference_decoder_logits runs
    the decoder the arrays describe, this runs the graph that was written:
    a base on the wrong op, an operand wired to the wrong value, an
    attribute that did not reach the file all show here and nowhere else
    (reviews 2026-11-25, 2026-12-21). An op the decoder import does not
    write is refused: no parity can be claimed over a graph this cannot
    run."""
    import numpy as np

    graph = read_smf_graph(path)
    tok = np.asarray(tokens)
    if tok.ndim != 2:
        raise ValueError("tokens are [B, S]")
    B, S = tok.shape
    if graph["seq_len"] and graph["seq_len"] != S:
        raise ValueError(f"{path} was written for sequences of "
                         f"{graph['seq_len']}, not {S}")

    def f32_of(bits, default):
        return struct.unpack("<f", struct.pack("<I", bits))[0] if bits else default

    rotations = {}

    def rotation(d, base):  # angle(s, c) = s * base^(-2c/d), as the kernel
        if (d, base) not in rotations:
            step = np.float32(base) ** np.float32(-2.0 / d)
            freq = np.empty(d // 2, np.float32)
            f = np.float32(1.0)
            for c in range(d // 2):
                freq[c] = f
                f = np.float32(f * step)
            theta = np.arange(S, dtype=np.float32)[:, None] * freq[None, :]
            rotations[d, base] = (np.cos(theta), np.sin(theta))
        return rotations[d, base]

    mask = np.triu(np.ones((S, S), dtype=bool), 1)
    env = dict(graph["tensors"])
    env[graph["input"]] = tok
    for op in graph["ops"]:
        for name in op["inputs"]:
            if name not in env:
                raise ValueError(f"{path}: op '{op['name']}' reads '{name}', "
                                 "which nothing before it produced")
        x = [env[name] for name in op["inputs"]]
        kind = op["kind"]
        if kind == OP_EMBEDDING:  # {tokens, table}
            y = np.asarray(x[1], np.float32)[x[0]]
        elif kind == OP_MATMUL:
            y = x[0] @ x[1]
        elif kind in (OP_ADDBIAS, OP_ADD):
            y = x[0] + x[1]
        elif kind == OP_SILU:
            y = x[0] / (1.0 + np.exp(-x[0]))
        elif kind == OP_MUL:
            y = x[0] * x[1]
        elif kind == OP_RMSNORM:  # {x, gain}
            eps = f32_of(op["attr2"], DEFAULT_NORM_EPS)
            rs = 1.0 / np.sqrt(np.mean(x[0].astype(np.float32) ** 2, axis=-1,
                                       keepdims=True) + np.float32(eps))
            y = (x[0] * rs * x[1]).astype(np.float32)
        elif kind == OP_ROPE:
            H = op["attr0"]
            d = x[0].shape[-1] // H
            cs, sn = rotation(d, f32_of(op["attr1"], DEFAULT_ROPE_BASE))
            v = x[0].reshape(B, S, H, d)
            a, b = v[..., 0::2], v[..., 1::2]
            c_, s_ = cs[None, :, None, :], sn[None, :, None, :]
            y = np.empty_like(v)
            y[..., 0::2] = a * c_ - b * s_
            y[..., 1::2] = a * s_ + b * c_
            y = y.reshape(B, S, H * d)
        elif kind == OP_ATTENTION:  # {q, k, v}, causal
            H = op["attr0"]
            d = x[0].shape[-1] // H
            qh, kh, vh = (z.reshape(B, S, H, d).transpose(0, 2, 1, 3)
                          for z in x)
            scores = (qh @ kh.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(d))
            scores = np.where(mask, np.float32(-np.inf), scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            p = np.exp(scores)
            p = p / p.sum(axis=-1, keepdims=True)
            y = (p @ vh).transpose(0, 2, 1, 3).reshape(B, S, H * d)
        else:
            raise ValueError(f"{path}: op '{op['name']}' is of kind {kind}, "
                             "which the decoder import does not write")
        env[op["output"]] = y
    if graph["output"] not in env:
        raise ValueError(f"{path}: no op produces the output "
                         f"'{graph['output']}'")
    return np.asarray(env[graph["output"]]).astype(np.float32)


# What --hf-parity accepts: max |Δ logits| within this fraction of
''')
edit(E,
'''def hf_parity(model_dir: str, conv: dict, batch: int = 2, seed: int = 0):
    """max |Δ logits| between the SeeML-semantics NumPy forward of the
    converted arrays and `transformers`' forward of the checkpoint on
    seeded random tokens. Needs torch + transformers (tier 2)."""
''',
'''def hf_parity(model_dir: str, smf_path: str, batch: int = 2, seed: int = 0):
    """(max |Δ logits|, max |logits|) between the forward of the SMF file
    the export wrote — its own op list, read back from its bytes
    (smf_decoder_logits) — and `transformers`' forward of the checkpoint,
    on seeded random tokens. Until 2026-12-22 the SeeML side was a forward
    of the converted arrays in memory: the figure was then recorded against
    the file's hash without the file having been read. Needs torch +
    transformers (tier 2)."""
''')
edit(E,
'''    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, conv["vocab"], (batch, conv["seq_len"]),
                          dtype=np.int64)
''',
'''    graph = read_smf_graph(smf_path)
    embed = [op for op in graph["ops"] if op["kind"] == OP_EMBEDDING]
    if len(embed) != 1 or not graph["seq_len"]:
        raise ValueError(f"{smf_path} is not a token decoder: --hf-parity "
                         "feeds token ids to one embedding, sequence by "
                         "sequence")
    vocab = graph["tensors"][embed[0]["inputs"][1]].shape[0]
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab, (batch, graph["seq_len"]), dtype=np.int64)
''')
edit(E,
'''    got = reference_decoder_logits(conv["embedding"], conv["blocks"],
                                   conv["head"], conv["num_heads"],
                                   conv["rope_base"], tokens,
                                   norm_eps=conv["norm_eps"])
    return float(np.max(np.abs(got - want))), float(np.max(np.abs(want)))
''',
'''    got = smf_decoder_logits(smf_path, tokens)
    return float(np.max(np.abs(got - want))), float(np.max(np.abs(want)))
''')
edit(E,
'''                delta, scale = hf_parity(args.hf[0], conv)
''',
'''                delta, scale = hf_parity(args.hf[0], args.hf[1])
''')
edit(E,
'''                print(f"hf parity: max |Δ logits| = {delta:.3g} "
                      f"(max |logits| {scale:.3g}) vs transformers",
                      file=sys.stderr)
''',
'''                print(f"hf parity: max |Δ logits| = {delta:.3g} "
                      f"(max |logits| {scale:.3g}), the written file's "
                      "graph vs transformers", file=sys.stderr)
''')
edit(E,
'''        `tokenizers` package), --hf-parity (max |Δ logits| of the SeeML
        forward vs transformers; needs torch + transformers), and
''',
'''        `tokenizers` package), --hf-parity (max |Δ logits| of the written
        file's own graph vs transformers; needs torch + transformers), and
''')
edit(E,
'''# The parity check (--hf-parity) runs the SeeML-semantics NumPy forward
# below against `transformers` when it is installed — a second, independent
# implementation of every op the compiled plan will execute.
''',
'''# The parity check (--hf-parity) reads the written file back and runs its
# op list in the SeeML-semantics NumPy arithmetic below (smf_decoder_logits)
# against `transformers` when it is installed — a second, independent
# implementation of every op the compiled plan will execute, over the graph
# the compiler will read.
''')
edit(E,
'''                        help="--hf only: after the export, compare the "
                             "SeeML-semantics NumPy forward against "
                             "transformers (needs torch + transformers); a "
''',
'''                        help="--hf only: after the export, compare the "
                             "forward of the written file's own op list, in "
                             "SeeML's arithmetic, against transformers "
                             "(needs torch + transformers); a "
''')
print("applied the product half")

T = 'test/tool/export_model_test.py'
edit(T,
'''    def test_streamed_file_equals_the_oracle_blob_and_serialize(self):''',
'''    def written(self, builder):
        d_ = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d_, True)
        path = os.path.join(d_, "m.smf")
        with open(path, "wb") as f:
            f.write(builder.serialize())
        return path

    def test_the_file_forward_is_the_array_forward_on_a_file_written_right(self):
        # --hf-parity measures the file an export wrote (reviews 2026-11-25
        # and 2026-12-21): its own op list, read back from its bytes. On a
        # file written right that is the array reference, bit for bit — the
        # same arithmetic over the same floats.
        tokens = np.random.default_rng(3).integers(0, 11, (3, 4))
        for base in (10000.0, 500000.0):
            _, emb, blocks, head = self.build(base)
            path = self.written(self.rebuild(emb, blocks, head, base))
            graph = em.read_smf_graph(path)
            self.assertEqual((graph["input"], graph["output"], graph["seq_len"]),
                             ("x", "logits", 4))
            self.assertTrue(np.array_equal(graph["tensors"]["emb"], emb))
            got = em.smf_decoder_logits(path, tokens)
            want = em.reference_decoder_logits(emb, blocks, head, 2, base, tokens)
            self.assertEqual(got.dtype, np.float32)
            self.assertTrue(np.array_equal(got, want))

    def test_the_file_forward_sees_a_graph_the_arrays_do_not_describe(self):
        # The arrays right, the graph written wrong: what a forward of the
        # arrays cannot see and a forward of the file must. Each of these is
        # a defect of emission, none of conversion, and each moves the
        # logits past the bound --hf-parity holds a delta to.
        base = 500000.0
        _, emb, blocks, head = self.build(base)
        # The demo's queries and keys are small, so its attention is almost
        # uniform and no rotation moves its logits past the bound (three of
        # the four defects below stay within it). Ten times larger, the
        # attention attends, as a trained model's does.
        blocks = [dict(b, wq=(b["wq"] * 10).astype(np.float32),
                       wk=(b["wk"] * 10).astype(np.float32)) for b in blocks]
        tokens = np.random.default_rng(3).integers(0, 11, (3, 4))
        want = em.reference_decoder_logits(emb, blocks, head, 2, base, tokens)
        scale = float(np.max(np.abs(want)))
        bound = em.HF_PARITY_RTOL * (1.0 + scale)

        def op(builder, name):
            return next(o for o in builder.ops if o["name"] == name)

        def another_base(b):  # the RoPE base that reached the file is not the model's
            for name in ("l0.rope_q", "l0.rope_k", "l1.rope_q", "l1.rope_k"):
                op(b, name)["attr1"] = em._rope_base_bits(7.0)

        def k_rotates_q(b):  # the key rotation reads the query
            op(b, "l0.rope_k")["inputs"] = ["l0.q"]

        def keys_and_queries_swapped(b):
            a = op(b, "l0.attn")
            a["inputs"] = [a["inputs"][1], a["inputs"][0], a["inputs"][2]]

        def the_gate_is_the_up_projection(b):
            op(b, "l1.mm_gate")["inputs"] = ["l1.n2", "l1.w_up"]

        for wrong in (another_base, k_rotates_q, keys_and_queries_swapped,
                      the_gate_is_the_up_projection):
            b = self.rebuild(emb, blocks, head, base)
            wrong(b)
            got = em.smf_decoder_logits(self.written(b), tokens)
            delta = float(np.max(np.abs(got - want)))
            self.assertIsNotNone(em.hf_parity_problem(delta, scale),
                                 (wrong.__name__, delta, scale))
            self.assertGreater(delta, 5 * bound, wrong.__name__)

    def test_the_file_reader_refuses_what_it_cannot_run(self):
        base = 10000.0
        _, emb, blocks, head = self.build(base)
        b = self.rebuild(emb, blocks, head, base)
        path = self.written(b)
        tokens = np.zeros((2, 4), np.int64)
        with self.assertRaisesRegex(ValueError, "sequences of 4, not 5"):
            em.smf_decoder_logits(path, np.zeros((2, 5), np.int64))
        b.ops[1]["kind"] = em.OP_RELU  # an op the decoder import never writes
        with self.assertRaisesRegex(ValueError, "does not write"):
            em.smf_decoder_logits(self.written(b), tokens)
        b = self.rebuild(emb, blocks, head, base)
        b.ops[3]["inputs"] = ["nowhere"] + b.ops[3]["inputs"][1:]
        with self.assertRaisesRegex(ValueError, "nothing before it produced"):
            em.smf_decoder_logits(self.written(b), tokens)
        with open(path, "rb") as f:
            blob = f.read()
        cut = os.path.join(os.path.dirname(path), "cut.smf")
        with open(cut, "wb") as f:
            f.write(blob[:40])
        with self.assertRaisesRegex(ValueError, "ends inside its metadata"):
            em.read_smf_graph(cut)
        with open(cut, "wb") as f:
            f.write(b"NOPE" + blob[4:])
        with self.assertRaisesRegex(ValueError, "not an SMF file"):
            em.read_smf_graph(cut)

    def test_streamed_file_equals_the_oracle_blob_and_serialize(self):''')
edit(T,
'''        config, tensors = em.load_hf_checkpoint(d)
        conv = em.hf_llama_to_seeml(config, tensors, seq_len=16)
        delta, scale = em.hf_parity(d, conv)
        self.assertLess(delta, 1e-4 * (1.0 + scale))
        self.assertIsNone(em.hf_parity_problem(delta, scale))
''',
'''        out = os.path.join(d, "m.smf")
        with contextlib.redirect_stdout(io.StringIO()), \\
                contextlib.redirect_stderr(io.StringIO()):
            em.export_hf_decoder(d, out, seq_len=16)
        delta, scale = em.hf_parity(d, out)
        self.assertLess(delta, 1e-4 * (1.0 + scale))
        self.assertIsNone(em.hf_parity_problem(delta, scale))

    def test_every_imported_shape_reproduces_transformers_through_its_file(self):
        # The file's graph, not the arrays: grouped and full heads, a tied
        # and an untied head, Qwen2's biases and epsilon, a non-default
        # RoPE base — each through the op list the export wrote.
        for cfg in (hf_tiny_config(),
                    hf_tiny_config(H=4, Hkv=4, tied=False, theta=500000.0),
                    hf_tiny_config(model_type="qwen2", eps=1e-6, theta=1e6,
                                   tied=False),
                    hf_tiny_config(model_type="qwen2", D=64, H=8, Hkv=2, F=40,
                                   eps=1e-6, theta=1e6)):
            d = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, d, True)
            write_hf_dir(d, cfg, hf_tiny_tensors(cfg, 11))
            out = os.path.join(d, "m.smf")
            with contextlib.redirect_stdout(io.StringIO()), \\
                    contextlib.redirect_stderr(io.StringIO()):
                em.export_hf_decoder(d, out, seq_len=8)
            delta, scale = em.hf_parity(d, out)
            self.assertIsNone(em.hf_parity_problem(delta, scale), cfg)
            self.assertLess(delta, 1e-4 * (1.0 + scale))

    def test_a_graph_written_wrong_is_not_parity(self):
        # The witness of 2026-12-22. The conversion is right and the RoPE
        # base that reaches the file is not the model's: a forward of the
        # converted arrays reproduces transformers to rounding, so the
        # report said parity had been checked — against a file whose forward
        # is another function. Measured on the file, it is refused.
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        cfg = hf_tiny_config(D=32, H=4, Hkv=2, F=48, L=2, V=40)
        write_hf_dir(d, cfg, hf_tiny_tensors(cfg, 9))
        out = os.path.join(d, "m.smf")
        real = em._rope_base_bits
        with mock.patch.object(em, "_rope_base_bits",
                               lambda base: real(base * 64.0)), \\
                contextlib.redirect_stdout(io.StringIO()), \\
                contextlib.redirect_stderr(io.StringIO()):
            em.export_hf_decoder(d, out, seq_len=16)
        delta, scale = em.hf_parity(d, out)
        why = em.hf_parity_problem(delta, scale)
        self.assertIsNotNone(why, (delta, scale))
        self.assertIn("does not reproduce transformers", why)
''')
print("applied the tests half")
edit(T,
'''import unittest
''',
'''import unittest
from unittest import mock
''')
print("mock imported")
edit('docs/usage.md',
'''and the parity checks run. The compiler holds both hashes to the ''',
'''and the parity checks run. `--hf-parity` is measured on the file itself: the import reads the SMF it wrote back, runs that file's own op list in SeeML's arithmetic, and compares the logits with `transformers`; a difference above 1e-3 × (1 + max |logits|) withdraws the export. The compiler holds both hashes to the ''')
print("applied the document")
