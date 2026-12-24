"""A4's witness on the unmodified exporter: the conversion right, the RoPE base that reaches the file wrong.
main's --hf-parity compares transformers with a forward of the converted arrays, so it passes."""
import contextlib
import io
import os
import sys
import tempfile
from unittest import mock
sys.path.insert(0, "tool")
sys.path.insert(0, "test/tool")
import export_model as em
import export_model_test as t
d = tempfile.mkdtemp()
cfg = t.hf_tiny_config(D=32, H=4, Hkv=2, F=48, L=2, V=40)
t.write_hf_dir(d, cfg, t.hf_tiny_tensors(cfg, 9))
out = os.path.join(d, "m.smf")
real = em._rope_base_bits
with mock.patch.object(em, "_rope_base_bits", lambda base: real(base * 64.0)), \
        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    em.export_hf_decoder(d, out, seq_len=16)
config, tensors = em.load_hf_checkpoint(d)
conv = em.hf_llama_to_seeml(config, tensors, seq_len=16)
delta, scale = em.hf_parity(d, conv)
print(f"main: a file written with the RoPE base x 64 -> hf_parity delta {delta:.3g}, max |logits| {scale:.3g}: "
      f"{'PARITY (the defect)' if em.hf_parity_problem(delta, scale) is None else 'refused'}")
