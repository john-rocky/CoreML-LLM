import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import build_functiongemma_bundle
import build_gemma4_bundle
import generate_rope
from generate_rope import generate_rope_tables, proportional_inv_freq
from models.gemma4 import Gemma4Config, Gemma4Model
from remake_tables import remake


class Gemma4RoPETests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_gemma4_cli_matches_transformers(self):
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

        # The CLI must select Gemma 4's partial rotation even though the helper
        # defaults to full rotation for other callers.
        args = ["generate_rope.py", "--output", str(self.root), "--max-positions", "16"]
        with patch("sys.argv", args):
            generate_rope.main()

        rope = Gemma4TextRotaryEmbedding(Gemma4TextConfig())
        positions = torch.arange(16)[None, :]
        cos, sin = rope(torch.empty(1, dtype=torch.float16), positions, "full_attention")
        for name, expected in (("cos_full", cos), ("sin_full", sin)):
            saved = np.load(self.root / f"{name}.npy")
            self.assertEqual(saved.dtype, np.float16)
            np.testing.assert_array_equal(saved, expected[0].numpy())

    def test_generators(self):
        for params, count, scale in [({}, 256, 1), ({"partial_rotary_factor": 0.25}, 64, 1),
                                     ({"partial_rotary_factor": 0.5, "factor": 3}, 128, 3)]:
            cfg = {"rope_parameters": {"full_attention": params}}
            model = torch.nn.Module()
            Gemma4Model._build_rope_caches(model, Gemma4Config(context_length=2048, **cfg))
            build_gemma4_bundle._write_rope(self.root, cfg, 2048)
            inv = torch.zeros(256)
            inv[:count] = (1 / (1e6 ** (torch.arange(count).float() / 256))) / scale
            angles = torch.outer(torch.arange(4096).float(), inv).repeat(1, 2)
            for name, expected in [("cos_full", angles.cos()), ("sin_full", angles.sin())]:
                ref = expected.half().numpy()
                np.testing.assert_array_equal(getattr(model, name).numpy(), ref)
                np.testing.assert_array_equal(np.load(self.root / (name + ".npy")), ref)
        with self.assertRaises(ValueError):
            proportional_inv_freq(512, 1e6, factor=0)

    def test_unaffected(self):
        build_functiongemma_bundle._write_rope(self.root, {}, 2048)
        for kind, theta in [("sliding", 10000.), ("full", 1e6)]:
            inv = 1 / (theta ** (torch.arange(0, 256, 2).float() / 256))
            angles = torch.outer(torch.arange(4096).float(), inv).repeat(1, 2)
            for name, expected in [("cos", angles.cos()), ("sin", angles.sin())]:
                ref = expected.half().numpy().tobytes()
                self.assertEqual(np.load(self.root / f"{name}_{kind}.npy").tobytes(), ref)
                if kind == "sliding":
                    tables = generate_rope_tables(4096, full_partial_rotary_factor=0.25)
                    self.assertEqual(tables[f"{name}_sliding"].tobytes(), ref)

    def test_publish(self):
        old = generate_rope_tables(8192, full_partial_rotary_factor=1)
        a = old["sin_full"]
        a[2049, [3, 259]] = np.nextafter(a[2049, 3], np.float16(0))
        names = ("cos_full", "sin_full")
        for name in names:
            np.save(self.root / name, old[name])
        dest = self.root / "fixed"
        remake(self.root, dest, 8192)
        remake(dest, dest / "again", 8192)
        for name, identity in zip(names, (1, 0)):
            path = dest / (name + ".npy")
            fixed = np.load(path).reshape(-1, 2, 256)
            self.assertEqual(fixed[:, :, :64].tobytes(), old[name].reshape(-1, 2, 256)[:, :, :64].tobytes())
            self.assertTrue(np.all(fixed[:, :, 64:] == identity))
            self.assertEqual(path.read_bytes(), (dest / "again" / path.name).read_bytes())
        with self.assertRaises(FileExistsError):
            remake(self.root, dest, 8192)

    def test_reject(self):
        tables = generate_rope_tables(32, full_partial_rotary_factor=1)
        c, s = tables["cos_full"], tables["sin_full"]
        bad = c.copy()
        bad[21, [0, 256]] = 0
        for a, b in [(bad, s), (c, c), (c[:-1], s[:-1]), (c[None], s[None]),
                     (c.astype(">f2"), s), (c.astype("f4"), s.astype("f4")),
                     (np.asfortranarray(c), s)]:
            np.save(self.root / "cos_full", a)
            np.save(self.root / "sin_full", b)
            with self.assertRaises(ValueError):
                remake(self.root, self.root / "fixed", 32)


if __name__ == "__main__":
    unittest.main()
