"""CPU checks for the Gemma 4 model cache and the tables loaded by the Swift engine."""
import numpy as np
import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

import build_functiongemma_bundle
import build_gemma4_bundle
from generate_rope import generate_rope_tables
from models.gemma4 import Gemma4Config, Gemma4Model


@pytest.mark.parametrize("factor", [0.25, 0.5])
def test_gemma4_rope_matches_transformers(tmp_path, factor):
    config = Gemma4TextConfig()
    config.rope_parameters["full_attention"]["partial_rotary_factor"] = factor
    reference = Gemma4TextRotaryEmbedding(config)
    positions = torch.arange(16)[None, :]
    params = dict(rope_parameters=config.rope_parameters)
    model = Gemma4Model(Gemma4Config(
        **params, hidden_size=32, intermediate_size=64, num_attention_heads=2,
        num_hidden_layers=2, num_kv_shared_layers=0, hidden_size_per_layer_input=8,
        vocab_size=64, vocab_size_per_layer_input=64, state_length=8, context_length=8,
        layer_types=["sliding_attention", "full_attention"],
    ))
    build_gemma4_bundle._write_rope(str(tmp_path), params, ctx_length=8)
    for kind in ("full", "sliding"):
        cos, sin = reference(torch.empty(1, dtype=torch.float16), positions, kind + "_attention")
        for name, expected in ((f"cos_{kind}", cos[0]), (f"sin_{kind}", sin[0])):
            torch.testing.assert_close(getattr(model, name), expected)
            saved = np.load(tmp_path / f"{name}.npy", mmap_mode="r")
            np.testing.assert_array_equal(saved[:16], expected.numpy())


def test_default_tables_and_functiongemma(tmp_path):
    tables = generate_rope_tables(max_positions=2)
    # The two halves of a 512-wide head rotate in pairs.
    for half in (0, 256):
        np.testing.assert_array_equal(tables["sin_full"][1, half + 64:half + 256], 0)
        np.testing.assert_array_equal(tables["cos_full"][1, half + 64:half + 256], 1)

    # FunctionGemma is Gemma 3 and rotates all of its pairs.
    build_functiongemma_bundle._write_rope(str(tmp_path), {}, ctx_length=8)
    full = np.load(tmp_path / "sin_full.npy", mmap_mode="r")
    assert np.count_nonzero(full[1]) == 256
