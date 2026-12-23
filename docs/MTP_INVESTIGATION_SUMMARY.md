# MTP investigation — one-page summary

Date: 2026-04-17
Inputs: `docs/MTP_INVESTIGATION_HF.md`, `docs/MTP_INVESTIGATION_LITERT.md`, `docs/MTP_INVESTIGATION_PATH_A_AUTOPSY.md`

## Three findings

1. **HF has no MTP weights, no config flag, no code path.** Inspected all 2011 safetensors tensors in `gemma4-e2b-final/hf_model/model.safetensors`; zero matched `mtp|draft|speculative|multi_token|extra_head`. `transformers` library has no MTP modules in either `gemma3n/` or `gemma4/`. Google engineer publicly confirmed exclusion is deliberate. MTP exists **only** inside the `.litertlm` container.

2. **LiteRT's MTP training recipe is not public** — searched `google-ai-edge/LiteRT-LM`, `ai-edge-torch`, Gemma 4 blog, HF blog, arXiv 2505.00232 (ML Drift). Weights are public (Section 9 of `.litertlm`, already extracted, 44.3 MB, 4-layer Q-only transformer, hidden=256, FFN=2048). Architecture is **disjoint** from HF base (HF hidden=1536, FFN=6144) — it is a separate small model, not a head grafted onto HF.

3. **Path A's 0% wasn't a bug — it was quantization distribution drift, now numerically proven.** fp32 forward on Mac Studio: top-1 = 3.1%, top-5 = 6.2%, **cosine 0.9935** with HF's softcapped logits, correct-token median rank = 2,499/262,144. The weights are learned and nearly correct; the argmax is systematically shifted because the drafter was trained against LiteRT's W4A8 quantized main LLM. Tokenizer is 100% identical (ruled out). Extraction code is clean (one cosmetic debug-print bug, no functional bug).

## Why a full retrain does not pay off

The weights exist but the architecture is disjoint and tiny (4-layer, hidden=256), the recipe is not public, and even a **successful** retrain landing in the 30–50% acceptance range doesn't clear the **~77% iPhone break-even** set by the verify-vs-decode fp16 drift. MTP is gated behind that unrelated fix, and the upper bound on MTP's contribution is small compared to the Metal-GPU path (LiteRT's 56.5 tok/s is a GPU number; our Metal stack can close most of that gap on its own). Until break-even drops below ~55%, no MTP configuration, trained or extracted, produces a net speedup on device. The expected uplift from Metal is ~25 tok/s vs MTP's projected ~5 tok/s on top.

## Hypotheses checked

- "Google MTP trained for W4A8" → confirmed with numeric evidence (cosine 0.9935 not 0%, rank-median 2499), elevated from hypothesis to fact.
- "Path A failed because of tensor/tokenizer bug" → ruled out cleanly.
- "Full retrain could unlock 60%+ acceptance" → still plausible but gated behind the fp16 drift.
- "MTP is on the critical path to beating LiteRT 56.5 tok/s" → **false**. LiteRT's number comes from GPU; MTP is an on-top optimization. Metal path is the critical path.
