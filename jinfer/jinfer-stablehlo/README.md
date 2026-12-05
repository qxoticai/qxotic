# jinfer-stablehlo (experimental)

Exports jinfer language models as [StableHLO](https://github.com/openxla/stablehlo) programs with
`jota-stablehlo`, checks them against the Java models, and (later) runs them on StableHLO backends
(the `jota-stablehlo` interpreter, XLA through PJRT, IREE).

Standalone module: it is **not** listed in `jinfer/pom.xml`, and it changes no existing code.

```bash
# once, if jota-stablehlo is not in the local repository yet
mvn -f jota/pom.xml install -pl jota-stablehlo -am -DskipTests
# build and test this module
mvn -f jinfer/jinfer-stablehlo/pom.xml verify
```

## Packages

| package | contents |
|---|---|
| `build` | `HloModule`, `HloFunction`, `HloBuilder`: typed StableHLO construction (element-wise, shapes, `dot_general`, `reduce`, `gather`, top-k, `while`, `func.call`, argument aliasing) with eager shape checks |
| `nn` | LLM blocks, one per `jinfer-kernels` family: `Norm`, `Linear`, `Rope`, `Ffn`, `Attention`, `DeltaNet` |
| `program` | `ProgramManifest` (weight / state arguments, entry functions), `ExportedModel` (program + manifest, `write` as text and portable artifact) |
| `models.qwen35` | `Qwen35HloExporter`: Qwen3.5 text model (dense FFN, gated full attention, Gated DeltaNet), one `@forward_<T>` per batch size |

## Tests

- `HloBuilderTest`: every builder op verifies (`Verifier`), round-trips through pretty text,
  generic text and portable artifacts (1.0.0 and current), and is interpreted to known values.
- `NnParityTest`: each `nn` block against the kernel it mirrors on random inputs
  (`Norms.rmsnormRows`, `MatMul.gemm`, `RoPE.fill` + `applyNeox` / `applyInterleaved` with plain,
  partial and YaRN schedules, SwiGLU, `FlashAttention.causalPrefill` with the f16 KV cache over
  prefill + prefill + decode, sliding window against the definition).
- `Qwen35HloParityTest`: a tiny random Qwen3.5 (2 Gated DeltaNet + 2 full-attention layers) run by
  the Java model and by its export on the interpreter from the same weights; logits and every state
  tensor agree after a 5-token prefill and two steps (logits max abs err ≤ 1.5e-4). It sits in the
  model's package, in test sources only, to reach `Qwen35`'s package-private constructor and state.

## Notes

- `HloBuilder.topK` is a stable `stablehlo.sort` + `slice`: `chlo.top_k` has no VHLO form, so it
  cannot be written to a portable artifact (`topKChlo` emits it for text / XLA).
- `while` regions must not capture outer values (carry them as loop values); `whileLoop` checks it.
- `Attention.gqa` writes the cache with `dynamic_update_slice`, which clamps its start: callers keep
  `pos + rows ≤ contextCapacity`.
- RoPE schedules are reduced to frequencies `angles(1)` and `amplitude()`; YaRN is linear only up to
  float rounding (≈1e-5 relative on the rotated values).

Plans: `../../_arnaud/llm-to-stablehlo/TODO-qwen-to-stablehlo.md`,
`jinfer/_arnaud/TODO-stablehlo-module-api-and-impacts.md`, `../../_arnaud/llm-to-stablehlo/TODO-llm-to-stablehlo.md`.
