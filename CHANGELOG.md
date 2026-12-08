# Changelog

All notable changes to EGMS-QA are documented here. The project follows
[Semantic Versioning](https://semver.org/).

## Unreleased

### Changed

- Documentation: EGMS Ortho points are now called measurement points (MPs)
  instead of persistent scatterers, since each Ortho MP is a 100 m grid cell
  averaged from ascending and descending Calibrated MPs. Affects the package
  description, the encoder README and docstring, and the dataset card on
  Hugging Face. No code or data changes.

## 1.0.1 - 2026-12-08

### Fixed

- Require Transformers 5.15 or later. In earlier versions, Qwen3.5 skips the
  attention mask in its linear-attention layers at batch size 1, which is how
  evaluation and `ask` generate answers. Withheld tile tokens were therefore
  not ignored as in batched training. Gemma, Llama, and Mistral are not
  affected.
- Corrected Qwen test results in `risenyard/egms-qa-translator`
  (`qwen/eval_results.json` and the model card): mean numeric R2 0.770
  (previously 0.727), mean categorical balanced accuracy 0.756 (previously
  0.728), refusal accuracy 1.000 (unchanged). The released weights are
  unchanged.

## 1.0.0 - 2026-09-12

### Added

- Self-contained encoder, QA-construction, and translator packages.
- Frozen 10,000-tile split and public data/checkpoint configurations.
- Definitions and implementations for 78 A/B/C/D/S/X tasks.
- Natural-language QA generation, extraction, training, and evaluation tools.
- Support for Qwen, Gemma, Llama, and Mistral host-model families.
- Structured Hugging Face dataset installer and SHA256 release audit.
- English and Chinese project documentation, isolated environment setup, and
  a runnable one-question example.
- Local tile/checkpoint inputs, resumable evaluation, and per-task result export.

### Release artifacts

- `risenyard/egms-qa-dataset`: QA, processed NPZ source tiles, token cache,
  labels, task tables, provenance, and integrity manifests.
- `risenyard/egms-qa-encoder`: frozen encoder checkpoint and normalization.
- `risenyard/egms-qa-translator`: four projector + LoRA translator checkpoints.

### Data terms

- EGMS-QA-created data and model artifacts: CC-BY-4.0.
- Copernicus-derived measurements: CLMS data policy with source,
  modification, and non-endorsement notices.
