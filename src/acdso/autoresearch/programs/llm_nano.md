# ACDSO Autoresearch Charter: Portable Nano-LLM (val_bpb)

## Objective
Iteratively edit ONLY `experiment.py` (exporting `build_nano_config_and_model(context)`) to
minimize validation bits-per-byte (`val_bpb`) on a fixed wall-clock training budget using
portable PyTorch scaled dot-product attention (auto CPU / MPS / CUDA, zero FlashAttention-3 lock-in).

## Hard Invariants
- Respect the fixed inner training wall-clock budget and hard outer OS sandbox timeout.
- NaN or Inf training/validation loss triggers immediate fast-fail (`status=crash`).
- Never access the sealed final validation shard during training.
- Keep parameter count and peak memory strictly inside ACDSO's 5-bound production budget.
