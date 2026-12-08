# MoA baseline and paired statistics

This baseline adapts Feng et al. (2024) to the B3-Shared-v1 Qwen3-8B task.
Stage one uses the three verified and independently trained specialist LoRAs.
Stage two fits linear routers at every Transformer block and jointly updates
the specialist LoRAs. Training dispatches by source domain. The router reads
the last real prompt state, retains gradients into earlier trainable layers,
and averages the domain loss across blocks and examples. Inference routes an
answer-free prompt once, chooses the last router's expert, and prefills again
using that expert. The decoder and stopping policy are shared with the
original study. The comparison discloses exposure, trainable parameters,
adapter initialization, and both inference passes.

Run the independent entry point under the B3 AutoDL environment.

```bash
bash MoaServer.sh stats
bash MoaServer.sh probe
bash MoaServer.sh train
bash MoaServer.sh predict
```

The first command requires completed B6 with a sealed out-of-fold run. The
probe measures BF16 resources and verifies PEFT parity before a mixed optimizer
step and a two-pass prediction. Training starts in its own directory and uses
the fixed 300-step setting in `config/b3_moa.json`. Pass `--stop-after` to the
Python training CLI for recovery exercises. Prediction shards are atomic and
resumable. The stats CLI writes the row manifest, method records, pair
differences and summary tables. It preserves the eight R1C8 tests, the
General-only R2C9 primary test and the optional four MoA tests. Test data
require the separate study authorization.
