
# B3-Shared-v1

Run `scripts/evaluation/experiments/exp10_shared_v1.py` from the repository root.
Use Python 3.12 with PyTorch, Transformers, PEFT, Accelerate, NumPy, pandas,
Pillow and rouge-score. BitsAndBytes is required for the archived NF4 smoke.
Optional BERTScore uses a local RoBERTa-large model. The handoff records the
verified versions and asset digests.

## Local stages

```powershell
$m = (Resolve-Path ../Req2Inst-maintenance).Path
$w = "$m/outputs/RevisionPrep/WeightedOutput"
$py = "$w/Environment/Scripts/python.exe"
$cli = "scripts/evaluation/experiments/exp10_shared_v1.py"
$run = "$w/SharedV1/Local01"
$base = "$m/base_models/qwen3-8B/Qwen/Qwen3-8B"
$tiny = "$w/TinyAssets/TinyQwen3"
# Set $source to the directory containing the author-provided ZIP and scripts.
& $py $cli audit --work "$w/SharedV1/Audit01" --maintenance $m --text-zip "$source/text.zip" --split-draft "$source/req2inst_source_split(1).py" --source-script "$source/generate_plantuml_usecases.py" --source-script "$source/generate_plantuml_flowcharts(1).py"
& $py $cli preflight --work $run --dataset "$run/Data/Candidate" --base $base
& $py $cli gpu-smoke --work $run --dataset "$run/Data/Candidate" --maintenance $m --base $base
```

If both KV caches exceed local memory, repeat the GPU command with
`--offload-kv`. This moves paired caches and the longest row's single-expert
cache to host memory by layer. The longest prompt is prefetched in 256-token
chunks into one continuous cache with the original token positions. Completed
shards are reused on resume.

The audit creates a provisional manifest, evidence for source grouping, folds
and separate input and reference files. General is the union of Text, Image
and UML within each partition. Preflight reads ExpertTrain and RoutingDev and
checks context with complete prompts and training targets. The GPU smoke uses
ExpertTrain only. It verifies the longest UML row at the model forward call
and exercises expert generation, the training-label interface and fusion.

## Synthetic CPU acceptance

```powershell
$smoke = "$run/Smoke03"
$env:B3_TEST_TMP = "$run/TestTemp"
New-Item -ItemType Directory -Force $env:B3_TEST_TMP | Out-Null
$env:TEMP = $env:B3_TEST_TMP
$env:TMP = $env:B3_TEST_TMP
$env:B3_TINY_ASSETS = "$w/TinyAssets"
foreach ($stage in @("fixture", "train", "columns", "route", "predict-dev", "predict-test", "score-dev", "score-test")) {
    & $py $cli $stage --work $smoke --base $tiny
    if ($LASTEXITCODE -ne 0) { throw "Smoke failed at $stage" }
}
& $py -m unittest discover -s tests -p "test_shared_v1.py" -v
& $py -m unittest discover -s tests -p "test_mbr_fusion*.py" -v
```

Smoke uses reduced rank, one epoch and a 16-token output cap. The
parameter-matched arm still equals the sum of the four expert adapters. The
nine development rows contain three independent folds. The nine test rows have
separate synthetic groups. These runs validate the engineering stages.

## Server handoff

Use an approved source-group manifest and a local approval JSON containing
`status` equal to `approved` and `manifest_sha256` equal to the approved
Manifest.json SHA-256. Keep FinalTest inputs and references separate from
expert and router training storage. Mount test inputs for prediction and test
references for scoring.

```bash
cli=scripts/evaluation/experiments/exp10_shared_v1.py
common=(--mode server --work "$run" --dataset "$dataset" --base "$base" --approval "$approval")
python "$cli" preflight --work "$run" --dataset "$dataset" --base "$base"
python "$cli" train "${common[@]}" --micro-batch 1
python "$cli" columns "${common[@]}"
python "$cli" route "${common[@]}"
python "$cli" predict-dev "${common[@]}"
python "$cli" score-dev "${common[@]}"
python "$cli" predict-test "${common[@]}"
python "$cli" score-test "${common[@]}" --bert-model "$roberta_large"
```

Review folded development results before running the approved test command.
Optional `--facts` reads a fact review JSON with `prediction_sha256` from
Seal.json and `rows` mapping row IDs to arm names and booleans for verified
critical errors. Review both primary arms on every test row for the quality
criterion. Without the local BERTScore assets, the report records semantic
metrics as unavailable and retains ROUGE and format measures.

Resume from the same work directory with identical code, inputs and
environment. Training resumes at the next unsealed adapter. Predictors resume
from the first missing verified shard. Router features are bound to the four
expert prediction columns and folds. An empty output prevents label creation.
To retry one, retain the failed attempt, start a separate columns attempt under
the same binding and copy only verified successful shards. Predictions record
arm outputs, routing and forward work. Scoring reads references after verifying
the seal and derives the four-expert reference upper bound there.

The legacy Exp10 Phase 2 output ensemble in exp10_advanced_routing.py and the
Exp11 ensemble ablation importing it in exp11_ablation_optimization.py both
contain reference-dependent selection paths. The Shared-v1 predictor uses its
own manifest and router. The historical router is used in GPU smoke only.
