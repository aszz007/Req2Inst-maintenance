# B3-Shared-v1 on AutoDL

Use the verified B6 handoff and the B3-Shared-v1 recipe. Agree on cloud
transfer, dataset use, budget and test access before the corresponding stage.

## Runtime and storage

Plan for one CUDA GPU with 48 GiB VRAM and native BF16, at least 8 CPU cores
and 32 GiB RAM. Allocate 60 GiB free on persistent data storage and 25 GiB free
for the Python environment and CUDA wheel installation. Use df -h to check
the actual mount. These are planning values. Run the BF16 probe before billing
time for the full run. The trainer uses one GPU.

| Item | B6 environment |
| --- | --- |
| Python and PyTorch | Python 3.12 and PyTorch 2.7.1 with CUDA 12.8 |
| Transformers, PEFT, Accelerate and scoring | Use the B6 requirements file |
| Pillow | Use the tested 13.0.0. The generic repository constraint is below 13 |
| NF4 and vision packages | Bitsandbytes is used in the Windows NF4 smoke. Neither the vision recognizer nor bitsandbytes is needed for server BF16 |
| RoBERTa-large | Use the local offline snapshot for scoring |

```bash
python3.12 -m venv "$disk/B3Env"
source "$disk/B3Env/bin/activate"
python -m pip install 'torch==2.7.1+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$repo/requirements-b3-autodl.txt"
python -m pip check
```

## Transfer and verify

Transfer Transfer.json, b3_autodl.py, Source.zip and TinyQwen3.zip. Transfer the dataset and
base model only within the approved scope. Qwen3-8B is staged as individual
files for resumable transfer. Keep the supplied layout and verify every file.
For SSH hosts with rsync use rsync -rt --partial with the verified endpoint.

TrainDev.zip contains manifest metadata, folds, ExpertTrain inputs and
references, and RoutingDev inputs. Extract DevReferences.zip after the
columns seal. Extract TestInputs.zip only for approved final prediction.
Keep real test references local.

Use the verified copy of b3_autodl.py from the handoff to verify and extract
Source.zip. Use the extracted copy for all subsequent steps.

```bash
python "$bootstrap" verify --transfer "$transfer/Transfer.json" Source --into "$repo"
cli="$repo/scripts/evaluation/experiments/b3_autodl.py"
python "$cli" environment --storage "$disk" --cuda
python "$cli" verify --transfer "$transfer/Transfer.json" Qwen3-8B
python "$cli" verify --transfer "$transfer/Transfer.json" TinyQwen3 --into "$disk/Assets"
python "$cli" verify --transfer "$transfer/Transfer.json" TrainDev --into "$dataset"
```

## Preflight and probe

Run the synthetic acceptance in a separate work directory.

```bash
smoke="$disk/B3Smoke"
for stage in fixture train columns route predict-dev score-dev predict-test score-test; do
  python "$cli" run "$stage" --smoke --work "$smoke" --dataset "$smoke/Dataset" --base "$disk/Assets/TinyQwen3" || exit 1
done
python "$cli" run preflight --work "$disk/B3Preflight" --dataset "$dataset" --base "$transfer/Qwen3-8B"
python "$cli" run probe --work "$disk/B3Probe01" --dataset "$dataset" --base "$transfer/Qwen3-8B"
```

Use ExpertTrain approved for the probe. The probe performs one r64 and one
r256 optimizer update on their longest applicable complete samples, uses
disposable adapters, measures the longest paired prompt and runs all 14 arms
for one row. It outputs elapsed time, forward work, and peak CUDA allocated
and reserved memory. It keeps development and test references unopened.
Temporary adapters are removed when the probe returns or raises. Preserve a
failed probe directory if a process is killed.

Estimate the paid run from the measured throughput and disk use. Scale
training by token exposures. Estimate the four-column and 14-arm phases
separately, accounting for sealed columns reused in development prediction.
The one-row cold probe provides an initial estimate.

## Approved stages and recovery

Use one writer per work directory and run stages sequentially. The approval
JSON must bind the exact manifest digest. For a transient interruption keep
the same code, data, runtime, GPU type, microbatch and work directory.

```bash
common=(--work "$run" --dataset "$dataset" --base "$transfer/Qwen3-8B" --approval "$approval")
python "$cli" run train "${common[@]}" --micro-batch 1 --checkpoint-every 25
python "$cli" run columns "${common[@]}"
# Check Columns/Seal.json before extracting DevReferences.
python "$cli" verify --transfer "$transfer/Transfer.json" DevReferences --into "$dataset"
python "$cli" run route "${common[@]}"
python "$cli" run predict-dev "${common[@]}"
python "$cli" run score-dev "${common[@]}"
# After test authorization.
python "$cli" verify --transfer "$transfer/Transfer.json" TestInputs --into "$dataset"
python "$cli" run predict-test "${common[@]}"
```

Training checkpoints include the adapter, optimizer, scheduler, RNG state and
cursor. Recovery verifies their binding and replays at most 24 completed steps
with the default 25-step interval. A finalized adapter has its own ledger.
Prediction resumes from verified shards. Keep any failing artifact for
inspection. Training initializes fresh weights for the formal run.

On the tested 24 GB RTX 4090 D, the optional answer-logits training path
retains the full decoder context and computes vocabulary logits for supervised
answer positions. The optimizer batch stays at 16. Use
`--answer-logits-only --micro-batch 2 --short-domain-micro-batch 4` for the
measured profile. Text and Image use microbatch 4. Other training arms use 2.
The longest matched-rank probe ran at microbatch 2 and exhausted memory at 4.
Preserve the original run when switching this configuration. Start a new
run with its own source fingerprint and adapter ledgers.

Verify the original SHA-256 values when copying FinalTest/Seal.json and
FinalTest/Predictions.json to the local run directory. Restore the approved
manifest and test inputs locally before adding the test references. Run
b3_autodl.py run score-test with the local --work, --dataset and --approval
paths. Add --bert-model for the offline RoBERTa-large snapshot. Scoring verifies
the seal and exact input/reference pairing.
