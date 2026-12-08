# Exp10 weighted-output evaluation

Use `scripts/evaluation/experiments/exp10_weighted_output.py` for a new weighted-output run. The historical Exp10 and Exp11 scripts used reference-based candidate selection. Their previously reported ensemble scores cannot serve as paired holdout results for this experiment.

## Data and comparisons

Supply a JSON manifest with a top-level `purpose` and `rows`. Set `purpose` to `evaluation` for the frozen, source-grouped cohort. Each row has string fields `id`, `group_id`, `split`, `domain`, and `input`. Use `train`, `validation`, or `test` for `split` and `text`, `image`, or `uml` for `domain`. Put equivalent requirements and augmentations from the same source in one group. Record the relationship between each selected checkpoint and the cohort. The program detects cross-split group IDs, equivalent raw inputs, and identical rendered prompts. Source-family assignment and exclusion from the experts' original training depend on the supplied data provenance.

Use separate development and test reference files. Each is a JSON object keyed by sample ID, with an `input_sha256` and a `reference` for each required sample. Compute `input_sha256` as the SHA-256 of `json.dumps(raw_input, ensure_ascii=False).encode('utf-8')`. The development file covers train and validation. The test file covers test only. Keep the test reference file separate until prediction ends.

All four methods use the same domain prompt, base model, named LoRA checkpoints, greedy token selection, and stop tokens per row.

- `hard_by_domain` uses the expert indicated by the input modality.
- `general_only` uses the General expert for the pooled cohort, as in Exp9's General-domain hard routing.
- `learned_top1` uses the highest-ranked expert from the fitted MLP.
- `weighted_top2` combines two experts at each token using the normalized router weights. Each expert keeps its own KV cache. Both read the same selected continuation.

Fit generates four single-expert outputs per development row and uses their ROUGE-L to train the existing MLP with soft targets. Validation chooses the MLP epoch and one of four fusion settings. The candidates are logit averaging with router temperatures 1, 0.5, and 2, plus probability averaging with temperature 1. Ties keep the first candidate in that order. The test compares the validation-selected Top-2 configuration to the three baselines. A failed expert aborts the affected batch and reports its IDs. Completed shards are reusable when the data, settings, and runtime match.

## Local and server runs

Run these commands from the maintenance repository. Install the GPU runtime described in `requirements.txt`; the run uses local Qwen3-8B and `checkpoints/lora_moe/{text,image,uml,general}_expert` by default. Override those roots using `--base` and `--adapters` when transferring the experiment. Fit and predict must use the same model files, precision, runtime, batch size, and token limits. Use one process per work directory.

```powershell
$experiment = 'scripts/evaluation/experiments/exp10_weighted_output.py'
$work = 'outputs/RevisionPrep/WeightedOutput/Diagnostic'
$manifest = Join-Path $work 'Manifest.json'
python $experiment make-diagnostic --work $work --manifest $manifest
python $experiment verify --work $work --manifest $manifest --batch-size 2 --max-new-tokens 16
python $experiment fit --work $work --manifest $manifest --references "$work/DevReferences.json" --max-new-tokens 32
python $experiment predict --work $work --manifest $manifest --max-new-tokens 32
python $experiment score --work $work --manifest $manifest --references "$work/TestReferences.json"
```

`make-diagnostic` draws distinct inputs from the historical General test split reconstructed with the repository loader. It is for local execution checks. `verify` compares generated token IDs to Transformers greedy generation at both weight endpoints and checks single versus batch equivalence for both fusion modes.

For a systematic run, supply the frozen evaluation manifest and its two reference files, use a fresh work directory, and start from `fit`. The default generated-token limit is 450 for every method and domain. The default prompt limit is 4096 tokens. Inputs exceeding that limit stop the run with an error, preserving the full prompt for the next attempt. Use the diagnostic to establish a safe batch size on the intended hardware.

```bash
experiment=scripts/evaluation/experiments/exp10_weighted_output.py
work=outputs/evaluations/experiments/exp10_weighted_output
manifest=inputs/WeightedOutput/Manifest.json
python "$experiment" fit --work "$work" --manifest "$manifest" --references inputs/WeightedOutput/DevReferences.json
python "$experiment" predict --work "$work" --manifest "$manifest"
python "$experiment" score --work "$work" --manifest "$manifest" --references inputs/WeightedOutput/TestReferences.json
```

`Fit.json` records weight digests, split sizes, run settings, validation scores, and the selected configuration. `RouterLabels.json` contains the ID-aligned development targets. `Predictions.json` contains each held-out continuation, stop reason, contributing experts, weights and generation time. `Scores.json` reports paired ROUGE-L, the repository's format check, and paired source-group bootstrap intervals. The score report includes routing time separately. Method generation time sums the measured batch wall times. Cached shards retain generation times from the runs that created them, so use a fresh work directory and benchmark controls if timing is a primary outcome.

## Domain-anchored fusion

`exp10_anchored_fusion.py` evaluates a fixed domain expert with General as its helper. The validation candidates are domain-only decoding, fixed 70:30 logit averaging, and anchored probability averaging with helper ceilings of 0.30 and 0.45. Every candidate uses the same input, domain prompt, token budget, and stop IDs.

Anchored averaging only considers tokens whose domain-expert probability is at least 10% of its largest next-token probability. The helper weight is its ceiling multiplied by one minus the difference between the domain expert's two largest token probabilities. The formula adapts the plausibility filter from Contrastive Decoding and the uncertainty-sensitive blending idea from AdaFuse. Both experts run at each fused step. [Contrastive Decoding](https://aclanthology.org/2023.acl-long.687/) · [AdaFuse](https://aclanthology.org/2026.acl-long.1974/)

The manifest requires `validation` and `test` rows. Fit chooses one always-fused configuration on the pooled validation set and one policy per domain. The domain policy can retain hard routing. Selection prefers policies that preserve the hard route's validation format and EOS counts, then maximizes mean ROUGE-L. The hard route wins ties for the domain policy. Predict reads the locked policy and manifest. Score reads the test references and reports sample-level differences, format passes, EOS counts, and the number of actual fusions.

```bash
experiment=scripts/evaluation/experiments/exp10_anchored_fusion.py
work=outputs/evaluations/experiments/exp10_anchored_fusion
manifest=inputs/AnchoredFusion/Manifest.json
python "$experiment" fit --work "$work" --manifest "$manifest" --references inputs/AnchoredFusion/ValidationReferences.json
python "$experiment" predict --work "$work" --manifest "$manifest"
python "$experiment" score --work "$work" --manifest "$manifest" --references inputs/AnchoredFusion/TestReferences.json
```

Pass the same `--base` and `--adapters` paths to fit and predict when weights are kept outside the working tree. Use the same runtime and batch settings for both stages. A local diagnostic cohort checks behavior and resource use with recovered assets. Formal quality comparisons need independent source groups and verified expert-training provenance.

For a second, fresh cohort, `confirm` uses the earlier validation and test results as two development folds. A domain keeps its fitted fusion policy only if both folds improve mean ROUGE-L and preserve hard routing's format and EOS counts. Other domains use hard routing. This is a domain-level rule for deciding when to defer to the baseline, following the general learning-to-defer setup. The confirmation manifest contains only `test` rows and excludes the inputs and source groups from both development folds. The confirmation reference file is supplied only to `score`. [Learning to Defer](https://proceedings.mlr.press/v119/mozannar20b.html)

```bash
confirmation=outputs/evaluations/experiments/exp10_anchored_confirmation
confirmation_manifest=inputs/AnchoredFusion/ConfirmationManifest.json
python "$experiment" confirm --work "$confirmation" --manifest "$confirmation_manifest" --development-run "$work" --development-manifest "$manifest"
python "$experiment" score --work "$confirmation" --manifest "$confirmation_manifest" --references inputs/AnchoredFusion/ConfirmationReferences.json
```

## Expert-specific prompts and selective token fusion

Add `--native` to both fit and predict to compare four candidates. They use hard routing, shared-prompt anchored averaging, anchored averaging with the General training-recipe template, and that same template with first-line protection and selective token weighting. The domain expert keeps its domain prompt. Each expert has its own prompt positions, attention mask, and KV cache, then sees the same generated token at every step.

The protected option decodes the first nonempty line with the domain expert. After that line, the helper contributes only when the domain probability margin is below 0.35 and the helper has a larger margin. The auxiliary coefficient is at most 0.45 and approaches zero as the domain margin approaches 0.35. The candidate mask still requires a plausible domain-expert token. It records the number of steps with a positive helper weight and the number of changed token choices. Both KV caches advance on every fused request. [SAFE](https://arxiv.org/abs/2510.15346) · [AdaFuse](https://aclanthology.org/2026.acl-long.1974/)

The `probe` stage reuses a prior scored cohort for development analysis. It requires a prior run whose always-fused control was `anchored_45`, generates the two expert-specific variants, and records the full comparison in `Probe.json`. The supplied model files, manifest, token limits, and batch size must match the control run.

```bash
probe=outputs/evaluations/experiments/exp10_native_probe
python "$experiment" probe --work "$probe" --manifest "$manifest" --development-run "$work" --references inputs/AnchoredFusion/TestReferences.json
```

## R2C9 fusion ablation

Generate fixed arms before supplying references. Use a separate work directory for
each checkpoint family and each timed run.

~~~bash
python "$experiment" ablate --work "$ablation" --manifest "$manifest" --split validation \
  --batch-size 1 --method hard --method anchored_45 --method shared_protected_45 \
  --method hard_repeat --method anchored_45_repeat --method shared_protected_45_repeat
python "$experiment" score-ablation --work "$ablation" --manifest "$manifest" \
  --references inputs/AnchoredFusion/ValidationReferences.json
~~~

- Use `shared_protected_45` with `anchored_45`, `native_45`, and
  `native_protected_45` to compare prompt and gate choices. `_repeat` is an
  independent control. It stops after the first detected repeated completed
  clause in `Things to Avoid:` and keeps the generated text. Reports separate
  this stop from EOS and maximum length.
- Compare `clause_fusion_45_repeat` with `clause_single_repeat` and `hard_repeat`.
  After the first nonempty line, the dual-expert arm considers one continuation
  per expert when the anchor's top-two probability gap is below 0.35 and expert
  top choices differ. Each expert scores the two short continuations from its own
  KV prefix. The decoder commits the winner by weighted mean token log
  probability, breaking ties in favor of the anchor candidate. Each draft ends
  at eight tokens, a clause delimiter, or EOS. The single-expert control considers
  up to four anchor continuations under the same confidence cutoff. Both have
  the same upper bound on branch token evaluations per triggered decision.
  The frequency of decisions and the total number of model calls can differ.
- `logit_45` and `logit_equal` average output logits of the same domain–General
  pair. `soft_merge_45` composes the same loaded adapters with the repository
  SoftRouter's PEFT linear strategy and runs one merged adapter per domain.
  Merge time is measured separately from generation. This arm measures a
  parameter composition baseline. Mixture-of-LoRAs and LoRAMoE require separate
  implementations and training.
- Pass the archived four-adapter directory to `--adapters` for a rank-64
  comparison. On a separate run, `--helper-adapter` substitutes a mixed-data
  adapter under the domain prompt. The run binding hashes the adapter files that
  were actually loaded.

The ablation report includes paired ROUGE-L, format, stop reasons, fusion
decisions, and forward work and time. For short-clause arms the counters are
low-confidence decisions, expert disagreements, and decisions selecting an
alternative candidate. For token arms they count individual token positions.
Read peak CUDA memory and timings from a fresh run, since completed generation
shards can be reused on retry. Measure model work with batch size one for
like-for-like per-request counts.

For the learned-routing comparison, run the weighted-output experiment's
`predict --r2c9-controls` after fitting its router. It adds equal and
routed logit fusion of the same Top-2 experts and scores both against the same
learned Top-1. Keep the domain-known hard route and General-only output as
separately identified baselines.

## B3-MBR-v1 diagnostic

Keep manifests, references, and result directories private. Use one process
per work directory. Provide local paths for Qwen3-8B and the archived rank-64
adapter family. Use the same domain-specific prompt for both experts.

~~~bash
experiment=scripts/evaluation/experiments/exp10_anchored_fusion.py
python "$experiment" mbr-predict --manifest "$manifest" --split validation \
  --work "$run" --base "$base" --adapters "$adapters" --device cuda \
  --precision nf4 --batch-size 1 --max-prompt-tokens 4096 --max-new-tokens 450
python "$experiment" mbr-score --manifest "$manifest" --split validation \
  --work "$run" --references "$references"
~~~

Use the selected split in both commands. The historical rank-64 replay uses
the test split and a 320-token limit. Prediction checks the full diagnostic
manifest and generates only the selected rows. Scoring opens the reference
file after verifying the frozen prediction ledger and matches reference
input digests. Use a new directory when changing the bound settings.

| Arm | Generation and selection |
| --- | --- |
| E0 | Existing hard route |
| E1 | Hard route with repeated-tail removal |
| E2 | Four domain-only slots and domain-weighted full-text MBR |
| E3 | The same four slots with joint expert weights |
| E4 | Two domain-only and two fused slots with joint weights and full-text MBR |
| E5 | E4 pool and weights with section-wise MBR |
| E6 | E5 ranking with an explicit FlowChart contradiction filter |
| E7 | One PEFT linear adapter blend at 55/45 |
| A-seg / A-seg-DG | E2 / E3 pool and weights with section-wise MBR |

The report also includes General-only and single-trajectory equal and
55/45 logit mixtures. The E7 and 55/45 logit arms share the new stop rule.
The first fused candidate protects the first Definition line and uses a
0.35 General weight afterward. The other uses 0.25 throughout. The two
fused candidates retain native stop tokens inside the domain plausibility
mask. Shared prompt caches are rolled back after each trajectory.

Identical visible candidates are counted once per pool. Each expert scores
the visible continuation under teacher forcing with unmasked token log
probabilities. Joint weighting uses a fixed General share of 0.35, followed
by softmax at temperature 1. MBR compares each candidate to all distinct
candidates, including itself. Section-wise MBR uses weights 0.45, 0.40, and
0.15 in section order. An unparseable candidate makes the whole pool use
full-text similarity. E6 uses only affirmative structured relation evidence
against a short allowlist of explicit global denials. Image word stems and
Text numeric strings are recorded for diagnosis.

Run.json binds the run identity and sealed files. Candidates.jsonl contains
slots, full rankings, filter evidence, and measured forward work.
Predictions.json records selected outputs. Scores.json contains paired row
and group statistics and diagnostic pool upper bounds. Report.md presents
the comparison. General is the combined diagnostic cohort, with an
equal-domain summary also available in Scores.json. Expert composition,
output-layer fusion, and changes in decode budget have distinct controls.

## B3 P0 token likelihood diagnostics

`exp10_fusion_probe.py` reads the sealed B3-MBR-v1 Development and Replay
runs and scores the exact visible continuations by teacher forcing. It processes
both candidate pools together and keeps slot provenance for duplicate texts.
It compares the domain adapter, General with the domain prompt, General with
the current General template, Unified with the domain prompt, and the
adapter-disabled base. It includes masked inputs and two controlled FlowChart
relation edits. The trace stage checks the original asset and prompt hashes,
seals all per-row shards, and has no reference input.

Use the local NF4 environment, the same base and archived four-adapter root as
B3-MBR-v1, the rank-64 Unified checkpoint, and a separate output directory.
From the B3 worktree, substitute the local asset paths in these commands.

```powershell
python scripts/evaluation/experiments/exp10_fusion_probe.py --weighted <WeightedOutput> --base <Qwen3-8B> --adapters <ArchivedLoraMoe> --unified <UnifiedExpert> --out <P0Run>
python scripts/evaluation/experiments/exp10_fusion_probe_analysis.py --weighted <WeightedOutput> --out <P0Run>
```

The second command verifies the ledger before opening the reference files.
It summarizes the full continuation, fixed template exclusions, and tokens
after the common prefix. It records local differences as diagnostics, with each
candidate conditioned on its own history. The two 3+1 pools use D0, D1, D2 and
one mixed candidate. Reporting both substitutions shows the effect of the
choice of mixed candidate. The two voting controls for pool B use the same
pool B mask for each scoring mode. Source preferences exclude exact texts
available from both domain and mixed trajectories.

The masked prompt changes the input context, so the likelihood difference
captures sensitivity to that change. It cannot establish factual correctness.
The General prompt uses the current repository template. Its exact historical
training revision remains unverified. The two cohorts are previously inspected
diagnostic cases. These comparisons do not select a policy or estimate
performance on unseen inputs.

## B3-Fusion-v2

Run the diagnostic from the B3 worktree with the local WeightedOutput Python
environment. Prediction starts with three historical checks and then processes
the nine development and twelve replay rows. Reuse the run name to resume
verified shards. Scoring requires both complete prediction ledgers.

```powershell
python scripts/evaluation/experiments/exp10_fusion_v2.py predict --maintenance ../Req2Inst-maintenance --run Run05 --verified-history-run Run03
python scripts/evaluation/experiments/exp10_fusion_v2.py score --maintenance ../Req2Inst-maintenance --run Run05
python -m unittest discover -s tests -p "test_mbr_fusion*.py"
```

The primary arm mixes domain and auxiliary logits 60:40 for at most 12 tokens
at a selected Definition or Emphasis position. The domain adapter then
continues, with up to 80 tokens to reach the comparison boundary. The four-slot
pool uses domain content likelihood and section-weighted minimum Bayes risk.
The single-expert local control scans the same sections using domain entropy.
Known-domain and historical learned routing have separate comparisons. The
historical router sees raw input. All generation arms within a comparison use
the same domain-format prompt.

Run.json binds the inputs, checkpoints, implementation and sealed shards.
Predictions record candidates, attempted branches, routing probabilities,
work counters and cache reuse. Scores.json and Comparison.json contain paired
reference scores. The development and replay rows are previously inspected
diagnostic inputs. The archived router has unresolved training-set lineage.

### Full input after Run04

Run04 used the historical 512-token raw router limit. Subsequent B3 v2
predictions pass the full raw input to the adapter-disabled Qwen backbone
and pool the final layer over every non-padding token. The generator receives
the complete rendered domain prompt. The model context reserves 450 tokens
for generation. Inputs exceeding available context fail explicitly. NF4
does not change this policy. The 4096 check on the v1 ledger verifies the
original cache settings only. The historical extractor default remains
available to other experiments.

Use a fresh run name for this policy. Run05 above is an example. New scores
go to MBR/v2/Comparisons/<run>/Comparison.json. The original Run04 report
remains at MBR/v2/Comparison.json. From this worktree, use the local
WeightedOutput environment to reproduce the separate input audit and
post-hoc candidate comparison.

```powershell
$w = "../Req2Inst-maintenance/outputs/RevisionPrep/WeightedOutput"
& "$w/Environment/Scripts/python.exe" "$w/MBR/v2/FullInput/audit.py"
& "$w/Environment/Scripts/python.exe" "$w/MBR/v2/FullInput/votes.py"
```
