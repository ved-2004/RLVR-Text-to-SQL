# RLVR for Text-to-SQL

Post-training Qwen2.5-Coder with GRPO and an execution-verified reward, and measuring what reinforcement learning actually changes inside the model.

## Results

All numbers live in [report/main.pdf](report/main.pdf), generated from `results/modal/`. Do not copy them into this README.

1. The same GRPO recipe helps the 1.5B model much more than the 7B, in line with how much pass@1-to-pass@8 headroom each base model had.
2. At 1.5B, RL also changes how the model writes SQL (it drops `T1`/`T2` aliases for `table.column`), although the reward never mentions style.
3. The gap between single-database and test-suite accuracy stays roughly constant through training, so there is no clear sign of reward hacking.
4. At 1.5B the gain is spread over all layers and both attention and MLP. Copying GRPO's change on its most-changed neurons into the base model recovers little of it, and undoing that change in GRPO costs almost nothing (E5).
5. Both GRPO gains are significant in paired tests on the same dev questions. Most of what GRPO fixes at 1.5B the 7B already solves, and the 7B also solves a further tenth of dev that neither 1.5B model does, which is room for distillation.

## Caveats

One seed, one epoch, LoRA r=16, single-turn. pass@k uses a looser set-based check, so compare pass@k only to pass@k. ECE uses argmax-equals-gold-token, which the style shift contaminates. Treat it as suggestive.

## Setup

Qwen2.5-Coder-1.5B/7B-Instruct, TRL `GRPOTrainer`, LoRA r=16 and alpha=32 on all linear layers, 8 rollouts per prompt, lr 1e-5, beta 0.04, binary execution reward, and the full 7,000-example Spider train split. Training runs on Modal A100 with W&B logging. Evaluation generation uses vLLM.

## Reproduce

Run from the repository root with the Modal CLI installed and authenticated. Configure a Modal secret named `wandb` containing `WANDB_API_KEY`, following the training script's docstring. Keep the dataset archives in the parent workspace directory.

```sh
modal volume create spider-data
modal volume put spider-data ../spider_data.zip /spider_data.zip
modal volume put spider-data ../test_suite_database.zip /test_suite_database.zip
modal run modal/spider_eval_modal.py::setup_data
```

Select a scale and train. Set `scale=1.5` for the smaller model.

```sh
scale=7
base="Qwen/Qwen2.5-Coder-${scale}B-Instruct"
run="${scale}b-grpo-binary-7k"
modal run --detach modal/spider_grpo_modal.py::train --model-id "$base" --run-name "$run"
```

After training finishes, merge and evaluate both models. Training checkpoints are saved to the Modal volume and resumed when the same run name is reused.

```sh
modal run modal/spider_grpo_modal.py::merge --model-id "$base" --run-name "$run"
modal run modal/spider_eval_modal.py::evaluate --model-id "$base"
modal run modal/spider_eval_modal.py::evaluate --model-id "/data/merged/$run"
```

Run the token-role analysis (E1) and preference, calibration, and style analysis (E2) using the predictions generated on that volume.

```sh
modal run modal/e1_token_analysis.py::analyze \
  --base-id "$base" --rl-path "/data/merged/$run" --tag "${scale}b" \
  --pred-base "/data/pred_${base##*/}.txt" --pred-rl "/data/pred_$run.txt"
modal run modal/e2_preference_calibration.py::analyze \
  --base-id "$base" --rl-path "/data/merged/$run" --tag "${scale}b" \
  --pred-base "/data/pred_${base##*/}.txt" --pred-rl "/data/pred_$run.txt"
```

The report sources (LaTeX and the script that turns `results/modal/` into its numbers) are kept outside this repository. Only the built PDF is committed, at `report/main.pdf`.

## Files

- `modal/`: evaluation, checkpointed GRPO training, E1 token analysis, E2 preference/calibration, E3 style and sampling, E4 alias neurons, E5 copy/remove of GRPO's LoRA delta, `reeval_official.py` (CPU rescoring of stored predictions), and `per_question.py` (CPU per-question EX/TS/loose verdicts, paired McNemar tests, teacher-gap table). `run_experiments.sh` launches them by name (`bash modal/run_experiments.sh e5`).
- `report/`: the built `main.pdf` only.
- `results/modal/`: evaluation summaries and predictions by model, shared `gold.txt`, E1/E2 summaries (copied from the local `modal_pull/` export), E3–E5 results, the official-evaluator rescore, per-question verdicts with paired tests and the teacher-gap table (`perq/`), and GRPO training logs.
- `notebooks/legacy_colab/` and `results/legacy_colab/`: original notebooks and their outputs.

The old numbers in [notebooks/legacy_colab](notebooks/legacy_colab/) are superseded by [report/main.pdf](report/main.pdf). With the same model and prompts, the Colab base run gave different answers from the Modal run on 566 of 1,034 dev questions. We first blamed prompt truncation at 1,536 tokens, but no dev prompt exceeds 312 tokens, so that explanation was wrong and the cause is unknown (report, Table 4).

## Status

Paused on 2026-12-05. E3 (style and sampling), E4 (alias neurons) and E5 (copying and removing parts of GRPO's weight change) results are in the report. Open items, if the work is picked up again:

1. Trace why the official Spider evaluator scores every model lower than the test-suite evaluator on the same databases (report, Appendix B).
2. Recover the training seed from the saved training arguments on the Modal volume, and pin library versions in the training image.
3. Extend pass@k beyond k = 8, to test the sharpening reading at the scale Yue et al. use.
4. Make the reward's keyword filter match whole words, and check that every gold query earns reward 1 before training.
5. Distill the 7B GRPO model into the 1.5B, then run GRPO on the distilled student.
6. E5 follow-ups: score each E5 model with `per_question.py` for paired tests, and undo each layer group from GRPO. E4 steering needs smaller doses.
7. More seeds, then DAPO's dynamic sampling.

## References

- Spider: [Yu et al., 2018, arXiv:1809.08887](https://arxiv.org/abs/1809.08887).
- Test-suite accuracy: [Zhong, Yu & Klein, 2020, arXiv:2010.02840](https://arxiv.org/abs/2010.02840).
- GRPO: [Shao et al., 2024, arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
- [Yue et al., 2025, arXiv:2504.13837](https://arxiv.org/abs/2504.13837).
