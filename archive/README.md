# Archived: Phi-2 training pipeline

The first version of learn2call. It trains a small model to write a single tool call with
supervised fine-tuning (SFT), then refines it with reinforcement learning (GRPO).

It is kept for reference and is not maintained. The current project is described in
[docs/SPEC.md](../docs/SPEC.md).

## Why it was replaced

- **There is no agent.** It trains and scores tool calls, but nothing runs them.
- **The store policy is left out of the prompts**, so the model never sees rules such as
  "verify the customer first".
- **It learns only tool calls**, not when to ask a question or confirm a change.
- **Phi-2 is too small for the task.** It reads 2,048 tokens at most. About a quarter of
  the prompts are already cut to fit, and adding the policy would cut most of them.

## Status when archived

- Data preparation, SFT, GRPO and evaluation code are written. The GRPO loop was
  smoke-tested.
- The full training runs were never done, so **there are no results**.
- The GRPO reward can be gamed. In `src/rewards.py`, a made-up tool name still earns the
  format point, correct arguments earn points even for the wrong tool, and extra arguments
  cost nothing. Fix these before reusing it.

## Running it

Run everything from this folder, not the repo root:

```bash
cd archive
pip install -r requirements.txt
python src/data.py --splits train --val-ratio 0.05
```

The data is written to `archive/data/`, which git ignores. [docs/TRAINING.md](docs/TRAINING.md)
covers the rest.
