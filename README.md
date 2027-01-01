# learn2call

A customer-service agent for an online store, built on a small open model, and an
experiment to measure whether fine-tuning that model makes the agent better.


## What it will do

A customer chats with the agent in plain language. The agent looks up their order, then
cancels, changes, returns or exchanges it by calling tools that update a fake store
database. **Code, not the model, makes sure nothing changes until the customer says yes.**

The full plan, including how the agent works and how it will be tested, is in
[docs/SPEC.md](docs/SPEC.md).


## What's in the repo

```
src/learn2call/ the agent
scripts/        one-time setup
tests/          automatic tests
docs/SPEC.md    the plan
archive/        the first version: a Phi-2 tool-call training pipeline, no longer maintained
```

## Running the tests

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these from the
repo folder. The first command downloads the fake store and is needed only once.

```bash
uv run --no-project scripts/get_store.py
uv run pytest
```

## Credits

- [tau2-bench](https://github.com/sierra-research/tau2-bench) by Sierra (MIT): the store
  database, tools, policy and test tasks
- [APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) by Salesforce
  (CC BY-NC 4.0, non-commercial): the training conversations. They are not included here
