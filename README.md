# learn2call

A customer-service agent for an online store, built on a small open model, and an
experiment to measure whether fine-tuning that model makes the agent better.

> **Status: early.** The plan is agreed, but the agent is not built yet.

## What it will do

A customer chats with the agent in plain language. The agent looks up their order, then
cancels, changes, returns or exchanges it by calling tools that update a fake store
database. **Code, not the model, makes sure nothing changes until the customer says yes.**

The full plan, including how the agent works and how it will be tested, is in
[docs/SPEC.md](docs/SPEC.md).

## Progress

| Phase | Goal | Status |
|---|---|---|
| 0. Clean start | Archive the old code and set up the new project | In progress |
| 1. Working agent | Complete a real exchange in the terminal | Not started |
| 2. Measure it | Score the agent on benchmark tasks | Not started |
| 3. Fine-tune | Compare the model before and after training | Not started |
| 4. Demo | Chat app and video | Not started |

## What's in the repo

```
docs/SPEC.md    the plan
archive/        the first version: a Phi-2 tool-call training pipeline, no longer maintained
```

## Credits

- [tau2-bench](https://github.com/sierra-research/tau2-bench) by Sierra (MIT): the store
  database, tools, policy and test tasks
- [APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) by Salesforce
  (CC BY-NC 4.0, non-commercial): the training conversations. They are not included here
