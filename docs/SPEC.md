# learn2call: project spec

**Status:** proposed. Merging the pull request that adds this file approves it. No code
changes start before then.  
**Last updated:** 2027-01-01

## 1. What we are building

A customer-service agent for an online store. A customer chats with it, and it looks up
orders, exchanges or returns items, and changes pending orders by calling tools that
update a real (fake-data) database. It never changes anything until the customer says yes.

We then fine-tune the small open model behind the agent and measure, on tasks it has
never seen, whether the training helped.

**What it should prove:** I can build a working agent, measure it honestly, and improve
the model underneath it.

### In scope for v1

- Retail only: look up orders, cancel, modify, return, exchange, change address
- An agent loop in LangGraph, with a confirmation step enforced by code
- A repeatable benchmark score, before and after fine-tuning
- A Streamlit chat demo that runs locally, plus a recorded video

### Out of scope for v1

| Item | When |
|---|---|
| Airline (modify reservations) | First thing after v1 |
| Reinforcement learning (GRPO) | Only if fine-tuning leaves a clear gap |
| MCP server for the retail tools | Stretch goal after v1 |
| Public hosted demo, real customer data, payments | Not planned |

## 2. Decisions made

| Topic | Decision |
|---|---|
| Main goal | Agent plus fine-tuning |
| Demo | Recorded video, and runs locally |
| Environment | Reuse the tau2-bench retail tools, database, policy and tasks (MIT license), with credit |
| Framework / interface | LangGraph / Streamlit |
| Model | Qwen3.5-9B (Apache 2.0), replacing Phi-2. It is the newest Qwen model small enough for our budget, and hosted APIs offer it |
| GPU | One rented 48 GB card on RunPod: RTX A6000, or A40 if none is free. The timed test in PR 15 confirms it |
| Who writes the code | Claude writes it. The agent loop and confirmation step get the most explanation |
| Way of working | Small, documented PRs. No deadline |
| Budget | Aim for about $15 in total. Never above $20 |
| If fine-tuning does not help | Publish that result anyway |
| Repo name | Stays `learn2call` |
| Old code | The whole Phi-2 and RL pipeline moves to `archive/`, because the RL files import the rest |
| Confirmation step | Strict: every change needs its own yes. Revisit with the PR 11 measurements |
| License | None for now |
| Claude skills | Cody writes them, with Claude's guidance |

## 3. What we checked first

Measured on 2027-01-01 against this repo's data and tau2-bench v2.0.0.

| Finding | What we do about it |
|---|---|
| The dataset has the same retail tools as the benchmark, except it adds `think` and lacks `get_item_details` | Remove `think` calls from training. Report how often the agent needs `get_item_details` |
| **Training data overlaps the test.** 88 of our 90 test tasks (section 5) involve an order that appears in our data, and 15 share an identical database change | Drop every conversation that mentions a test task's customer or order |
| 175 retail conversations call a tool that does not exist | Drop those too. After both steps, 2,762 of 3,411 conversations remain |
| Returns (87 calls) and cancellations (70) are rare in what remains, but common in the test (29 and 17) | Report scores by action type. Decide in PR 12 whether to show the model these examples more often |
| A full conversation with policy and tools is about 6,600 tokens, and about 9,500 at most (estimated with Phi-2's tokenizer) | Train at up to 10,240 tokens. Recount with Qwen's tokenizer first |
| [Unsloth advises against 4-bit training](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md) for Qwen3.5, and 16-bit needs about 22 GB for 9B | Use 16-bit LoRA on a 48 GB GPU, not a 24 GB one |
| tau2-bench needs Python 3.12 or 3.13. This PC has 3.11 | Use `uv`, which installs the right Python for this project only |

## 4. How the agent works

This is the part to understand best. Everything else supports it.

### 4.1 The loop

A model can only write text. It cannot look anything up or change anything. The loop is
the code around it that turns its requests into actions.

```mermaid
flowchart TD
    C["Customer message"] --> M["Step 1: Model decides"]
    M -->|plain reply| R["Show reply, wait for customer"]
    M -->|tool request| G{"Step 2: Confirmation check"}
    G -->|read-only tool| T["Step 3: Run tool"]
    G -->|changes the database| A["Ask customer: yes or no?"]
    A -->|yes| T
    A -->|anything else| M
    T -->|result added to the conversation| M
```

1. **Model decides.** It gets the policy, the tool list and the conversation so far. It
   returns either a reply or one tool request.
2. **Confirmation check.** Code, not the model, decides whether that request may run.
3. **Run tool.** The result is added to the conversation and the model decides again.

It stops when the model replies to the customer, or after a fixed number of steps, so a
confused model cannot loop forever.

**State** is what the loop remembers between steps: the messages, the change waiting for
approval (if any), and the step count.

### 4.2 The confirmation step

The policy tells the model to get a yes before changing anything. That is only an
instruction, and a model can ignore it. So we enforce it in code.

**The rule:** a tool that changes the database runs only if the customer was shown that
exact change and answered yes to it.

1. The model requests a change, such as `exchange_delivered_order_items`.
2. The code does not run it. It saves the exact tool and arguments as *pending*.
3. The code, not the model, writes the summary the customer sees. The model therefore
   cannot describe one change and make another.
4. If the customer says yes, the saved request runs exactly as shown, once.
5. Anything else cancels it, and the customer's message goes back to the model.

| Customer says | What happens |
|---|---|
| "Yes" | Runs the saved change |
| "No" | Cancelled. Nothing changes |
| "Yes, but make it the blue one" | Cancelled. The model proposes a new change, which needs its own yes |
| "What's the price difference?" | Cancelled. The model answers, then may propose again |
| A second "yes" later | Nothing is pending, so nothing runs |

Unclear answers count as no. Asking twice is annoying, but changing the wrong order is worse.

**Known cost:** the policy already tells the model to ask, so a customer may be asked
twice. We measure the benchmark with this step on and off to see what it costs.

### 4.3 Example

| Step | Who | What |
|---|---|---|
| 1 | Customer | "I'd like to exchange the helmet in order #W9045919. I'm fatima.brown7817@example.com" |
| 2 | Model | requests `find_user_id_by_email`. Read-only, so it runs |
| 3 | Model | requests `get_order_details`, then `get_product_details`. Both run |
| 4 | Model | "The blue, medium, high-ventilation helmet is available. Shall I exchange it?" |
| 5 | Customer | "Yes please" |
| 6 | Model | requests `exchange_delivered_order_items`. **Held as pending** |
| 7 | Code | "Exchange helmet 1719127154 for (new item) on order #W9045919. Yes or no?" |
| 8 | Customer | "Yes". The saved request runs and the database changes |
| 9 | Model | "Done. You'll get an email with return instructions." |

Steps 4 and 7 are the double ask described above.

### 4.4 One agent, two places

The demo and the benchmark must run the same agent, or the score says nothing about the
demo. The difference is who runs the tool: our code in the demo, tau2-bench in the
benchmark. The plan is to pause the LangGraph graph at "run tool" and let either side
supply the result. **This is not proven yet.** PR 9 tests it with a fake model before we
spend anything on it.

## 5. How we measure it

- **Tasks:** the benchmark has 114 retail tasks, officially split into 74 for training and
  40 for testing. We do not train on these tasks, so we can test on more of them: 24 for
  development and **90 for the final test**. The 90 include all 40 official test tasks,
  which we also report separately. We do not look at results on the 90 until the end.
- **Main score:** the share of tasks where the database ends in exactly the right state.
  It is checked by code, with no AI judge.
- **Also reported:** the benchmark's full score (30 of the 90 tasks also use an AI judge),
  scores by action type, invalid tool requests, and cost per conversation.
- **Caveat:** in 7 of the 90 tasks the right answer is to change nothing, so an agent that
  does nothing would pass the main score on those.
- **Simulated customer:** one fixed model in every run. Candidate: Claude Haiku 5.5 through
  OpenRouter. We read a few transcripts by hand before relying on it.

### The final comparison

Base and fine-tuned models run on the same rented GPU with the same settings, 3 runs of
each of the 90 tasks.

**Rule, fixed in advance:** we say fine-tuning helped only if the 95% confidence interval
of the difference excludes zero. A simulation puts that interval at roughly 8 points
either way with 90 tasks, compared with 12 points with 40. A smaller gain than that will
read as "no clear difference", and we will say so.

## 6. Budget

| Item | Planned | Notes |
|---|---|---|
| OpenRouter credit | $5.80 | $5 plus an $0.80 card fee. Used for development and the simulated customer |
| RunPod credit | $10.00 | The starting amount its docs suggest. About 14 to 17 hours on a 48 GB GPU at $0.59 to $0.69 an hour |
| **Planned total** | **$15.80** | |
| Reserve | $4.20 | Needs your approval before use |
| **Hard limit** | **$20.00** | |

**Cost controls**

- Prepaid credit only, with automatic top-up turned off.
- Free GPUs (Kaggle or Colab) prove the training code on a tiny model first.
- A 50-step timed test predicts the full cost. We continue only if it fits.
- Checkpoints are saved during training, so a crash does not lose the whole run.
- Delete the rented machine after each session, because stopped ones still bill for storage.
- You create the accounts, enter payment details and keep the API keys. Keys stay in a
  local `.env` file that git ignores.

## 7. Pull requests

**Rules for every PR**

- One idea. Target: under about 200 changed lines, not counting moved or generated files.
  If it grows past that, we split it.
- The description covers what changed, why, how it was tested, and what it does not do.
- It includes its own tests and docs, and tests use a fake model so they cost nothing.
- You review and merge. The next PR starts after that.
- The numbers below are this plan's order. GitHub's numbers may differ, because skills and
  split PRs get their own.

**★ PRs get extra time.** Each comes with a plain-English walkthrough, a printed step-by-step
trace, and a few questions you should be able to answer before merging.

### Phase 0: Clean start

| PR | Change | Done when |
|---|---|---|
| 1 | This spec | You approve it |
| 2 | Move the whole old pipeline to `archive/`, and update the README | The main folder holds only the new project |
| 3 | Python project setup, one test, automatic test runs on GitHub | Tests pass on your PC and on GitHub |

### Phase 1: A working agent

| PR | Change | Done when |
|---|---|---|
| 4 | Load the retail database, tools and policy | A test does a lookup and an exchange with no AI involved |
| 5 | Model client: one function for calling a model, plus a fake model and a spending counter | Same code works with the fake and the real model |
| 6 ★ | Agent loop with read-only tools | It answers "where is my order?" using lookups |
| 7 ★ | Confirmation step and the tools that change data | Every row of the table in 4.2 is a passing test |
| 8 | Terminal chat with a saved trace | **Milestone:** a real exchange changes the database correctly |

### Phase 2: Measure it

| PR | Change | Done when |
|---|---|---|
| 9 | Connect the agent to tau2-bench | A fake model completes one task, and the same agent still runs in the terminal |
| 10 | Scoring and a cost report | A 5-task trial tells us the cost of a full run |
| 11 | Baseline on the 24 development tasks, confirmation step on and off, with a write-up of failures | **Milestone:** we know how good the agent is and why it fails |

**Checkpoint:** read the failures together before training. If they are not the kind that
training fixes, we change the plan instead of spending the GPU money.

### Phase 3: Fine-tune

| PR | Change | Done when |
|---|---|---|
| 12 | Clean the training data and remove the test overlap | A test proves no test customer or order remains |
| 13 | Turn conversations into training text, learning from replies as well as tool calls | A test shows training text matches what the model sees when it runs |
| 14 | Training script, tried on a tiny model for free | It runs start to finish and can resume |
| 15 | Real training run and final comparison | **Milestone:** results published, good or bad |

### Phase 4: Demo

| PR | Change | Done when |
|---|---|---|
| 16 | Streamlit chat with yes and no buttons | You can complete an exchange in the browser |
| 17 | Side panel with tool calls and before/after database changes | A viewer can see what the agent did |
| 18 | Final README, results table and video | Someone new understands it in two minutes |

## 8. Learning to build Claude skills

A skill is a folder holding a `SKILL.md` file of instructions. We do each job by hand
first, then Cody turns it into a skill with Claude's guidance. Each skill is its own small PR.

| Skill | What it does | When |
|---|---|---|
| `/pr-check` | Checks a branch before a PR: size, tests, docs, one idea | After PR 4 |
| `/preflight` | Checks before paying for a GPU: config, data, tokens, estimated cost | Before PR 15 |
| `/eval-report` | Compares two benchmark runs and writes the summary | After PR 15 |

## 9. Risks

| Risk | Plan |
|---|---|
| The 9B model is too weak to be a good agent | PR 8 shows this early. Options then: simplify the prompt or choose a larger model |
| Fine-tuning makes it worse | Keep the base model for the demo and publish the finding |
| Qwen formats past replies differently from new ones, so training text may not match real use | PR 13 tests for exactly this |
| The simulated customer behaves badly and distorts scores | Read transcripts in PR 10 before trusting any score |
| Training costs more than planned | The 50-step test comes first. Fallback: the 4B model, which needs about 10 GB, with its own baseline |
| tau2-bench is a large download (446 MB) and may have problems on Windows | Download it outside git at a fixed version, and test it in PR 4 |
| The dataset license is non-commercial (CC BY-NC 4.0) | Never commit the data. Credit the source, and label any published weights non-commercial |
