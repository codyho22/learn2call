---
name: open-pr
description: Run the tests, then open a pull request for the current branch in this project's short format
disable-model-invocation: true
---

# Open a pull request

## 1. Check first

- Run `uv run --locked pytest`. **If any test fails, stop.** Show what failed and push nothing.
- If the current branch is `main`, or its pull request is already merged, move the work to a
  new branch from an up-to-date `main`.
- Check that `git config user.email` and `gh api user` both belong to `codyho22`.
- If there are uncommitted changes, list them and ask whether they belong in this pull request.

## 2. Write the description

Keep it informative and super short: under 150 words. Use this order, and no other sections.

1. One or two sentences, with no heading, saying what the pull request does.
2. `## What changed`: a short list.
3. `## Decisions worth knowing`: optional. Include it only for something important that a
   reviewer could miss. Most pull requests should not have it.
4. `## How it was checked`: what was run, and the result. Say what was not tested.
5. `## What this does not do`: one or two lines. Name what you mean, such as "the skill" or
   "this PR", instead of "it". Example: "The skill never merges the PR itself, and this PR
   does not change the agent's code."

Write in plain English. Add no signature, co-author or "generated with" lines, here or in
commits.

## 3. Open it

- Push the branch and open the pull request into `main`.
- Wait for the tests on GitHub to finish.
- Never merge it. Cody reviews and merges.

## 4. Report back

Tell Cody, briefly:

- that it is open, with the link
- whether the tests passed on Linux and on Windows
- anything to consider before merging, such as more than 200 changed lines, something
  untested, or a new cost. If there is nothing, say so in one line.
