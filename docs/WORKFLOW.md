# Working on Resolve-7B with Claude Code

## Accounts (all free)
1. **Kaggle:** verify your phone number, create an API token (Settings → API → Create New Token), save it to `~/.kaggle/access_token` (or the older `~/.kaggle/kaggle.json`), and run `chmod 600` on it. It lives only in your home folder, never in the repo. Install the CLI: `uv tool install kaggle`.
2. **Hugging Face:** create a token with write access, for private model and dataset repos.
3. **Weights & Biases:** create a free account and copy your API key.
4. **Kaggle Secrets:** add `HF_TOKEN` and `WANDB_API_KEY` under Kaggle → Settings → Secrets.
5. **Locally:** put the same keys in `.env` (never committed).

No Gemini or OpenAI key is needed: this project never uses closed models.

## Start of a session
1. Open the `resolve-7b` folder in VS Code and start Claude Code.
2. First message: `Read CLAUDE.md and docs/PLAN.md, then run /next-task.`

## For each task
1. Read the plain-language explanation and plan. Check where it runs and the estimated GPU hours.
2. Let Claude implement and run `/verify`.
3. Review the diff, and ask "explain this" until you could explain it yourself.
4. Approve the commit. It's pushed straight away.

## Kaggle jobs
- Claude prepares the job and pushes it only after your yes.
- Watch it on kaggle.com (Your Work → Code) or with `kaggle kernels status`.
- Check your weekly GPU quota before long runs, and stop sessions you don't need, since idle sessions also use quota.

## Colab (fallback)
1. Open `https://colab.research.google.com/github/Karanpatel3114/resolve-7b/blob/main/colab/<job>.ipynb`.
2. Choose a T4 runtime and add Secrets once.
3. Run all, and keep the tab open.
4. Put the small result files in `eval/results/tmp/<job>/`.

## End of a milestone
1. Ask for the `code-reviewer` subagent, plus the `experiment-auditor` for M2 and M4 to M7.
2. Open the pull request, wait for CI, and merge without squashing.
3. Write 5 lines in `docs/notes/<milestone>.md`: what you built, the hardest problem, how you solved it, one number, and what you'd change. These become your interview stories.
