# Kaggle jobs

One folder per GPU job (`kaggle/<job>/`), each with `kernel-metadata.json` (private, GPU T4 x2,
internet on). The job script is generated from `kaggle/job_template.py` at push time so it is
stamped with the exact commit it runs, which must already be pushed to GitHub:

```bash
JOB=m2-smoke; TMP=$(mktemp -d)
uv run python kaggle/render.py $JOB $TMP     # stamps HEAD (must be pushed) and entry.txt
kaggle kernels push -p $TMP
```

Each job folder's `entry.txt` holds the package commands the job runs, one per line (each is run
with `uv run`; later commands still run if an earlier one fails, except that a failed line
marked required with a leading `!`, such as data preparation or training, stops the job so
no GPU time is spent on steps that depend on it). Jobs never use or print
secrets; jobs that need Hugging Face or W&B read them from Kaggle Secrets. Outputs land in
`/kaggle/working/results` and are downloaded with
`kaggle kernels output karanpatel3114/<slug> -p eval/results/tmp/<job>`.
