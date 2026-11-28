# Kaggle jobs

One folder per GPU job (`kaggle/<job>/`), each with `kernel-metadata.json` (private, GPU T4 x2,
internet on). The job script is generated from `kaggle/job_template.py` at push time so it is
stamped with the exact commit it runs, which must already be pushed to GitHub:

```bash
JOB=m2-smoke; COMMIT=$(git rev-parse HEAD); TMP=$(mktemp -d)
cp kaggle/$JOB/kernel-metadata.json $TMP/
sed -e "s/__RESOLVE_COMMIT__/$COMMIT/" -e "s#__ENTRY__#$(cat kaggle/$JOB/entry.txt)#" \
    kaggle/job_template.py > $TMP/job.py
kaggle kernels push -p $TMP
```

Each job folder's `entry.txt` holds the one package command the job runs. Jobs never use or print
secrets; jobs that need Hugging Face or W&B read them from Kaggle Secrets. Outputs land in
`/kaggle/working/results` and are downloaded with
`kaggle kernels output karanpatel3114/<slug> -p eval/results/tmp/<job>`.
