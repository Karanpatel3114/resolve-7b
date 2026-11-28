# Security rules

- Secrets (Hugging Face token, Weights & Biases key, kaggle.json) are never committed or printed. Locally they live in `.env` or `~/.kaggle/`, on Kaggle in Kaggle Secrets, and on Hugging Face Spaces in Space secrets.
- Keep `.env.example` complete, with dummy values and a comment for each variable.
- Hugging Face model repos stay private until the release milestone.
- Pin dependencies with `uv.lock`, pin τ²-bench by commit, and pin library versions in Kaggle notebooks.
- The demo's tools can't reach anything outside the sandbox database: no network calls, file access or shell from tool code.
