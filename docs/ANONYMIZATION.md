# Anonymous Release Checklist

Use this checklist before pushing the repository that will be mirrored through Anonymous GitHub.

- Keep `.env` out of git; commit only `.env.example`.
- Keep `data/raw/` out of git; raw public datasets are recreated with `scripts/download_min_datasets.py`.
- Keep Python caches, local virtual environments, and temporary build folders out of git.
- Do not commit live API probe outputs that contain gateway HTML, request ids, or transient error payloads.
- Keep paths in generated JSON/Markdown artifacts relative to the repository root.
- Do not add author names, affiliations, emails, acknowledgements, or institution-specific paths to `README.md`, docs, scripts, or result summaries.
- Before pushing, run:

```bash
rg -n -i "author|affiliation|contact|email|local path|@gmail|@qq|@.*edu" README.md docs scripts tests configs results data/processed
git status --short --ignored
```
