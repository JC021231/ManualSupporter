# Contributing

Set up the services and local environment described in the [README](README.md). Run both FastAPI applications from the repository root and use a disposable database and bucket while testing writes.

## Check a change

1. Run `python -m compileall -q knowledge` to check Python syntax.
2. Open each application's `/docs` page and confirm the routes load.
3. Import a small PDF or Markdown document you can share. Verify the task reaches completion and then query its product in both response modes.
4. For retrieval or localization changes, exercise an existing Chinese query and a product clarification. Check that streamed answers and their reference images still render.

The scripts under `knowledge/test/` are manual diagnostics. They can access models, start remote requests, or write test data. Review a script before running it. The model download script also needs the optional `modelscope` package.

## Submit a change

Describe how to reproduce the problem, what changed, and which checks passed. Use Conventional Commits for commit messages, for example `docs: document local setup`. Place files required for setup under version control and keep credentials, local paths, model weights, runtime files, and private documents outside it. Use placeholders in `knowledge/.env.example`.
