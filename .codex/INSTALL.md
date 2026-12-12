# SuperML for Codex

Clone once and link each skill directory from the checkout. The installer uses the [Codex skill discovery paths](https://developers.openai.com/codex/skills). It checks for name conflicts before adding links and leaves existing skills intact.

```bash
git clone https://github.com/moti4k/superml.git
cd superml
python3.12 -m superml codex --project /absolute/path/to/your-project
```

For all your projects choose `python3.12 -m superml codex --user` instead. Project links go in `.agents/skills/` at the specified path. User links go in `~/.agents/skills/`. Local symlinks contain absolute paths, so keep them out of source control. The installation requires symlink support. It works without the training dependencies.

Open the target project in Codex. Type `$` to find the installed names. Codex 0.177.1 lists the linked skills with a `superml:` prefix. In clients showing plain names, select `$using-superml` from the menu. If skills do not appear in the current session, restart Codex. Try this prompt.

> $superml:using-superml Review the training code. Identify the data available at prediction time, propose a split and the cheapest useful baseline, then check whether the exported predictions match the evaluation code.

Use `$superml:ml-verify` directly for a code audit. For bundled research and training, tell Codex where the checkout is, then follow the [field guide](../GUIDE.md). Run Python commands from the SuperML checkout with absolute paths for your data.

## Update or remove

Review changes before updating. Run `git pull --ff-only` in the checkout to refresh linked files. Rerun the same installation command to add any new skills.

```bash
python3.12 -m superml codex --project /absolute/path/to/your-project --remove
# For a user-wide installation
python3.12 -m superml codex --user --remove
```

The removal command unlinks only entries pointing to this checkout. Run it before moving the folder. If you already copied skills by hand, back them up and compare their contents before switching to links.
