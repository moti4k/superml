# Use SuperML in Codex

Clone the project. Copy the skill directories into a project's `.agents/skills/` to use them in that project, or into `~/.agents/skills/` to use them across projects. Keep each skill directory intact, including its `SKILL.md`.

```bash
git clone https://github.com/moti4k/superml.git
mkdir -p .agents/skills
cp -R superml/skills/. .agents/skills/
```

Open Codex in the project and ask it to use `$ml-competition` to review a competition write-up, or `$ml-verify` to check a model implementation.

See [Codex skill discovery](https://developers.openai.com/codex/skills) for the supported locations.
