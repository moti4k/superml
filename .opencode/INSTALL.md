# Use SuperML in OpenCode

Clone SuperML and link its plugin and skills into the OpenCode configuration directory.

```bash
git clone https://github.com/moti4k/superml.git
superml_root="$(pwd)/superml"
opencode_dir="${OPENCODE_CONFIG_DIR:-$HOME/.config/opencode}"
mkdir -p "$opencode_dir/plugins" "$opencode_dir/skills"
ln -s "$superml_root/.opencode/plugins/superml.js" "$opencode_dir/plugins/superml.js"
ln -s "$superml_root/skills" "$opencode_dir/skills/superml"
```

Restart OpenCode and ask it to review a competition solution using `ml-competition`.
