# Add a target

Copy this directory to `targets/<name>/`. Discovery skips directories whose
names start with an underscore. Give the copy a lowercase slug and a readable
display name in `target.json`. Keep the target a placeholder while building it.

## Implement the SPI

Populate the plugin's `runtime`, `parser` and `hardware` fields with the supported roles. See [the SPI contracts](../../docs/adding-a-target.md). Keep SDK imports inside device methods.

## Activate and test

Set `status` to `"active"`, set `adapter` to `"adapter.py:create_plugin"`,
and list each capability the target implements. The factory receives the loaded
manifest. Resolve bundled data paths relative to `manifest.root`.

Extend `tests/targets/test_target_conformance.py` with a case exercising the
target's advertised capabilities, then run it from the repository root.

```sh
python3 -m pytest -q tests/targets/test_target_conformance.py
```
