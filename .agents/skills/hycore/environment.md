# Python environment for hycore

Run this protocol **before** using hycore in scripts, tests or notebooks. Do **not** assume the IDE’s default `python` has `hycore`.

Use one **verified interpreter** for the whole session (record `PYTHON:` from the probe).

From **this skill directory**:

```bash
python scripts/check_env.py
```

From the **hycore repo root**:

```bash
python .agents/skills/hycore/scripts/check_env.py
```

| Result | Action |
|--------|--------|
| Exit 0 | Reuse printed `PYTHON:` for the session |
| Exit 1 (`MISSING_DEPS`) | Stop. Ask the user — do not `pip install` without consent |

**Skip the probe** for conceptual Q&A with no code.

## Install (only if the user asked)

Inside this clone: `pip install -e .` (requires hylite and gfit).

`get_sandbox(fill=True)` and `genTray()` import gfit. Mosaic depth labels (`Template.getGrid`) need OpenCV. Also used: numpy, matplotlib, tqdm, natsort, scikit-image, Pillow.

Sandbox path: `{cwd}/sandbox/` (gitignored). Tests reuse `sandbox/eldorado.shed` when present.

Reuse `PYTHON:` for `pytest tests/` and `demonstration.ipynb`.
