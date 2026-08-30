---
name: hycore
description: >-
  Hierarchical on-disk store for hyperspectral drillcore — Shed / Hole / Box
  (HyCollection), ENVI cubes, masks, PNG previews, pole/fence mosaics, Template
  and Canvas layouts, quantised spectra for hywiz.
  Use when organising core-scan libraries, building mosaics, exporting quanta,
  or editing this repository. There is no Tray class — a tray is a Box.
license: GPL-2.0
---

# hycore

Data structure for creating, managing, and mosaicking hyperspectral drillcore. Wraps hylite `HyCollection` objects. Docs: https://samthiele.github.io/hycore/hycore.html. Tutorial: `demonstration.ipynb`.

- GitHub: https://github.com/samthiele/hycore
- Literature: [context.md](context.md)

This skill follows the [Agent Skills](https://agentskills.io) format. Prefer live source over this skill if they disagree.

## Workflow

```
Task progress:
- [ ] Step 1: Verify Python environment (if code will run)
- [ ] Step 2: Classify task type
- [ ] Step 3: Follow the task playbook
```

### Step 1: Python environment

Follow **[environment.md](environment.md)**. Probe:

```bash
python scripts/check_env.py
```

From the repo root: `python .agents/skills/hycore/scripts/check_env.py`.

On `MISSING_DEPS`, stop and ask. **Skip the probe** for conceptual Q&A.

Declared deps: hylite, gfit. `genTray` / filled sandbox import gfit (`generator.py`). gfit is also a default hylite dependency.

### Step 2: Classify the task

| Type | When | Playbook |
|------|------|----------|
| **Create / load a shed** | New project or existing `.shed` | [workflows.md](workflows.md) §1 |
| **Navigate boxes** | Holes, depths, sensors | [workflows.md](workflows.md) §2 |
| **Previews** | PNG thumbs for hywiz | [workflows.md](workflows.md) §3 — method is `updateVis` |
| **Mosaics / templates** | Pole, fence, Canvas | [workflows.md](workflows.md) §4 |
| **Quantise / export** | Web-ready sheds | [workflows.md](workflows.md) §5 |
| **Extend codebase** | Change source or tests | [extend-codebase.md](extend-codebase.md) |

API: [reference.md](reference.md). Tests: `tests/test_1_sandbox.py`, `tests/test_2_coreshed.py`.

## Core concepts

**Hierarchy** (no `Tray` class — a physical tray is a **`Box`**):

```
Shed (.shed)  →  Hole (.hyc)  →  Box (.hyc)
```

All extend `hylite.HyCollection` via `BaseCollection`. Attribute access is lazy (`S.H02.b001`).

**On disk** — `{name}.shed/H01.hyc/b001.hyc/` holds ENVI cubes (`FENIX.dat/.hdr`), `mask`, PNG previews, `results.hyc/`, optional `spectra.hyc/`.

**Layouts**
- **fence** — boxes side-by-side (core rack); gaps between non-contiguous depths
- **pole** — sticks end-to-end downhole; `res` is metres/pixel (default 1 mm)

**Lazy I/O** — `box.save()` then `box.free()` after batch work so RAM stays down.

## Conventions and pitfalls

- Set `box.mask` and `box.start` / `box.end` **before** mosaics. `getTemplate()` returns `None` without a mask (`strict=True` raises).
- Method is **`updateVis`**, not `updateViz` (notebook typo).
- `box.get('FENIX')` is ENVI; `box.get('FENIX.png')` is the preview. Results fall through to `results/`.
- Box IDs: `addHSI(..., boxID='001')` stores `b001`.
- `Canvas.add` takes **single-box** templates only.
- `exportQuanta(clean=True)` is one-way (headers stripped) — used by hywiz.
- `Template.apply(..., strict=False)` skips missing products silently.
- Tests: `pytest tests/`. Filled sandbox needs gfit.

## Resources

- Recipes from `demonstration.ipynb` / tests: [workflows.md](workflows.md)
- API: [reference.md](reference.md)
- Literature: [context.md](context.md)
- Editing this repo: [extend-codebase.md](extend-codebase.md)
- Environment: [environment.md](environment.md)
