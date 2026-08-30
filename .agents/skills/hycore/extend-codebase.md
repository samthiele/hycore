# Extend or edit the hycore codebase

**Goal:** Change hycore source, tests, or API — not process a specific shed.

```
- [ ] Environment probe (`scripts/check_env.py`)
- [ ] Identify scope: Shed/Hole/Box, templates, generator, test
- [ ] Minimal diff; match neighbouring modules
- [ ] Run targeted tests (`pytest tests/`)
```

## Conventions

- Follow patterns in neighbouring modules; reuse existing helpers.
- Keep code clear and minimal. Avoid private helpers unless used at least twice.
- One short explanatory comment per block of code.
- Each main function needs a docstring matching repository style.
- Use the same `PYTHON:` from the environment probe.
- Collections are `hylite.HyCollection` subclasses — keep lazy I/O and `save()` / `free()` semantics.

For API behaviour, read docstrings, [reference.md](reference.md), and `demonstration.ipynb`. Verify against tests before documenting new behaviour in this skill.
