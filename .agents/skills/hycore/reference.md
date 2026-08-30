# hycore API Reference

GitHub: https://github.com/samthiele/hycore — docs: https://samthiele.github.io/hycore/hycore.html

**Dependency:** hylite. There is no `Tray` class; `genTray()` builds synthetic **Box** imagery.

## Helpers

```python
from hycore import loadShed, get_sandbox, empty_sandbox
S = loadShed(path)                          # .shed dir or .hdr
S = get_sandbox(fill=False, vis=False, mosaic=False)  # Path or filled Shed
```

## Class hierarchy

```
HyCollection
  └── BaseCollection   (ctype, ext, results)
        ├── Shed       ext='.shed'
        ├── Hole       ext='.hyc'
        └── Box        ext='.hyc'
```

### Shed

```python
S = hycore.Shed(name='MyShed', root=os.getcwd())
box = S.addHSI(sensor='FENIX', hole='H01', boxID='001', image=hyimage)
S.getHole('H01', create=False)
S.getBox(hole='H01', box='b003')
S.getHoles(); S.getBoxes(); S.getSensors()
S.getTemplate(method='fence'|'pole', from_depth=None, to_depth=None, res=1e-3, holes=None)
S.updateMosaics(pole=True, fence=True, files=["*.png"], res=2e-3)
S.createAboutMD(author_name='…')
S.exportQuanta(path=None, holes=None, sensors=None, previews=True, results=[],
               force_recalc=False, crop=False, clean=False, ss=1)
S.save(); S.free()
```

### Hole

```python
H.addHSI(sensor='LWIR', boxID='002', image=hyimage)
H.getBoxes()            # shallow → deep
H.getTemplate(method='fence'|'pole', …)
H.scannedLength(); H.scannedSpan()
H.updateMosaics(...)    # hole.results.pole / .fence
H.annotate(name, value, depth_from, depth_to=None, type='note'|'link', group='notes')
```

### Box

```python
box.mask = hylite.HyImage(mask_array)
box.start, box.end = 10.0, 15.0
box.addHSI(sensor='FENIX', image=hyimage)
box.getSensors()
box.getFullName()       # 'eldorado/H01/b001'
box.get('FENIX')        # ENVI
box.get('FENIX.png')    # preview
box.get('BR_Clays')     # results/
box.getTemplate(method='sticks'|'blocks', axis=0|1, …)
box.quantize(...); box.unquantize(...)
box.updateVis(sensors=None, qaqc=True, thumb=0)
```

## Templates (`hycore.templates`)

| Symbol | Role |
|--------|------|
| `unwrap_tray(mask, method='sticks', axis=0, …)` | Sticks → coordinate index image |
| `Template(boxes, index, from_depth, to_depth, …)` | Pixel mapping |
| `Template.apply(imageName, bands=None, strict=False, …)` | Build mosaic |
| `Template.stack(templates, axis=0\|1)` | Combine templates |
| `Canvas()` + `add(group, template)` | Multi-hole layout |
| `Canvas.hpole` / `vfence` / `vpole` / `hfence` | Combined layouts |
| `buildStack`, `compositeStack` | Direct / multi-product stacks |

**Globals** (`coreshed.py`): `ternary` band combos (`FENIX` → `hylite.SWIR`, …); `ternary_clip = (2, 98)`.

## Synthetic data

```python
from hycore.generator import genTray
swir, abundances, mask = genTray(ncores=4, flip=False, masked=False)
```

Needs gfit + hylite.reference.

## On-disk layout

```
{name}.shed/
  about.md
  results.hyc/
  H01.hyc/
    b001.hyc/
      FENIX.dat/.hdr   FENIX.png   mask.dat/.hdr
      spectra.hyc/     results.hyc/
    results.hyc/pole.hyc/  fence.hyc/
```

Box header fields: `start`, `end` (metres), `ctype`.

## Tests

| File | Covers |
|------|--------|
| `test_1_sandbox.py` | `get_sandbox` / `empty_sandbox` |
| `test_2_coreshed.py` | getters, load, `updateVis`, templates, Canvas, mosaics, quantize, exportQuanta |
