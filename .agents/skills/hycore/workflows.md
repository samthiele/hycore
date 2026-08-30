# hycore workflows

Snippets from `demonstration.ipynb` and `tests/test_2_coreshed.py`.

## 1. Create or load a shed

```python
import hycore
import hylite
from hycore.generator import genTray
from hycore import loadShed

swir, _, mask = genTray(ncores=4, flip=False, masked=False)
mask = hylite.HyImage(mask)

S = hycore.Shed(name='MyShed', root=os.getcwd())
box = S.addHSI(sensor='SWIR', hole='A', boxID='1', image=swir)
box.mask = mask
box.start, box.end = 10.0, 15.0
box.save()
box.free()

S = loadShed('/data/cores/MyShed.shed')  # also accepts the .hdr path
```

Demo sandbox (needs gfit):

```python
from hycore import get_sandbox
S = get_sandbox(fill=True, vis=False, mosaic=False)
```

## 2. Navigate

```python
S.print()
holes = S.getHoles()
boxes = S.getBoxes()
H02 = S.getHole('H02')
b003 = S.getBox(hole='H01', box='b003')  # '001' and 'b001' both work
m = b003.mask   # lazy load
b003.free()
```

Attribute form: `S.H02.b001`.

## 3. PNG previews (`updateVis`)

```python
for b in S.getBoxes():
    b.updateVis(sensors=['FENIX', 'LWIR'], qaqc=False, thumb='FENIX')
b.get('FENIX.png').quick_plot((0, 1, 2), vmin=2, vmax=98)
```

## 4. Templates and mosaics

Single-hole fence (`demonstration.ipynb`):

```python
hole = S.getHole('H03')
T = hole.getTemplate(method='fence', res=2e-3)
mosaic = T.apply('FENIX.png')
T.add_ticks(ax)
```

Multi-hole horizontal pole (`Canvas`):

```python
from hycore.templates import Canvas
C = Canvas()
for b in S.getBoxes():
    C.add(group=b.holeName(), template=b.getTemplate(method='sticks', axis=0))

T2 = C.hpole(from_depth=2.5, to_depth=10.0, res=2e-3, scaled=True,
             groups=['H01', 'H03'],
             depth_offsets=dict(H01=-1, H03=1.5))
mosaic = T2.apply('FENIX.png')
```

Auto mosaics for the whole shed (`tests/test_2_coreshed.py`):

```python
S.updateMosaics(pole=True, fence=True, files=['FENIX.png', 'BR_Clays.png'], res=2e-3)
```

Composite products:

```python
from hycore.templates import compositeStack
preview = compositeStack(Ts, ['FENIX', 'LWIR', 'BR_Clays'],
                         [hylite.SWIR, hylite.LWIR, (0, 1, 2)], vmin=2, vmax=98)
clays = T.apply('BR_Clays', bands=(0, 1, 2), strict=False)
```

## 5. Quantise and export for hywiz

```python
box.quantize(save=True, mask=True)   # → spectra.hyc/{sensor}_idx/_lib
box.unquantize(save=False)           # round-trip
S.exportQuanta(clean=True, crop=True, previews=True)
S.createAboutMD(author_name='…')
```

`exportQuanta(clean=True)` writes a stripped sibling tree for hywiz; it cannot reconstruct the original cubes.
