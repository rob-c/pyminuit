# pyminuit

Pure-Python Minuit 1 (`TMinuit`) and an `iminuit`-compatible `Minuit` facade backed by
[pyminuit2](https://github.com/rob-c/pyminuit2), with no compiled extension and no ROOT.

## Install

```bash
pip install git+https://github.com/rob-c/pyminuit@v1.0.0
```

## Example

```python
import pyminuit

m = pyminuit.Minuit(lambda v: (v[0] - 2.0) ** 2 + (v[1] + 1.0) ** 2, [0.0, 0.0], name=("a", "b"))
m.migrad()
print(list(m.values), list(m.errors))
```

The original program, step for step and with its printout, is `pyminuit.program`:

```python
from pyminuit.program import Program

minuit = Program(lambda npar, gradient, values, flag: (values[0] - 2.0) ** 2)
minuit.define(0, "a", 0.0, 0.1)
minuit.execute("MIGRAD", [500, 0.1])
print(minuit.value(0))
```

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE).
