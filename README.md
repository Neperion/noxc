# nox-bootstrap-py (archived)

`noxc`, the first compiler of [Nox](https://github.com/Neperion/nox),
written in Python (stage 0, about 20,000 lines). It compiled the first
version of the compiler written in Nox; since that compiler builds itself,
this one is frozen: it gets no new language features, and changes to the
language go into `compiler/` of the Nox repository only.

It is kept for two things:

- building a first compiler on a system that has no C seed yet
  (`bootstrap/seed/` of the Nox repository has one per system it
  supports);
- writing a seed without trusting the previous one.

## Use

It runs inside a checkout of Nox, as `bootstrap/noxc` (it finds the
standard library at `../../lib`, and the Nox repository ignores that
folder):

```
git clone https://github.com/Neperion/nox
cd nox
git clone https://github.com/Neperion/nox-bootstrap-py bootstrap/noxc
python bootstrap/build.py --from python      # bin/nox, built by noxc then by itself
PYTHONPATH=bootstrap python -m noxc run examples/hello.nox
```

It needs Python 3.10 or later and a C compiler. A frozen compiler only
has to build the Nox compiler of its day: if a newer `compiler/nox.nox`
uses something it doesn't know, start from an older Nox release, or
from a C seed.

[INTERNALS.md](INTERNALS.md) explains how it is organized; its paths are
the ones it has inside a Nox checkout (`bootstrap/noxc/...`).

## Licence

MIT ([LICENSE](LICENSE)), like Nox.
