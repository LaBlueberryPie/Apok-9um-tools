# Contributing

Reports, corrections and pull requests are welcome, above all from people who run these tools on scrolls or readers we
have not tried.

**A problem.** Open an [issue](https://github.com/LaBlueberryPie/Apok-9um-tools/issues) with the whole command, the
whole message, and the scan and segment if they are public. For a security problem see [SECURITY.md](SECURITY.md).

**A change.**

```bash
git clone https://github.com/LaBlueberryPie/Apok-9um-tools && cd Apok-9um-tools
python -m venv .venv && . .venv/bin/activate          # Python 3.12 or 3.13
pip install -e ".[test]" ruff
python -m pytest && ruff check .
```

* The tests download nothing and need no graphics card. A change in what is computed needs a test that fails without it.
* A figure in a README comes with what it was measured on, how many cases there were, and how they were chosen. A result
  that did not hold is written down as well.
* Keep pixel conventions as they are: a map from `sheet2ink` lies pixel for pixel on the organisers' surface volumes.
* Do not commit scans, labels or model weights. Pictures made from the scans stay under the data's own licence
  (see the [README](README.md#licence)).

Please be kind and patient with one another.
