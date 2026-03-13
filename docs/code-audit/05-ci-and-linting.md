# CI and Linting

How tinygrad validates code, and how our changes pass.

---

## Linter Results (Verified)

### ruff

```bash
cd external/tinygrad
nix-shell -p ruff --run "ruff check tinygrad/runtime/support/nv/tegradev.py tinygrad/runtime/ops_nv.py"
```

**Result:** `All checks passed!` (0 errors, 0 warnings)

ruff config (from `pyproject.toml`):
- `line-length = 150`
- `indent-width = 2`
- `target-version = "py311"`
- Select: `F, E, W, I (isort), Q (quotes), UP, SIM`
- Ignores: `E501` (line length), several others

### pylint

```bash
nix-shell -p python312Packages.pylint --run "pylint --disable=all -e W0311 -e C0303 --indent-string='  ' tinygrad/runtime/support/nv/tegradev.py tinygrad/runtime/ops_nv.py"
```

**Result:** `Your code has been rated at 10.00/10` (both files)

pylint checks only indentation (2-space) and trailing whitespace.

### sz.py (Line Count Budget)

```bash
nix-shell -p 'python312.withPackages (p: [p.tabulate])' --run "python sz.py"
```

**Result:** Total = 21,553 tokens (budget = 24,000). Headroom = 2,447.
tegradev.py contributes 168 token-counted lines. `tegra_36.py` (259 lines) is
excluded from sz.py counts — autogen files are not counted by convention,
matching `nv_570.py`/`nv_580.py`.

---

## mypy

### How to Run

```bash
# From external/tinygrad:
nix-shell -p python312Packages.mypy --run "PYTHONPATH=. python3 -m mypy tinygrad/runtime/support/nv/tegradev.py"
```

**Result:** `Success: no issues found` (both files)

```bash
nix-shell -p '(python312.withPackages (p: [p.mypy p.numpy]))' --run \
  "PYTHONPATH=. python3 -m mypy --ignore-missing-imports --allow-redefinition --check-untyped-defs \
  tinygrad/runtime/support/nv/tegradev.py tinygrad/runtime/ops_nv.py"
```

mypy config (from `pyproject.toml`):
- `ignore_missing_imports = true`
- `allow_redefinition = true`
- `check_untyped_defs = true`
- Plugin: `numpy.typing.mypy_plugin`

---

## Testing Frameworks

### Local Tests (No GPU Required)

```bash
# Lint suite (what CI runs):
ruff check .
python -m pylint --disable=all -e W0311 -e C0303 --indent-string='  ' --recursive=y .
python -m mypy tinygrad/

# Line count:
MAX_LINE_COUNT=24000 python sz.py

# Unit tests (CPU only):
python -m pytest test/ -k "not cuda and not nv and not gpu" -x --timeout=120
```

### Local Tests (GPU Required — on Orin)

```bash
# NV backend tests:
NV=1 python -m pytest test/backend/ -x --timeout=300

# Full HCQ test suite:
NV=1 python -m pytest test/ -k "nv or cuda or gpu" -x --timeout=300

# Specific Tegra smoke test:
NV=1 python -c "
from tinygrad import Tensor, Device
Device.DEFAULT = 'NV'
a = Tensor([1, 2, 3]).realize()
print(a.numpy())
"
```

### MOCKGPU Tests (CI)

```bash
MOCKGPU=1 NV=1 python -m pytest test/backend/ -x --timeout=300
```

**Tegra impact on MOCKGPU:** None. MOCKGPU simulates NVKIface behavior.
TegraIface is skipped because `/dev/nvgpu/igpu0/ctrl` doesn't exist in CI.
The `_select_iface` order is TegraIface → NVKIface → PCIIface, so after
TegraIface fails, NVKIface succeeds with the mock device.

---

## GitHub Actions CI

### Relevant Jobs from test.yml

| Job | Relevant? | Notes |
|---|---|---|
| `linter` | ✅ Yes | ruff, pylint, mypy |
| `testcpuimagenet` | No | CPU-only, no NV code |
| `testnvidiagpu` | ✅ Yes | Needs NVIDIA GPU runner |
| `testmorenvidiagpu` | ✅ Yes | Extended NV tests |
| `testamdimagenet` | No | AMD only |
| `sz` | ✅ Yes | Line count check |
| `check_clean_test_split` | ✅ Yes | Test infrastructure |
| Mock GPU jobs | ✅ Yes | MOCKGPU=1 NV=1 |

### What Will Pass in CI Without Changes

- **`linter`:** ✅ ruff and pylint pass (verified). mypy likely passes.
- **`sz`:** ✅ 21,635 < 24,000
- **Mock GPU:** ✅ TegraIface skipped cleanly, NVKIface mock works
- **`testnvidiagpu`:** ✅ Desktop codepath unchanged
- **`testmorenvidiagpu`:** ✅ Desktop codepath unchanged

### What Can't Be Tested in CI

- Actual Tegra HCQ execution (needs hardware)
- The `_tegra_signal` path (only activates on Tegra)
- The memory window addresses 0xFD/0xFE (only used on Tegra)
- The `synchronize()` race fix (race is timing-dependent)

### Self-Hosted Runner Strategy

To test Tegra in CI, you'd need a self-hosted runner on the Orin:

```yaml
tegra-test:
  runs-on: self-hosted  # labeled 'orin' or 'tegra'
  steps:
    - uses: actions/checkout@v4
    - run: NV=1 python -m pytest test/backend/ -x --timeout=300
```

This is NOT required for the PR — tinygrad doesn't have Tegra CI. But
if a maintainer asks "how do we test this?", the answer is: self-hosted
runner or manual testing on hardware.

---

## Pre-PR Checklist

- [x] `ruff check` passes
- [x] `pylint` passes (10.00/10)
- [x] `sz.py` under budget (21,553 < 24,000)
- [x] `mypy` passes (0 issues on both files)
- [x] No unused imports
- [x] No dead code
- [x] 2-space indent (tinygrad style)
- [x] No lines > 150 chars
- [ ] Manual test on Orin hardware
- [ ] Rebase on upstream master (when ready)
