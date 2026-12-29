# Contributing

`develop` is the default branch. Use topic branches from `develop` and target
pull requests there. Pull requests use rebase-merge only; linear history is
required. Install development dependencies with `pip install -e . --group dev`
(pip 25.1 or later). Stage the host library as described below before running
`pytest`; also run `ruff check src tests scripts setup.py` before submitting
changes.

The tests for exported PyTorch programs, and the ExecuTorch program tests that
compare against `torch` and `executorch`, need the `pytorch` group, which pins
PyTorch's CPU build. That build is published on PyTorch's own index, so install
it from there first, then the group:

```bash
pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
pip install -e . --group dev --group pytorch
TIGRIS_REQUIRE_PYTORCH=1 pytest tests/test_frontend_pt2.py tests/test_pte_format.py tests/test_pte_model.py
```

Without the group these tests skip; `TIGRIS_REQUIRE_PYTORCH=1` makes them fail
instead.

## Host library and wheels

The default build produces a source distribution and a `py3-none-any` wheel
without a native library, even if one is staged in the source checkout:

```bash
python -m build
```

For a native wheel, build and test a runtime source checkout, then select the
native variant explicitly:

```bash
python scripts/runtime_bundle.py --source RUNTIME_SOURCE
TIGRIS_WHEEL_VARIANT=native python -m build --wheel
```

An existing archive can be staged with `--archive ARCHIVE --sha256 SHA256`.
The staging command checks archive and library hashes, ABI, and platform.
Editable installations can use the staged library too. Running a plan never
downloads native code and requires the bundled library; running an ExecuTorch
program builds its host runner from the user's ExecuTorch checkout, which
fetches CMSIS-NN. Inspection, compilation, analysis, code generation, export
and zoo downloads also work in the pure wheel.

CI builds runtime source from the same branch when available, otherwise from
`develop`. Tag builds test against the matching runtime tag. Pull requests build
and install one native wheel plus the pure wheel. `develop` builds test the Linux
and Windows wheels on the oldest and newest supported Python outside the
checkout; a release's pull request and the release itself add the macOS wheels.
Only release-wheel builds download pinned archives. `runtime-host.json`
records their release and per-platform SHA-256 values; an unset pin blocks
release wheels, not source CI. Publishing uploads the tested wheels and source
distribution.

## Releasing

`main` only fast-forwards to a tested `develop` commit through the "Promote to
main" workflow (`.github/workflows/promote.yml`), with no release or back-merge
pull requests. The release tag is created with the GitHub release on that commit.

Compiler and runtime release as a pair with the same version, starting with
`v0.11.0`. The number identifies the tested combination. The plan schema,
accepted schema range, host ABI, `compatibility.json`, and zoo runtime ranges
retain their separate compatibility meanings; matching release numbers do not
replace those checks.

A plan schema version changes only with the plan layout. A fix or addition that
needs information the existing encoding lacks adds an operator attribute kind
instead: the loader refuses kinds it does not know, so an older runtime rejects
such a plan rather than running it with different semantics, and the change can
ship in a patch release.

1. Prepare both components with the same release number and test them together.
   The runtime's `scripts/check_version_sources.py --expect X.Y.Z` must pass.
2. Promote the runtime's tested `develop` commit through "Promote to main"
   (`.github/workflows/promote.yml`), with a dry run first. Then create the GitHub
   release `vX.Y.Z` with its tag on that commit. Publish the runtime first and
   wait for `host.yml` to attach all native archives and SHA-256 files. For the
   first pair this is `v0.11.0`; `v0.10.2` has no host archives.
3. Pin `runtime-host.json` to that tag and its per-platform archive hashes.
   Review the downloaded manifests and run the wheel tests.
4. Move the Cortex-M board support's runtime pin to that release when the
   pinned runtime does not accept the plan schema the compiler emits. The
   compiler's promote refuses that combination, and the runtime's promote checks
   that every zoo artifact declaring the release compatible has a schema the
   loader accepts.
5. Promote the compiler's tested `develop` commit through "Promote to main"
   (`.github/workflows/promote.yml`), with a dry run first. Then create the GitHub
   release `vX.Y.Z` with its tag on that commit. Its tag and setuptools-scm
   version must agree with the runtime pin; release-wheel builds enforce this
   equality.
6. Record the pair in `compatibility.json` through a pull request against
   `develop`. `python scripts/validate_compatibility.py --runtime RUNTIME_SOURCE
   --record X.Y.Z` adds the entry from both `vX.Y.Z` tags and validates it.

`scripts/release.sh X.Y.Z --notes NOTES.md` in each repository runs its steps up to
a draft GitHub release: it lands the version change (runtime) or the runtime pin
(compiler) through a pull request once CI passes, promotes the merged commit
with a dry run first, and creates the draft on it. Publishing the draft tags
the release and starts the release workflows. Run it in the runtime first, and
in the compiler after the runtime release is published.

A compiler-only change still releases both components, including a new ESP
component version. Its runtime release note says: "No runtime implementation
changes; released with the matching compiler version."
