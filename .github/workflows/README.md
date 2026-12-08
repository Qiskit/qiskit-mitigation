# GitHub Actions workflows

This directory contains a number of workflows for use with [GitHub Actions](https://docs.github.com/actions).  They specify what standards should be expected for development of this software, including pull requests.  These workflows are designed to work out of the box for any research software prototype, especially those based on [Qiskit](https://qiskit.org/).

The package contains a Rust extension (`qiskit_mitigation.slc._accelerate`, built by [maturin](https://www.maturin.rs/)), so every workflow that installs it first installs a stable Rust toolchain and restores the cargo registry cache, keyed on `Cargo.lock`.

## Lint check (`lint.yml`)

This workflow checks that the code is formatted properly and follows the style guide by installing tox and running the lint environment (`tox -e lint`).  The Rust code is checked with `cargo fmt --check` and `cargo clippy -D warnings`.

## Latest version tests (`test_latest_versions.yml`)

This workflow installs the latest version of tox and runs the current repository's tests (`tox -e py`) under each supported Python version on Linux and under a single Python version on macOS and Windows.  This is the primary testing workflow.  It runs for all code changes and additionally once per day, to ensure tests continue to pass as new versions of dependencies are released.

## Development version tests (`test_development_versions.yml`)

This workflow installs tox and modifies `pyproject.toml` to use the _development_ versions of certain Qiskit packages, using [extremal-python-dependencies](https://github.com/IBM/extremal-python-dependencies).  For all other packages, the latest version is installed.  This workflow runs on two versions of Python: the minimum supported version and the maximum supported version.  Its purpose is to identify as soon as possible (i.e., before a Qiskit release) when changes in Qiskit will break the current repository.  This workflow runs for all code changes, as well as on a timer once per day.

## Minimum version tests (`test_minimum_versions.yml`)

This workflow first installs the minimum supported tox version (the `minversion` specified in [`tox.ini`](/tox.ini)) and then installs the _minimum_ compatible version of each package listed in `pyproject.toml`, using [extremal-python-dependencies](https://github.com/IBM/extremal-python-dependencies).  The purpose of this workflow is to make sure the minimum version specifiers in these files are accurate, i.e., that the tests actually pass with these versions.  This workflow uses a single Python version, typically the oldest supported version, as the minimum supported versions of each package may not be compatible with the most recent Python release.

Under the hood, this workflow uses a regular expression to change each `>=` and `~=` specifier in the dependencies to instead be `==`, as pip [does not support](https://github.com/pypa/pip/issues/8085) resolving the minimum versions of packages directly.  Unfortunately, this means that the workflow will only install the minimum version of a package if it is _explicitly_ listed in one of the requirements files with a minimum version.  For instance, if the only listed dependency is `qiskit>=1.0`, this workflow will install `qiskit==1.0` along with the latest version of each transitive dependency, such as `rustworkx`.

## qiskit-ibm-runtime tests (`test_qiskit_ibm_runtime.yml`)

This workflow install tox and runs the unit tests of specified references of [qiskit-ibm-runtime](https://github.com/Qiskit/qiskit-ibm-runtime) against the current state of this repository.

The `qiskit-ibm-runtime-ref` entry of the matrix lists the versions that are tested, and accepts any tag or branch of that repository; each one is passed to tox through the `QISKIT_IBM_RUNTIME_REF` environment variable. This workflow runs for all code changes, as well as on a timer once per day.

## Code coverage (`coverage.yml`)

This workflow tests the coverage environment on a single version of Python by installing tox and running `tox -e coverage`.

## Documentation (`docs.yml`)

This workflow ensures that the [Sphinx](https://www.sphinx-doc.org/) documentation builds successfully.  It also publishes the resulting build to [GitHub Pages](https://pages.github.com/) if it is from the appropriate branch (currently `stable/0.2`).

## Citation preview (`citation.yml`)

This workflow is only triggered when the `CITATION.bib` file is changed.  It ensures that the file contains only ASCII characters ([escaped codes](https://en.wikibooks.org/wiki/LaTeX/Special_Characters#Escaped_codes) are preferred, as then the `bib` file will work even when `inputenc` is not used).  It also compiles a sample LaTeX document which includes the citation in its bibliography and uploads the resulting PDF as an artifact so it can be previewed (e.g., before merging a pull request).

## Wheel builds (`wheels-build.yml`, `wheels-pr.yml`)

`wheels-build.yml` is a reusable workflow that builds the sdist and, with [cibuildwheel](https://cibuildwheel.pypa.io/), the binary wheels for Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x86_64).  The extension targets the stable ABI (`abi3-py311`), so each platform yields a single `cp311-abi3` wheel, which cibuildwheel tests under every supported Python.  Its configuration lives in `[tool.cibuildwheel]` in `pyproject.toml`.

`wheels-pr.yml` runs it on a pull request labeled `ci: test wheels`, to check the wheel builds before a release.

## Release (`release.yml`)

This workflow builds the sdist and wheels once via `wheels-build.yml` on every push to `main` and `stable/**`.  When it is triggered by a maintainer pushing a tag that represents a release, it also attaches those distributions to a new release on github.com and publishes them to [PyPI](https://pypi.org/).
