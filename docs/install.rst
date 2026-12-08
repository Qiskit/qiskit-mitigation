Installation instructions
=========================

Prerequisites
^^^^^^^^^^^^^

First, create a minimal environment with only Python installed in it. We recommend using `Python virtual environments <https://docs.python.org/3/tutorial/venv.html>`__.

.. code:: sh

    python3 -m venv /path/to/virtual/environment

Activate your new environment.

.. code:: sh

    source /path/to/virtual/environment/bin/activate




There are two primary ways to install the packages:

- :ref:`Option 1`
- :ref:`Option 2`

.. _Option 1:

Option 1: Install from PyPI
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The most straightforward way to install the ``qiskit-mitigation`` package is via ``PyPI``.

.. code:: sh

    pip install 'qiskit-mitigation'

Pre-built wheels are available for Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x86_64).
On any other platform, ``pip`` builds the package from its source distribution, which requires a Rust
toolchain (see the note in :ref:`Option 2`).


.. _Option 2:

Option 2: Install from source
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you plan to develop in the repository or run the notebooks locally, you should install from source.

.. note::

    ``qiskit-mitigation`` contains a compiled Rust extension, which is built during installation from
    source. This requires a recent stable `Rust toolchain <https://www.rust-lang.org/tools/install>`__,
    for example installed with ``rustup``.

First, clone the ``qiskit-mitigation`` repository.

.. code:: sh

    git clone git@github.com:Qiskit/qiskit-mitigation.git

Next, upgrade pip and enter the repository.

.. code:: sh

    pip install --upgrade pip
    cd qiskit-mitigation

The next step is to install ``qiskit-mitigation`` to the virtual environment. If you plan to run the notebooks and their visualizations, install the
notebook dependencies.
If you plan on developing in the repository, install the ``dev`` dependencies.

Adjust the options below to suit your needs.

.. code:: sh

    pip install tox notebook -e '.[notebook-dependencies,dev]'

If you installed the notebook dependencies, you can get started by running the notebooks in the ``docs/`` directory.

.. code::

    cd docs/
    jupyter lab
