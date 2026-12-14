#################
Qiskit Mitigation
#################

Qiskit Mitigation is a package for handling noise in quantum computations. It contains a set of techniques that can be used to build advanced or customized error mitigation pipelines directly with `samplomatic <https://github.com/Qiskit/samplomatic>`__. Specifically, it contains:

1. Implementations of Probabilistic Error Cancellation (PEC), Twirled Readout Error eXtinction (TREX), and Zero-Noise Extrapolation (ZNE) with Probabilistic Error Amplification (PEA) and gate folding amplification methods.
2. Functionality for computing a postselected noise channel, from circuit symmetries or spacetime checks, to be used with PEC to reduce sampling overhead `[1] <references_>`__.
3. Postselection using non-Markovian error checks to filter corrupted samples out of measured data.
4. Shaded lightcones (SLC) for bounding error impact and reducing PEC sampling overhead in exchange for bounded bias `[2] <references_>`__.
5. Support for expectation value calculation with advanced error mitigation.

Contributing
------------

The source code is available `on GitHub <https://github.com/Qiskit/qiskit-mitigation>`_.

The developer guide is located at `CONTRIBUTING.md <https://github.com/Qiskit/qiskit-mitigation/blob/main/CONTRIBUTING.md>`_
in the root of this project's repository.
By participating, you are expected to uphold Qiskit's `code of conduct <https://github.com/Qiskit/qiskit/blob/main/CODE_OF_CONDUCT.md>`_.

We use `GitHub issues <https://github.com/Qiskit/qiskit-mitigation/issues/new/choose>`_ for tracking requests and bugs.

License
-------

`Apache License 2.0 <https://github.com/Qiskit/qiskit-mitigation/blob/main/LICENSE.txt>`_

Deprecation Policy
------------------

We follow `semantic versioning <https://semver.org/>`_. We may occasionally make breaking changes in order to
improve the user experience. When possible, we will keep old interfaces and mark them as deprecated, as long
as they can co-exist with the new ones. Each substantial improvement, breaking change, or deprecation will be
documented in the `release notes <https://quantum.cloud.ibm.com/docs/api/qiskit-mitigation/release-notes>`_.

.. toctree::
   :hidden:

   Documentation home <self>
   Installation instructions <install>

.. toctree::
   :hidden:
   :caption: Guides

   Overview <guides/overview>
   PEC with TREX readout mitigation <guides/PEC_with_TREX.ipynb>
   PEC with non-Markovian error checks <guides/PEC_with_non_markovian_error_checks.ipynb>
   PEC with a custom boxing function <guides/PEC_with_custom_boxing_function.ipynb>
   PEC with shaded lightcones <guides/PEC_with_SLC.ipynb>

   ZNE with PEA <guides/pea_with_noise_learning.ipynb>
   ZNE with gate folding and custom extrapolation <guides/gate_folding_with_custom_extrapolation.ipynb>

   Postselection with non-Markovian error checks <guides/postselection_with_non_markovian_error_checks.ipynb>
   More shaded lightcones guides <guides/index>

.. toctree::
   :hidden:
   :caption: Tutorials

   Probabilistic error cancellation with shaded lightcones <https://quantum.cloud.ibm.com/docs/tutorials/pec-with-shaded-lightcones>
   Probabilistic error cancellation with logical noise models <https://quantum.cloud.ibm.com/docs/tutorials/probabilistic-error-cancellation-with-logical-noise-models>

.. toctree::
   :hidden:
   :caption: API reference

   Python API reference <apidocs/index>
   Release notes <release-notes>
   GitHub <https://github.com/Qiskit/qiskit-mitigation>

References
----------

.. _references:

1. Laurin E. Fischer, et al., `Spacetime mitigation of logical errors <https://arxiv.org/abs/2609.13108>`_, arXiv:2609.13108 [quant-ph].
2. Andrew Eddins, et al., `Lightcone shading for classically accelerated quantum error mitigation <https://arxiv.org/abs/2409.04401v1>`_, arXiv:2409.04401v1 [quant-ph].
