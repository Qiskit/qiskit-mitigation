###############
Method overview
###############

.. image:: ../images/lightcones.png
   :alt: Shaded lightcones
   :align: center

In the context of probabilistic error cancellation (PEC), shaded lightcones
are similar to conventional binary lightcones in that not mitigating errors outside the
lightcone can reduce the variance (i.e. sampling cost). Lightcone shading allows this strategy to
be pushed further by assigning scales to Pauli error generators within the causal lightcone.
Errors that are assigned smaller scales have less effect on the observable; truncating them from the
noise model can reduce variance (i.e. sampling cost) at the cost of some bias. The `qiskit_mitigation.slc` module
gives users the ability to do lightcone shading and control the tradeoff between sampling cost and bias.

----------------------------------------------------------------------------------------------------

Shaded lightcones are calculated and used in 5 steps:

1. Compute a bound on the effect of each Pauli error term on the observable at the end of the circuit (forward bound)
2. Compute a bound on the effect of each Pauli error term on the initial state at the beginning of the circuit (backward bound)

.. image:: ../images/bounds.png
   :alt: Bounds
   :align: center

3. Approximate a bias contribution for each Pauli error term using the forward/backward bounds and the term's error rate

.. image:: ../images/merge_bounds.png
   :alt: Merge bounds
   :align: center

4. Prioritize error terms based on their error rate and bounds. Truncate terms from the noise model which have the least effect on the observable expectation value until the user-specified bias tolerance is hit. Alternatively, one can add the most impactful error terms to a noise model until the user-specified sampling cost budget is filled.

.. image:: ../images/prioritize_and_truncate.png
   :alt: Prioritize and truncate
   :align: center

5. Mitigate the truncated noise model. Using the [directed execution model](https://quantum.cloud.ibm.com/docs/ibm-quantum-compute/directed-execution-model) from Qiskit Runtime, specifying error terms to ignore during PEC sampling is straightforward. See the [tutorial](https://quantum.cloud.ibm.com/docs/tutorials/pec-with-shaded-lightcones) for details.

.. image:: ../images/reduced_pec.png
   :alt: Reduced PEC
   :align: center
