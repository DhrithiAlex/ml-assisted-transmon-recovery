# ML-assisted transmon parameter recovery

A **synthetic numerical regression** study, not experimental spectroscopy. The charge-basis model uses H/h = 4 EC (n-ng)^2 - EJ cos(phi) in GHz. A Lorentzian and additive Gaussian noise are an illustrative observation model. The same 0.5–12 GHz grid is used for every sample; peak initialization uses the measured maximum, not the true transition frequency. The input includes a direct noisy measurement of g. Good g prediction is therefore not evidence of spectroscopic inference of the coupling. EJ and EC can be weakly identifiable from f01 alone, especially when charge dispersion is small.

## Reproduce

Python 3.10+, install with `python -m pip install -e .`, then run `transmon-recovery --samples 600` or `python scripts/run_pipeline.py --samples 600`. The output directory includes figures and actual held-out metrics in metrics.json, with a mean-EJ/EC and direct-g baseline. Models are seeded, and train/test splits are disjoint. Do not interpret earlier figures or logs as results of this revised pipeline.

Tests: `python -m unittest discover -s tests -v`. The tests cover the Hamiltonian, noiseless peak recovery, cutoff convergence and seeded dataset generation. Hardware performance and out-of-distribution recovery are not established. MIT license retained.
