# Synthetic inverse spectroscopy
In the truncated charge basis, H/h=4EC(n−ng)²−EJ cosφ, with adjacent off-diagonal entries −EJ/2 (EJ and EC here are frequencies). Transition f01 is the difference of the two lowest eigenvalues. Seven offset-charge settings produce Lorentzian peaks fitted on a fixed acquisition grid; the eighth input includes a direct noisy g reading. No latent frequency is used as the fit initial guess.

For a separate KNN baseline, standardized training features are compared by Euclidean distance. The estimator is the distance-weighted average of the five nearest training targets. Training/holdout split is fixed (120/40 disjoint samples); the mean-of-training-targets baseline is reported. The default query is generated separately. This verifies a synthetic inverse pipeline, not identifiability or hardware precision. Strongly suppressed charge dispersion can make EJ/EC separately difficult to resolve. g is not inferred solely from f01.

Reference: Koch et al., [Phys. Rev. A 76, 042319 (2007)](https://arxiv.org/abs/cond-mat/0703002).
