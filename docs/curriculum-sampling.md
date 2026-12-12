# Shifting Gaussian curriculum sampling

`envs.curriculum_sampling.ShiftingGaussian` is an opt-in, task-independent JAX
sampler for a physical parameter whose distribution moves across a fixed range.
For example, a task can sample a bore radius at reset:

```python
from envs.curriculum_sampling import ShiftingGaussian

bore = ShiftingGaussian(
    lower=0.00655,
    upper=0.010,
    start_mean=0.010,
    end_mean=0.00655,
    std=0.0004,
    minimum_probability=0.05,
)
radius_m = bore.sample(reset_key, curriculum_progress)
```

![Example shifting Gaussian bore-radius curriculum](figures/shifting-gaussian.png)

[Download the example figure as a PDF](figures/shifting-gaussian.pdf).

At progress 0 the underlying Gaussian mean is `start_mean`; at 1 it is
`end_mean`. Intermediate means interpolate linearly, and progress outside
`[0, 1]` is clamped. Endpoints may be reversed or equal. The Gaussian has the
configured standard deviation before truncation and is sampled conditional on
the fixed bounds, rather than clipping an unbounded draw. Consequently, its
actual sample mean and standard deviation change near a bound; a mean exactly
at the bound produces a half-Gaussian there. Bounds, means and standard
deviation must be finite, bounds ordered, standard deviation positive and both
means within the bounds. An optional `minimum_probability` in [0, 1] mixes in
an exact lower-bound sample; its default is zero. This changes the mixture's
mean and variance. All physical values use the task parameter's units.

Supply a fresh JAX key for each independent draw. `sample` works with `jit` and
`vmap`; its optional `shape` is static under JIT. For vector progress, `vmap`
over independently split keys and progress values. The task owns when to sample,
how to apply the parameter and how to record its configuration in its versioned
contract. Evaluation must use its own explicit domain and disjoint seeds.

This utility generalizes the prepared insertion experiment's truncated Gaussian
and 5% exact-minimum mixture. That preparation covers one fixed-mean stage; the
linear shift across stages is defined here. It does not change the canonical
WorkbenchReach curriculum or establish training success. The saved source
evidence uses its existing stage domains.
