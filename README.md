# Delayed Gossip from Scratch on Sparse Dynamic Graphs

Ronak Patel · Avon Labs · ronak@avonlabs.com

[Read the paper](paper/main.pdf) or inspect the [source](paper/main.tex).
The [numerical companion](scripts/verify_and_run.py) generates all experiments
locally using synthetic data, fixed seeds and fresh weights.

## Reproduce

The reference run used Python 3.14.8, NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0,
Matplotlib 3.11.2 and Tectonic 0.17.0. The checks below also use Poppler and
GNU coreutils. Tectonic needs a populated package cache for offline compilation.

Run from the repository root. Verify the supplied manifest before regenerating it.

~~~sh
sha256sum --check SHA256SUMS.txt
mkdir -p .cache
cp SHA256SUMS.txt .cache/reference.txt
python scripts/verify_and_run.py
SOURCE_DATE_EPOCH=1797724800 tectonic paper/main.tex
python scripts/verify_and_run.py --manifest-only
sha256sum --check .cache/reference.txt
pdfinfo paper/main.pdf
pdftotext -f 1 -l 1 paper/main.pdf -
~~~

The fixed epoch controls PDF timestamps. Numerical libraries, fonts, renderer
versions and TeX bundles can affect byte-level replay. The manifest excludes
itself. The ordinary run writes checksums for all available deliverables.
The manifest-only option refreshes the list after compilation without rerunning
training. Do not disable Python assertions.

## Data guide

[Results](data/results.json) contain the following records.

- **budget** holds the certificate minima, finite search limits and cost curves.
  The price is the exposed cost of one completed exchange in compute ticks.
- **actual_cost** contains the exact feasible optima from rational polynomial
  root counts. Solutions list cost, horizon and nominal period. Period 11 also
  represents all larger periods in this finite search.
- **boundary** includes spectral checks ordered by period, delay, minimum
  eigenvalue and dimensionless step limit. The logistic stress run injects
  a single large signed impulse to excite the alternating mode.
- **witness** compares the four-cycle formula with direct iteration and
  reports the final deterministic tracking norm.
- **crossover** stores paired network and centralized scores in that order,
  their ratios and paired standard errors. Each horizon starts a fresh run.
  The affine approximation returns below two one grid interval earlier than
  the nonlinear measurements.
- **matched_work** fixes the total number of worker gradient samples.
- **mlp** holds the complete mixing matrices, spectral gaps and training traces.
  Its columns field defines the order of the measurements. Disagreement is
  the average squared distance to the mean model. Class skew changes the
  initial gradient dispersion, which is a pointwise measurement.

The figures show [cost and ring bias](figures/design.pdf), [logistic training
and instability](figures/logistic.pdf) and [neural training](figures/swarm.pdf).

## Interpretation

One snapshot can be outstanding. Workers update independently and commit
the balanced gossip correction together. The nominal period is K and the
realized number of ticks per block is K plus the delivery delay. A guarantee
for this model does not extend automatically to overlapping or unbalanced
messages. The non-convex cap and crossover are sufficient conditions.
The exact spectral boundary concerns quadratic dynamics. Integer cost
minimization is exact for the stated certificate and price model.
Experiments measure logical work and training objectives, without hardware
timing or claims about generalization.
