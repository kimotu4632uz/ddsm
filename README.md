# DDSM (Data-driven Dynamical Systems Modeling) <!-- omit in toc -->

[![Version](https://img.shields.io/badge/version-v0.1.2-1a7f37)](https://github.com/fumito100111/ddsm/releases)
[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub issues](https://img.shields.io/github/issues/fumito100111/ddsm)](https://github.com/fumito100111/ddsm/issues)
[![GitHub stars](https://img.shields.io/github/stars/fumito100111/ddsm?style=social)](https://github.com/fumito100111/ddsm/stargazers)

## Overview <!-- omit in toc -->

`DDSM` is a Python library for Data-driven Dynamical systems modeling.
This library provides tools for modeling and analyzing dynamical systems using data-driven approaches.

> [!NOTE]
> Estimators in `DDSM` are **fully compatible with the Scikit-learn API**.

## Table of Contents <!-- omit in toc -->

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
  - [Supported Estimators](#supported-estimators)
    - [EDMD](#edmd)
    - [OnlineEDMD / SVDOnlineEDMD](#onlineedmd--svdonlineedmd)
    - [gEDMD](#gedmd)
    - [SINDy](#sindy)
  - [Utilities](#utilities)
    - [OnlineSVD / WindowedSVD](#onlinesvd--windowedsvd)
    - [ddsm.utils.generator\_to\_eq](#ddsmutilsgenerator_to_eq)
- [References](#references)
- [Open Source Software](#open-source-software)
- [License](#license)

## Requirements

`DDSM` requires Python 3.12 or later.

## Installation

You can install the latest version of `DDSM` using pip (From GitHub):

```bash
python -m pip install git+https://github.com/fumito100111/ddsm.git@v0.1.2
```

> [!TIP]
> If you want to install a specific version, specify it after the `@` symbol.
> For example, to install version `v0.1.2`, use `@v0.1.2`.

## Usage

### Supported Estimators

- [EDMD](#edmd)
- [OnlineEDMD / SVDOnlineEDMD](#onlineedmd--svdonlineedmd)
- [gEDMD](#gedmd)
- [SINDy](#sindy)

> [!NOTE]
> For more details on how to use each estimator, please refer to the [samples](./samples) directory.

#### EDMD

```python
import numpy as np
from ddsm.dicts import MonomialsDict
from ddsm.estimators import EDMD

dt = 1.0e-3                 # Time interval between data points
x = np.random.rand(100, 2)  # Sample data at time t
y = np.sin(x)               # Sample target data at time t + dt

estimator = EDMD(
    psix_cls=MonomialsDict,
    psix_kwargs={"degree": 2},
    psiy_cls=MonomialsDict,
    psiy_kwargs={"degree": 2},
    reg='none'
)
estimator.fit(x, y)

K = estimator.right_K
L = estimator.left_L(dt=dt)
```

#### OnlineEDMD / SVDOnlineEDMD

Both estimators update the operator for each new snapshot pair, with exponential forgetting of old data.
`OnlineEDMD` uses recursive least squares, and `SVDOnlineEDMD` uses the incremental SVD.

```python
import numpy as np
from ddsm.dicts.monomials import MonomialsDict
from ddsm.estimators import OnlineEDMD

x = np.random.rand(100, 2)  # Sample data at time t
y = np.sin(x)               # Sample target data at time t + dt

estimator = OnlineEDMD(
    psix_cls=MonomialsDict,
    psix_kwargs={"degree": 2},
    psiy_cls=MonomialsDict,
    psiy_kwargs={"degree": 2},
    rho=0.99
)
estimator.fit(x[:20], y[:20])          # Initialize with the first data
estimator.partial_fit(x[20:], y[20:])  # Update with new data

K = estimator.right_K
```

> [!NOTE]
> `rho` follows the definition of each original paper.
> `SVDOnlineEDMD(rho=r)` and `OnlineEDMD(rho=r**2)` apply the same weights to the data.

#### gEDMD

```python
import numpy as np
from ddsm.dicts import MonomialsDict
from ddsm.estimators import gEDMD

dt = 1.0e-3                 # Time interval between data points
x = np.random.rand(100, 2)  # Sample data at time t
y = np.sin(x)               # Sample target data at time t + dt
dx = (y - x) / dt           # Sample derivative data at time t

estimator = gEDMD(
    psi_cls=MonomialsDict,
    psi_kwargs={"degree": 2},
    reg='lasso',
    reg_kwargs={"alpha": 0.1}
)
estimator.fit(x, dx)

L = estimator.right_L
K = estimator.left_K(dt=dt)
```

#### SINDy

```python
import numpy as np
from ddsm.dicts import MonomialsDict
from ddsm.estimators import SINDy

dt = 1.0e-3                 # Time interval between data points
x = np.random.rand(100, 2)  # Sample data at time t
y = np.sin(x)               # Sample target data at time t + dt
dx = (y - x) / dt           # Sample derivative data at time t

estimator = SINDy(
    psi_cls=MonomialsDict,
    psi_kwargs={"degree": 2},
    threshold=0.1,
    max_iter=20
)
estimator.fit(x, dx)

L = estimator.right_L
```

### Utilities

For more examples of DDSM utilities, see the [samples](./samples) directory.

#### OnlineSVD / WindowedSVD

Each column is one sample. Both classes represent a real matrix as
`(U * s) @ V.T`. The options `criterion`, `threshold` and `max_rank` apply to
each local SVD. Use `expand_basis=False` to project updates onto the existing
left singular subspace. Otherwise, `residual_tol` controls which new directions
enter the basis before truncation.

```python
import numpy as np
from ddsm.utils import OnlineSVD, WindowedSVD

A = np.random.default_rng(0).normal(size=(5, 12))
online = OnlineSVD(rho=0.99, criterion="relative", threshold=1e-8, store_v=False)
online.initialize(A[:, :4])
u_small, vt_small = online.append(A[:, 4])

window = WindowedSVD(window_size=4, refresh_step=8)
window.initialize(A[:, :4])
window.append(A[:, 4])                    # Replace the oldest sample
window.replace_column(index=2, x=A[:, 5])  # Edit a physical slot without advancing
ordered = window.reconstruct()[:, window.chronological_indices()]
```

`OnlineSVD` multiplies previous columns by `rho` for each new sample
(`0 < rho <= 1`, default `1.0`). Both initialization methods preserve the
supplied weights. Even the first block passed to `append` is weighted in
column order. Each block uses one SVD, so truncation can differ from sequential
updates.

`OnlineSVD.append` accepts a column or a block and returns the small SVD factors
even when `store_v=False`. With `store_v=True`, the updated right factor is
`block_diag(V_old, I) @ vt_small.T`. Use `initialize_from_svd(U, s, V)` to
start from known factors, or supply `n_samples` when omitting `V`.

`WindowedSVD` requires a complete window before the first update. Pass exactly
`window_size` columns in chronological order to `initialize`, or call
`initialize_from_svd(U, s, V)` with `window_size` rows in `V`. The latter stores
the reconstructed matrix. Each `append(x)` replaces the oldest column and
advances the cursor. The window always retains `V` and uses no forgetting.
For truncated decompositions, `revise_old_column="stored"` subtracts the saved
column during replacement and `"svd"` subtracts its current approximation.
Call `refresh()` to recompute the decomposition from the stored window.

Both classes require new columns and the input dimension of `apply_left_transform(R)`
to match the current row count. Call `expand_rows(new_dim)` first to zero-pad
past columns to a larger row count. This preserves the singular values and
right singular vectors, and also pads the stored matrix in `WindowedSVD`.

#### ddsm.utils.generator_to_eq

This function converts a generator matrix obtained into a system of equations, separating the drift and diffusion terms.

```python
import numpy as np
from ddsm.dicts import MonomialsDict
from ddsm.estimators import gEDMD
from ddsm.utils import generator_to_eq

dt = 1.0e-3                 # Time interval between data points
x = np.random.rand(100, 2)  # Sample data at time t
y = np.sin(x)               # Sample target data at time t + dt
dx = (y - x) / dt           # Sample derivative data at time t

estimator = gEDMD(
    psi_cls=MonomialsDict,
    psi_kwargs={"degree": 2},
    reg='lasso',
    reg_kwargs={"alpha": 0.1}
)
estimator.fit(x, dx)

right_L = estimator.right_L
psi = estimator.psi_
eq = generator_to_eq(right_L, psi)
print('----- Drift Term -----')
print(eq.drift)
print('----- Diffusion Term -----')
print(eq.diff)
```

## References

1. Williams, M. O., Kevrekidis, I. G., & Rowley, C. W. (2015). A Data-Driven Approximation of the Koopman Operator: Extending Dynamic Mode Decomposition. *Journal of Nonlinear Science*, 25, 1307-1346.

2. Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *Proceedings of the National Academy of Sciences (PNAS)*.

3. Klus, S., Nüske, F., Peitz, S., Niemann, J. H., Clementi, C., & Schütte, C. (2020). Data-driven approximation of the Koopman generator: Model reduction, system identification, and control. *Physica D: Nonlinear Phenomena*, 406, 132416.

4. Zhang, H., Rowley, C. W., Deem, E. A., & Cattafesta, L. N. (2019). Online Dynamic Mode Decomposition for Time-Varying Systems. *SIAM Journal on Applied Dynamical Systems*, 18(3), 1586-1609.

5. Alfatlawi, M., & Srivastava, V. (2020). An Incremental Approach to Online Dynamic Mode Decomposition for Time-Varying Systems with Applications to EEG Data Modeling. *arXiv preprint arXiv:1908.01047*.

## Open Source Software

`DDSM` uses the following open source software:

- [NumPy](https://numpy.org/)
- [SymPy](https://www.sympy.org/)
- [SciPy](https://scipy.org/)
- [Scikit-learn](https://scikit-learn.org/)

## License

This project is licensed under the `MIT License`.
See the [`LICENSE`](LICENSE) file for details.
