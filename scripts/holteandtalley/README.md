# holteandtalley (vendored)

Python port of the Holte & Talley (2009) mixed-layer-depth algorithm by Garrett Finucane,
from <https://github.com/garrettdreyfus/python-holteandtalley> (commit baab854, 2019; MIT licence,
see `LICENSE`). Copied here because the published package (0.0.3) no longer runs with numpy 2.

Changes from upstream, for numpy >= 2 only (the algorithm is unchanged):

- `profile.py`: `if out[1]:` -> `if len(out[1]):` (truth value of a possibly empty residual array)
- `salinityProfile.py`: `np.round_` -> `np.round` (removed in numpy 2.0)

Holte, J., and L. Talley (2009). A new algorithm for finding mixed layer depths with applications
to Argo data and Subantarctic Mode Water formation. *J. Atmos. Oceanic Technol.* 26, 1920–1939.
