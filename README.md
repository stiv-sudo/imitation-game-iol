# The Imitation Game: target response of IOL power calculation methods

Code of the article *The Imitation Game: Unmasking, Controlling and Tuning Artificial Intelligence Models for Intraocular Lens Power Calculation* (preprint, DOI to be added).

- `methods.py`: the Methods section, function by function.
- `reproduce.py`: the Nidek series, whole series and the two experiments (bias, constant).

## Contents of `methods.py`

| Article | Function |
|---|---|
| Vergence law, η_law | `eta_law(K, d, R)` |
| η of a series, quadratic regression | `eta_series(t)` |
| Target response, forward and inverse | `kappa_F(forward, q)`, `kappa_I(inverse, q)` |
| Vergence term V, conversion W(R) and its inverse | `V`, `W`, `W_inverse` |
| Norrby regression, constrained or unconstrained response | `norrby(t, constrained, m)` |
| Model without an equation (TabICL), constrained or unconstrained response | `in_context(make, t, constrained, m)` |
| Bias expected from κ | `expected_bias(kappa, delta_R, eta)` |
| Signal-to-noise ratio and expected attenuation | `signal_to_noise`, `attenuation` |

`m` sets the response to a multiple of its reference value (0.7 for Norrby, the law for TabICL); the model is refitted.

The only numbers in the code are those of the article: 1336, the vertex distance of 12 mm, the slope 0.7 of the Norrby regression, the shifts of 1 D of power and 0.7 D of refraction used to read a slope, and the lens thickness of 4.63 mm given to the Nidek series. Nothing is tuned.

## Run

```
python reproduce.py            # Norrby regression; requires numpy and pandas
python reproduce.py tabicl     # TabICL; requires tabicl (the article used 2.1.1)
```

Data: the Nidek series (2132 eyes, CSV) is on Zenodo, https://doi.org/10.5281/zenodo.25160097. Download `nidek_eyecee_one_2132.csv` next to `reproduce.py`, or set `DATA` to its URL. The two public series (Vivinex and SA60AT) are on figshare, https://doi.org/10.6084/m9.figshare.22093019.

Every eye is predicted by a model fitted without any eye of the same patient.

## Any model

`in_context(make, ...)` takes any regressor with `fit` and `predict`:

```python
from sklearn.linear_model import LinearRegression
inverse, forward = in_context(LinearRegression, train)      # constrained response
kappa = kappa_I(inverse, eyes)
```

`kappa_I` and `kappa_F` read the response of any method given as a function `inverse(q, R)` or `forward(q, P)`.

## For an agent

Read the CSV from its address (`pandas.read_csv(url)`), rename `IOL_power` to `P` and `postop_SE` to `R`, add `d = ACD + 4.63 / 2`,
leave the whole `patient` out when predicting an eye, and call the functions of `methods.py`. Nothing else is needed.

## Not in this repository

- The seven formulas: their predictions were read from the online calculator of the ESCRS and are not redistributed.
- The figures, the tables, the statistical tests, and the experiments on added noise and on the amount of data.

## References

- Vergence equation (`eta_law`, `V`, `W`): Fyodorov SN, Galin MA, Linksz A. Calculation of the optical power of intraocular lenses. Invest Ophthalmol. 1975;14(8):625-628.
- Lens position, d = ACD + LT / 2: Olsen T, Hoffmann P. C constant: new concept for ray tracing-assisted intraocular lens power calculation. J Cataract Refract Surg. 2014;40(5):764-773. doi:10.1016/j.jcrs.2013.10.037
- Norrby regression (`norrby`): Norrby S. Norrby formulas for IOL power calculation. In: Aramberri J, Hoffer KJ, Olsen T, Savini G, Shammas HJ, eds. Intraocular Lens Calculations. Cham: Springer; 2024:705-715.
- TabICL: Qu J, Holzmüller D, Varoquaux G, Le Morvan M. TabICL: a tabular foundation model for in-context learning on large data. In: Proceedings of the 42nd International Conference on Machine Learning; 2025. arXiv:2502.05564.
- TabICL, version 2: Qu J, Holzmüller D, Varoquaux G, Le Morvan M. TabICLv2: a better, faster, scalable, and open tabular foundation model. In: Proceedings of the 43rd International Conference on Machine Learning; 2026. arXiv:2602.11139.
- Attenuation (`attenuation`): Fuller WA. Measurement Error Models. New York: Wiley; 1987. doi:10.1002/9780470316665
- Public series: Langenbucher A, Szentmáry N, Cayless A, Wendelstein J, Hoffmann P. Formula constant optimisation techniques including variation of keratometer or corneal refractive index and consideration for classical and modern IOL formulae. PLoS One. 2023;18(2):e0282213. doi:10.1371/journal.pone.0282213
- Public series, data: Langenbucher A. Minimal dataset for PONE-D-22-32900R1. figshare; 2023. doi:10.6084/m9.figshare.22093019

## Licence

MIT licence (see LICENSE).

## How to cite

Please cite the manuscript: Garnier S. The Imitation Game: Unmasking, Controlling and Tuning Artificial Intelligence Models for Intraocular Lens Power Calculation. [preprint, DOI to be added].
