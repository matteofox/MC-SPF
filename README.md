# MC-SPF: Monte Carlo Spectral Photometric Fitter

MC-SPF is a Python-based tool for fitting Spectral Energy Distributions (SEDs) of galaxies using detailed stellar population models. It supports both photometric and spectroscopic data fitting, leveraging advanced nested sampling algorithms to explore the parameter space and estimate Bayesian evidence.

## Features

-   **Multi-Modal Fitting**: Fit photometry and spectroscopy.
-   **Robust Solvers**: Supports multiple nested sampling backends:
    -   `dynesty` (default) - Pure Python, installed with MC-SPF. Use it if you do not want extra library dependencies.
    -   `polychord` (via `pypolychord`) - Suggested for complex posteriors.
    -   `multinest` (via `pymultinest`) - Kept for legacy purposes.
    -   `ultranest` - Experimental support.
-   **Parallel Processing**: Accelerate `dynesty` fits using multiple CPU cores with the `--ncores` flag. For `polychord` and `multinest`, use `mpirun -np X mc-spf ...`.
-   **Visualization**: Includes plotting tools (`PLOT`) to visualize SEDs, Star Formation Histories (SFHs), and corner plots of posterior distributions.
-   **Modular Design**: Easily extensible for new models and filters.

## Installation

### Prerequisites

Ideally, use a dedicated Conda environment:

```bash
conda create -n mcspf python=3.13
conda activate mcspf
```

### Install from Source

Clone the repository and install the package:

```bash
git clone https://github.com/matteofox/MC-SPF.git
cd MC-SPF
python -m pip install .
```

*Note: If you encounter build isolation issues, try installing with `pip install . --no-build-isolation`.*

## Usage

The main executable script is `mc-spf`.

### Basic Command Structure

```bash
mc-spf <CATALOG> <FILTERS> <MODE> [OPTIONS]
```

-   `CATALOG`: Path to the input FITS catalog file (e.g., `TESTDATA_phot.fits`).
-   `FILTERS`: Path to the filter definition file (e.g., `filters.txt`).
-   `MODE`: Operation mode (see below).

### Operational Modes

-   `FIT`: Standard fitting mode (Simultaneous Photometry + Spectroscopy if available).
-   `FITPHOT`: Fit only Photometric data.
-   `FITSPEC`: Fit only Spectroscopic data.
-   `PLOT`: Plot results from a previous fit (requires outputs from FIT, at least`post_equal_weights.dat` and `stats.dat`).
-   `PLOTMINIMAL`: Simplified plotting mode.

### Key Options

-   `--outdir <DIR>`: Directory for output files (default: `./`).
-   `--solver <SOLVER>`: Choose nested sampling backend. Options: `dynesty` (default), `multinest`, `ultranest`, `polychord` (MPI with `mpirun`).
-   `--ncores <N>`: Number of cores to use for `dynesty` solver (default: 1).
-   `--objlist <ID>`: Run only for specific object IDs (comma-separated, e.g., `1741,770`).
-   `--nlive <N>`: Number of live points for the sampler (default: 500).
-   `--sampeff <FLOAT>`: Sampling efficiency (default: 0.7).
-   `--photres <R>`: Maximum resolution R=lambda/dlambda (pixel sampling) of the model grid used for photometry (default: 5000, 0 for the native grid). Spectra always use the native resolution of the models.
-   `--sfh2 <FILE>`: Second SFH grid (e.g. a burst) summed to the one given in `--sfh`, see below.
-   `--emimetal <Z>`: Emission line metallicity (absolute Z), it fixes `logZ_gas`. By default `logZ_gas` is tied to the stellar metallicity, see below.
-   `--addigmtrans`: Add the mean IGM transmission of Inoue et al. (2014) to the models, both photometry and spectra (default: off). The Lyman alpha line is not well described by a mean transmission, it is better to mask it in the spectra.
-   `--priors <FILE>`: Priors file, see below. It replaces the old `--avrange`, `--fescrange`, `--sigrange`, `--velrange` and `--sfhparNrange` options (deprecated).
-   `--write_models`: Write best-fit model spectra to FITS files.
    Use '-h' to see more options.

### Priors File

One line per parameter: name, type, values. Parameters not in the file keep their default range.

```
# name     type    values
Av         free    0  3        # flat prior between 0 and 3
fesc       fixed   0           # not fitted
lnf1       gauss   0  0.5      # Gaussian prior (optional min max after sigma)
sigma_gas  tied    sigma  1    # sigma_gas = 1*sigma, not fitted
Av_extra   tied    Av  1.17    # Av_extra = 1.17*Av, not fitted (this is the default)
logZ       pdf     logz.txt    # prior read from a file (optional min max after the file)
```

The file of a `pdf` prior has two columns: the parameter value (increasing) and its probability density, in any normalisation. Further columns are ignored. The path is relative to the priors file. The prior is cut to the range of the model grid (or to the default range of the parameter) and to `min max` if given.

A parameter can be tied only to a free or fixed parameter. Fixed and tied parameters are not seen by the solver, so the fit is faster. They are still written in the output files.

### Parameters

The columns of the output files are: the SFH parameters (`PAR1`, `PAR2`, ... of the model grid, then `SFH2FAC` if `--sfh2` is given), `Av`, `Av_extra`, `Dale_alpha`, `lMstar`, `sigma`, `vel`, `sigma_gas`, `age_gas`, `ion_gas`, `logZ_gas`, `fesc`, `lnf1`, and `lnf2` only for objects with two spectra.

The first line of `post_equal_weights.dat` has the parameter names. Fits made before `logZ_gas` was added (no names line) can still be plotted: `logZ_gas` is taken from the priors (e.g. `--emimetal`).

A SFH parameter called `METAL` is the stellar metallicity. If its values are all positive they are taken as absolute Z and converted to `logZ` = log(Z/Zsun), with Zsun from the `ZSUN` keyword of the primary header (default 0.02).

`logZ_gas` is the metallicity of the emission lines, log(Z/Zsun) with the same Zsun of `logZ`, interpolated in the CLOUDY tables. The solar value of each table (0.019 for 2017, 0.0142 for 2018) is taken into account, so `logZ_gas tied logZ 1` means the same absolute Z. The default is `logZ_gas tied logZ 1` if the grid has a `METAL` parameter, otherwise it is fixed to the `METAL` keyword of the models (solar if not given). `--emimetal` and the priors file replace the default.

SFH parameters with a name starting with `L` (e.g. `LQTAU`, `LQAGE`) are in log. The priors and `post_equal_weights.dat` are in log too, while the outputs of `PLOT` (`Fit_values.txt`, the printed values and the corner plot) and `WRTMODELS` are in linear units (`QTAU`, `QAGE`).

### Two SFH grids

With `--sfh2` the models of a second grid are added to the main grid. The parameters of the second grid (`PAR1`, ... in its primary header) must be parameters of the main grid, e.g. a burst grid with `TRUNCAGE` and `METAL` added to a main grid with `TRUNCTAU`, `TRUNCAGE` and `METAL`. The values can be different (e.g. a finer spacing in age), but they must cover the range of the main grid. Both grids are read in the same way (spectra and `MSTAR`, the surviving mass per unit formed mass, and a `_sfh.fits` file for the plots).

`SFH2FAC` is the mass formed in the second SFH divided by the mass formed in the first one (default prior 0-1, it can be changed in the priors file). `lMstar` is the total surviving mass and the SFH in the plots is the sum of the two.

## Examples

### 1. Simple Fit

Fit object 1741 from the test catalog using the default `dynesty` solver:

```bash
cd testdata
mc-spf TESTDATA_phot.fits filters.txt FIT --objlist 1741
```

### 2. Parallel Fit with Dynesty

Fit the same object using `dynesty` on 4 cores:

```bash
cd testdata
mc-spf TESTDATA_phot.fits filters.txt FIT --ncores 4 --objlist 1741
```

### 3. Visualizing Results

Generate summary plots for the fitted object. This mode automatically detects the solver output format:

```bash
cd testdata
mc-spf TESTDATA_phot.fits filters.txt PLOT --objlist 1741
```

## Output Structure

The code generates two main output directories:
-   `Fits/`: Contains posterior samples (`post_equal_weights.dat`), statistics (`stats.dat`), and resumed run data.
-   `Plots/`: Contains PDF summary plots (`idXXXX_summary.pdf`) and best-fit value tables.

## Authors

-   Matteo Fossati (UNIMIB) Contact for correspondence matteo.fossati@unimib.it
-   J.T. Mendel (ANU)
-   Davide Tornotti (UNIMIB)
