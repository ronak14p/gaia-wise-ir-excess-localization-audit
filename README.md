# Where is the excess? A localization test of seven Hephaistos fields and a random Gaia DR3 sample

Ronak Patel · Avon Labs

[Paper](paper/gaia-wise-ir-excess-localization-audit.pdf) · [Standalone LuaLaTeX source](paper/gaia-wise-ir-excess-localization-audit.tex) · [Execution receipt](RUN_RECEIPT.md)

Only one of 2,412 eligible random stars passed the infrared screen. Its long-wave peaks did not localize to the star. Two known galaxy blends escaped the warning in the benchmark cohort. The screen rate constrains a measured selection outcome, not the prevalence of engineered structures.

## Offline reproduction

The reference run used CPython 3.14.8 on a CPU. Verify package integrity first.

```sh
sha256sum -c SHA256SUMS.txt
python3 fetch_public_data.py --verify
```

Install [the pinned environment](requirements.txt) once. Both reductions can then run disconnected. Do not use Python optimization mode because the checkers use assertions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 CUDA_VISIBLE_DEVICES=""
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python verify_primary.py
.venv/bin/python verify_independent.py
```

The two checkers use only the frozen inputs and compare their recomputations to the same results. A standard-library checksum test remains available without the scientific packages. Do not regenerate the reference results to make an assertion disappear. To repeat the science requests in a separate empty directory, run the fetch script from there with --fetch. Requerying can take many minutes. Transient outages, service row order and catalog revisions may change byte hashes. Recheck IDs, units and matching first. The request generator aborts if the Gaia roster changes. A new snapshot is not part of this freeze.

## Contents

- [fields.csv](fields.csv) provides cross-survey diagnostics, model intervals and anomaly scores. Read Gaia IDs as strings. Index 0–6 corresponds to A–G. Eligibility and color/SNR passage are separate conditions. A warning is the localization or neighbor flag.
- [visits.csv](visits.csv) contains NEOWISE visit medians. [results.json](results.json) contains the reference calculations. Derived tables and figures can be recreated with [tabulate_results.py](tabulate_results.py) and [figures.py](figures.py) using the same environment. The former exports values from the primary result. The latter also reads photometry and images.
- [raw](raw/) contains each compressed response and its query sidecar. The 13 follow-up indices are fixed by the manuscript. Upload rows and field centers are generated in [fetch_public_data.py](fetch_public_data.py). The two binary VOTables contain pairs of big-endian doubles. FITS files retain WCS and observing metadata.
- [SHA256SUMS.txt](SHA256SUMS.txt) covers all distribution files except itself. For the original compression hashes see the execution receipt.
- The supplied Letter PDF uses Chromium and local KaTeX. To typeset an alternate edition, run LuaLaTeX on the source in a clean directory with DejaVu Serif and DejaVu Sans Mono installed. It writes three figure PDFs and intermediate hex files there. Pagination may differ.

## Licensing

See [LICENSE](LICENSE) for the MIT code license and CC BY 4.0 terms for the paper and original figures. Third-party data retain their own terms.

## results.json conventions

- rates contains passing random indices and the stratum dictionary. Each record holds random N, eligible N, screen hits, occupied and red offsets for all, occupied and red offsets for eligible, one-sided 95% screen upper bound, 97.5% occupation upper bound, conditional upper bound at perfect unmasked efficiency, then two-sided 95% intervals for screen, occupied and red rates among eligible.
- features stores reference sample sizes for colors and motion, then per-field [four scores, upper counts, motion discrepancy, motion upper count, CatWISE distance, additional CatWISE count, additional primary unWISE count]. The score order is residual, Mahalanobis, 20-NN, forest. Reference counts include self where applicable.
- depth maps temperature/ratio to [eligible depth subset size, screen hits, occupied shifts, conditional upper]. A bound of 1 means uninformative. controls stores fitted offsets in east and north arcsec by band and row index.
- Each targets record has a source ID, flags and context [AllWISE designation, W1−W3, W3 S/N, W4 S/N, b, nominal pc, CatWISE secondary distance/color pairs, PS1 ID/east/north/i/z rows, ancillary catalog records]. A missing ancillary key denotes unavailable coverage. Missing PS1 magnitudes use the catalog sentinel −999.
- sed lists β=0 then β=1. Each stores minimum χ², temperature, luminosity ratio, total 25.5 μm mJy and photosphere-only χ². The three interval arrays are [2.5%, 50%, 97.5%].
- neo stores retained exposures, visits, span in years, three [scatter, slope, formal slope error] arrays for W1, W2 and color (magnitudes and magnitudes/year), correlation, then visit triples. images lists W1, W3 and W4 maxima [east,north] in arcsec. field stores PS1 [annular count, occupied offsets, distances at 2–12 arcsec] or null, radio distances, occupied radio offsets, then ZTF [N, median, raw MAD] by filter.
