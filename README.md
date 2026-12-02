# NMF vs. PCA on Olivetti faces — STOR 565 group project (code)

This repository holds the code behind the group report. We compare **PCA** (from class) with
**non-negative matrix factorization (NMF)** on the Olivetti faces (400 images of 40 people, 64 × 64
pixels), using one shared train/test split and one error definition: per-pixel test MSE on
**unclipped** reconstructions.

Everything is in **one notebook**, `STOR565_Project.ipynb`. Run it top to bottom.

Group 9: Lufei Wang, Qianhui Dai, Yijing Ren, Zheng Ni.

## What the notebook does

| Part | Content | Writes to |
|---|---|---|
| 1 | Data loading and a first PCA run (k = 50) | `pca_eigenfaces.png`, `pca_reconstruction_k50.png` |
| 2 | PCA analysis at k = 5, 10, 25, 50, 100 | `pca_results/` |
| 3 | NMF at k = 40 | `outputs/team_nmf/` |
| 4 | NMF analysis and the comparison with PCA | `p4_results/` |

## Folder layout

```text
project/
├── README.md
├── requirements.txt
├── STOR565_Project.ipynb           (the code; saved with outputs from one full run)
├── data/olivetti_preprocessed.npz
├── make_data.py                    (rebuilds / checks the data file)
├── report/STOR565_Report.pdf       (the report)
├── slides/                         (final talk slides exported from Google Slides:
│                                    STOR565_Slides.pptx = editable, with speaker notes;
│                                    STOR565_Slides.pdf = static copy, 15 pages)
├── results/                        (figures and tables from the saved run; large .npz files omitted)
└── (created when you run the notebook)  pca_results/  outputs/team_nmf/  p4_results/
                                         pca_eigenfaces.png  pca_reconstruction_k50.png
```

The `results/` folder is a copy of what the notebook writes, kept so the figures and tables can be read
without running anything; running the notebook writes fresh copies next to it.

The setup cell looks for the data in `.`, `data/`, `../data/` and `upload/`, and copies it to the two
places the notebook reads from (its own folder for Parts 1 and 2, and `data/` for Part 3).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Open `STOR565_Project.ipynb` and choose *Run All*. Everything runs on CPU; no GPU is needed.

### Tested environment

Last run end to end with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.2,
scikit-learn 1.9.1, threadpoolctl 3.7.0. Earlier runs used NumPy 2.3.2 / scikit-learn 1.7.1 and
scikit-learn 1.6.1; the reported numbers were identical. The fits use `random_state` and a one-thread BLAS limit
(`threadpool_limits(limits=1)`) so results do not depend on the number of cores.

## Data

`data/olivetti_preprocessed.npz` contains:

| Array | Shape | Meaning |
|---|---|---|
| `X_train`, `X_test` | 320 × 4096, 80 × 4096 | flattened 64 × 64 grayscale images, values in [0, 1] |
| `y_train`, `y_test` | 320, 80 | person id (40 people; 8 training and 2 test images each) |
| `train_idx`, `test_idx` | 320, 80 | positions of the images in the original 400-image order |

SHA-256: `85be22755fab6319247cbfc7174e5afaf43c9a30c2f40ef14160418f10be4eef`

Source images: Olivetti Faces, AT&T Laboratories Cambridge. The notebook asserts the split structure
(disjoint indices covering all 400 images, 8 + 2 images per person, values in [0, 1]) before using the
data. The split can be reproduced with
`train_test_split(np.arange(400), test_size=0.2, stratify=np.repeat(np.arange(40), 10), random_state=42)`;
we checked that this gives exactly the stored `train_idx` and `test_idx`.

**Data link and regeneration.** The course requires a data link with the code. The file is small
(1.8 MB), so submit it inside the archive or repository (`data/olivetti_preprocessed.npz`), and also cite
the public source of the images: Olivetti faces, AT&T Laboratories Cambridge, as distributed by
scikit-learn (`sklearn.datasets.fetch_olivetti_faces`; documentation:
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html).
`make_data.py` rebuilds the file from that public dataset and compares it with the stored one:
`python make_data.py --check` (needs internet once to download the images). The split recipe in it is
verified: it reproduces the stored `train_idx` / `test_idx` exactly. The comparison of the pixel arrays
with a fresh download has not been run in the environment where this repository was assembled (no
access to the download server); the script prints `MATCH` if the rebuilt file is identical.

## Where the report's numbers come from

| In the report | Notebook | Saved copy in `results/` |
|---|---|---|
| Table 1 (k = 40 comparison) | Part 4, Section 5 | `p4_results/comparison_k40.csv` |
| Table 2 (initialization and tolerance) | Part 4, Section 6.2 | `p4_results/init_sensitivity_k40.csv` |
| Fig. 1 (non-convexity example) | Part 4, Section 3 | `p4_results/08_nonconvex_example.png` |
| Fig. 2 (convergence, per-image errors) | Part 4, Sections 3.1 and 5 | `p4_results/04_convergence.png`, `06_paired_errors.png` |
| Fig. 3 (reconstructions) | Part 4, Section 5 | `p4_results/03_matched_reconstructions.png` |
| Fig. 4 (component counts) | Part 4, Section 6.1 | `p4_results/07_k_grid.png`, `k_grid.csv` |
| Fig. 5 (components), sparsity numbers | Part 4, Section 4 | `p4_results/01_components.png`, `sparsity_k40.csv` |
| Fig. 6 (one face as a sum) | Part 4, Section 4 | `p4_results/02_additive_reconstruction.png` |

## Run times

Measured on a 2-core cloud container, one run of the whole notebook:

| Part | Time | Writes to |
|---|---|---|
| 1 | a few seconds | `pca_eigenfaces.png`, `pca_reconstruction_k50.png` |
| 2 | ≈ 10 s | `pca_results/` |
| 3 | ≈ 25 s | `outputs/team_nmf/` |
| 4 | ≈ 7 min | `p4_results/` |

In Part 4 the slow sections are the component-count grid (6.1) and the initialization study (6.2);
together they account for most of the run time.

## What a correct run prints

If your output matches these numbers, the environment is working.

**Part 1:** PCA with 50 components, test MSE 0.003337.

**Part 2 (PCA, fitted on the training images; cumulative variance is training variance):**

| k | Train MSE | Test MSE | Cumulative variance |
|---|---|---|---|
| 5 | 0.008804 | 0.008860 | 0.540825 |
| 10 | 0.006621 | 0.006848 | 0.654674 |
| 25 | 0.003937 | 0.004565 | 0.794667 |
| 50 | 0.002331 | 0.003337 | 0.878398 |
| 100 | 0.001110 | 0.002503 | 0.942131 |

90% of the variance needs 62 components, 95% needs 111.

**Part 3 (NMF, k = 40; `nndsvda`, coordinate descent, 3000 iterations max, tol 1e-4, seed 42):**
1472 iterations, train MSE 0.00307863, test MSE 0.00394635, no convergence warnings.

**Part 4 (k = 40 comparison, test MSE):**

| Method | Test MSE | vs PCA |
|---|---|---|
| PCA, 40 components + mean | 0.003658 | — |
| PCA, 39 components + mean | 0.003696 | +1.0% |
| PCA without the mean (uncentered SVD), 40 components | 0.003658 | −0.005% |
| NMF, 40 components | 0.003946 | +7.9% |

Further Part 4 results: NMF's test MSE is above PCA's at every k tried, with the gap rising
from 1.9% (k = 5) to 17.5% (k = 100); the fits at k = 50 and 100 reach the iteration limit, so those
gaps are probably overstated. Across initializations and tolerances at k = 40 the gap is 5.5%
to 7.9%. PCA has the lower error on 74 of 80 test images. A typical image uses about 30 of the 40 NMF
patterns; in the first test face the largest contribution is 11.4% of the brightness, the top three 27%
and the top 20 87%. Section 3 also checks a two-number example, (1 − wh)², that shows why the NMF
objective is not jointly convex (error 0 at (2, 0.5) and (0.5, 2), 0.32 at their midpoint).

## Notes

- **Run in order.** Part 4 reuses the data and the k = 40 NMF model that Part 3 leaves in memory, and
  the parts share some variable names (`OUT`, `pca`, …), so run the notebook top to bottom. To re-run a
  single part, restart the kernel and run from the top.
- **ConvergenceWarnings are expected in Part 4, Section 6.** NMF fits at k = 50 and k = 100, the
  stricter-tolerance run, and the random-start runs reach the iteration limit. The notebook records this
  in a "Hit iteration cap" column and marks those points with hollow markers; their errors overstate
  what NMF could reach with more iterations.
- **The text of Part 4 is checked against the numbers.** The cell titled "Consistency check between the text
  and the computed values" fails if a claim in the written analysis is no longer supported by the run.
  If it fails after you change the data or settings, revisit the text rather than deleting the check.
- **Figures.** `p4_results/`: `01_components`, `02_additive_reconstruction`, `03_matched_reconstructions`,
  `04_convergence`, `06_paired_errors`, `07_k_grid`, `08_nonconvex_example`. Tables are saved as
  CSV (`comparison_k40`, `k_grid`, `sparsity_k40`, `init_sensitivity_k40`); `run_metadata.json` records the
  data hash, library versions and settings.
- **References.** The notebook and the report cite the same five sources; titles, authors, venues and
  pages were checked against publisher or archive pages.

## Common problems

- `FileNotFoundError` for the data file: put `olivetti_preprocessed.npz` in `data/` or next to the notebook.
- Tiny numerical differences on another machine are possible (different BLAS builds can change float
  rounding). Part 4 reports its cross-checks against Parts 2 and 3 as `True`/`False` without stopping
  the run; a `False` with differences in the last digits is not a bug, but a large difference is.
- The notebook takes several minutes (see "Run times"), almost all of it in Part 4; this is normal.

