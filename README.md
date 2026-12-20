# Supercell environments with PCA, NMF, and UMAP

This project asks if UMAP preserves more local structure than PCA and non-negative matrix factorization (NMF) in 2D maps of severe right-moving supercell environments. Another analysis compares how fixed-layer and effective-layer Significant Tornado Parameter (STP) rank soundings associated with significant tornado reports (F/EF2–5). The [Experiment Card](output/pdf/CSE5104-Experiment-Card.pdf) shows the 13-column comparison. 

## Reproduce the Experiment Card analysis

From the project root, use Python 3.12 and the pinned [requirements.txt](requirements.txt).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m supercell download
python -m supercell matched-sensitivity
```

The download command verifies the published release and extracts `data/Sig_RM_Sup.nc`. If you download the archive manually, use `python -m supercell download --archive ~/Downloads/Supercell_SOMs.tar.gz`. Pass `--data` to use a NetCDF file at another path.

`matched-sensitivity` writes the benchmark, maps, and failure cases to `results/matched_sensitivity/`. For the card's paired STP AUC and cutoff tables, also run `python -m supercell matched-feature-swap`. Use `--output results/reproduction` to stage a rerun separately. The first UMAP fit can include Numba compilation.

## Data preprocessing

The Warren et al. archive contains 11,483 U.S. right-moving severe-supercell model proximity soundings from 2005–2015. `read_soundings()` checks sounding IDs, reads archived scalars, and assigns report groups from each sounding's highest tornado rating. The groups are F/EF2–5, F/EF0–1, and hail/wind only. Report labels and STP scores are used for evaluation and overlays and are excluded from the fit matrices. [Archive reader and report labels](supercell/data.py#L66)

**Matched inputs for the Experiment Card.** `load_matched_cases()` joins archived values and diagnostics derived from the profiles by `sounding_id`. `matched_inputs()` constructs two matrices that use either fixed-layer helicity and shear (`srh01`, `bwd06`) or effective-layer helicity and shear (`esrh`, `ebwd`). Each signed helicity becomes two nonnegative columns. One pooled min–max scaler gives corresponding channels the same scale. Diagnosed absence of effective inflow contributes zero effective helicity and shear for the fit. Both variants exclude the same 40 soundings with unresolved effective shear. [Profile join](supercell/matched_feature_swap.py#L88) · [Matched scaling and eligibility](supercell/matched_feature_swap.py#L31)

The matched workflow builds 14 scaled columns and removes the redundant 0–1 km bulk wind difference (`bwd01`) to produce the 13-column matrices on the card. The remaining ten shared columns cover mixed-layer thermodynamics, low-level lapse rate and storm-relative flow, effective inflow depth, shallow helicity and CAPE, and the reconstructed streamwise vorticity fraction. The other three columns encode helicity and shear. The removal preserves the retained scales and sounding IDs. Both variants fit 11,443 soundings. The evaluation uses the same 2,486 eligible IDs from the original seeded sample of 2,500. The run saves those IDs in `fit_sample.csv` and `evaluation_sample.csv`, with column ranges in `ablation_scaling.csv` and settings in `run.json`. [13-column construction](supercell/matched_sensitivity.py#L65) · [Evaluation IDs](supercell/matched_feature_swap.py#L97)

**Original archive inputs.** `python -m supercell run` uses `preprocess()` on 25 archived scalars. It median-imputes missing values, splits signed SRH and streamwise-vorticity fields, drops constants, and min–max scales the resulting 29 columns. The audit in `results/feature_audit.csv` records the missing counts, medians, and retained ranges. This workflow uses the archived features and its own preprocessing rules. [Original preprocessing](supercell/data.py#L112)

## Baseline evaluation

`fit_reducer()` fits PCA with full SVD and NMF with nonnegative additive components. Within each input variant, all three reducers fit the same scaled matrix and are scored on the same evaluation IDs. The evaluation sample is part of the fit cohort because this is an exploratory comparison of the maps. `benchmark()` records fit time and the NMF convergence flag alongside the geometry scores. [Baseline fitting](supercell/benchmark.py#L82) · [Shared benchmark loop](supercell/benchmark.py#L118)

The benchmark uses exact Euclidean neighbors within the evaluation sample, excluding each anchor itself, at `k = 5, 15, 30, 50`.

- **Neighbor retention** is the mean fraction of the input-space top `k` that also appears in the map's top `k`.
- **Trustworthiness** checks how close the map's neighbors were in the reference feature space. For each sounding, the code takes its `k` nearest map neighbors and looks up their reference-space ranks, where rank 1 is closest. A neighbor ranked `r` contributes a penalty of `max(r - k, 0)`. At `k=15`, rank 16 adds 1 and rank 300 adds 285. The code sums these penalties across all `n` evaluation soundings, then computes `1 - 2 × penalty / [n × k × (2n - 3k - 1)]`. A score of 1 means every map neighbor checked was also among the top `k` in the reference space. [Trustworthiness calculation](supercell/benchmark.py#L46)

The scores in the card use each map's own input matrix as its reference. For comparisons across feature variants, the benchmark also scores their embeddings against a common reference. The `bwd01` comparison uses the ten shared columns that remain after removal. A separate parcel sensitivity check swaps the recomputed 100 hPa mixed-layer CAPE, CIN, and LCL for surface-based equivalents, pools the scales for those three channels, and uses the seven unchanged background columns as the common reference. [Neighborhood scoring](supercell/benchmark.py#L30) · [Common references and parcel swap](supercell/matched_sensitivity.py#L65)

In `results/matched_sensitivity/benchmark_metrics.csv`, select `experiment=bwd01_ablation`, `setting=without_bwd01`, and `k=15` to find the card's rows. The effective-kinematics UMAP retained 25.6% of neighbors, compared with 12.1% for PCA and 9.1% for NMF. `report_group_neighbors.csv` gives the report mix around each anchor group and the corresponding sample prevalence. `before_after_neighbor_overlap.csv` measures how many neighbors the maps share across the two settings of each experiment.

## Novel technique fitting and application

The primary map uses 2D UMAP with Euclidean distance, seed 42, `n_neighbors=15`, `min_dist=0.1`, and one worker. UMAP uses the input neighborhood graph to place the soundings in 2D. The geometry benchmark then measures exact neighborhoods on the resulting coordinates, using the same scoring code as for PCA and NMF. The evaluation `k` controls how many neighbors the benchmark checks. UMAP's `n_neighbors` controls the graph used for fitting. [UMAP fit](supercell/benchmark.py#L82) · [Primary settings and sweep](supercell/benchmark.py#L69)

For the 13-column runs, `map_coordinates.csv` stores the three methods' coordinates for both input variants. `report_group_maps.png` shows the report groups, and `stp_disagreement_maps.png` uses the same effective-input coordinates to compare the two STP scores at the cutoff of 1. [Map outputs](supercell/matched_sensitivity.py#L119)

Use `python -m supercell run --sweep --output results/sweep` for the original 29-column sensitivity check. It crosses `n_neighbors` values 15, 30, and 50 with `min_dist` values 0.1 and 0.5 in 2D. It also fits all three methods in 5D and 10D, using the primary UMAP settings at each dimension. The original run saves coordinates in `embeddings.csv`, PCA and NMF component loadings in `component_loadings.csv`, and the report and STP figures in `embedding_comparison.png` and `umap_overlays.png`.

## Error or failure-mode inspection

`inspect_umap_failures()` audits the 15 nearest neighbors for every evaluation sounding in the 13-column maps. It selects three anchors per map by lowest retention, then largest total input-rank penalty, then sounding ID. For each anchor, it compares the closest sounding in input space with the least similar in input space among its 15 UMAP neighbors. Use these outputs in `results/matched_sensitivity/`. [Failure selection and case records](supercell/diagnostics.py#L75)

| Output | What to inspect |
| --- | --- |
| `umap_neighborhood_audit.csv` | Retained-neighbor counts and rank penalties for every sampled sounding in both maps. |
| `umap_failure_cases.csv` | Selected anchors, the two neighbors for each anchor, both ranks, scaled distances, and raw diagnostics. |
| `umap_neighbor_failures.pdf` | The rank comparison for the effective-kinematics cases shown on the card. |

In the 13-column effective-kinematics map, 133 of 2,486 soundings retained none of their 15 input neighbors. Sounding 1050's 10th UMAP neighbor ranked 2,280th in input space. Its closest input neighbor was 47th on the map. The case table shows a large difference in mixed-layer CIN between 1050 and that 10th UMAP neighbor, about 20 vs. 524 J/kg.

The original 29-column run saves its own `neighborhood_overlap.csv` and `neighborhood_failure_cases.csv` in `results/`. It selects low-retention UMAP cases by using the better baseline's overlap to break ties. The vorticity audit investigates a separate source of map sensitivity. [Original failure selection](supercell/diagnostics.py#L35)

### Archived vorticity sensitivity

Run `python -m supercell vorticity-audit` to compare archived `swv01` and `swv03` with reconstructions from the wind profiles in the Bunkers right-mover frame. The workflow reconstructs SRH as a check on the integration and compares 2D geometry on the original 29 columns, the 25 columns with archived vorticity omitted, and those 25 after selected `log1p` transforms. It scores against both each fit's inputs and the unlogged 25-column reference. The original archive convention for the vorticity fields remains unverified. [Vorticity audit](supercell/vorticity_review.py#L97)

`results/vorticity_audit/` contains the paired values, metadata, reconstruction figures, and benchmark. Its `pictured_pocket.csv` checks the neighborhood around sounding 4381 across representations. The matched PCA and UMAP overlay in that directory shows the original fixed-layer STP cutoff analysis on the unlogged 25-column maps.

## Paired STP and profile validation

Fixed-layer STP uses archived surface CAPE and LCL, 0–1 km SRH, and 0–6 km bulk wind difference. The effective-layer score uses recomputed mixed-layer parcel diagnostics, effective helicity and shear, and a surface-inflow gate. Diagnosed absent or elevated inflow yields zero effective STP. A surface-based sounding with unresolved effective shear has a missing effective score. [Fixed score](supercell/diagnostics.py#L26) · [Effective diagnostics](supercell/effective_layers.py)

Run `python -m supercell matched-feature-swap` to reproduce the 14-column kinematics comparison and paired STP tables in `results/matched_feature_swap/`. Both scores use the same sounding IDs and the same high-shear, low-CAPE (HSLC) definition, based on archived mixed-layer CAPE ≤ 500 J/kg and 0–6 km bulk wind difference ≥ 18 m/s. `stp_discrimination.csv` reports ROC AUC for F/EF2–5 versus other report groups. `stp_threshold_rates.csv` reports how many cases reach each selected cutoff. The maps and AUCs describe this sampled archive. Some STP ingredients also appear in the embedding inputs. [Paired score evaluation](supercell/effective_stp.py#L60) · [Matched output writer](supercell/matched_feature_swap.py#L142)

The separate profile validation workflow derives the effective inflow layer from the first contiguous set of parcels with CAPE ≥ 100 J/kg and CIN magnitude ≤ 250 J/kg. It checks derived quantities against the archive and a stratified MetPy sample. It reports paired STP scores using both archived and profile-derived versions of fixed-layer STP and shows the STP overlay on the 25-column PCA and UMAP maps. The saved results in `results/effective_stp/` include the verified derived-profile cache, validation errors, and paired STP tables. To regenerate that workflow independently, call its Python entry point from the project root. [Parcel solver](supercell/parcels.py) · [Archive and MetPy checks](supercell/effective_validation.py) · [Profile validation workflow](supercell/effective_stp.py#L166)

```bash
python - <<'PY'
from pathlib import Path
from supercell.effective_stp import run_effective_stp

run_effective_stp(Path("data/Sig_RM_Sup.nc"), Path("results/effective_stp"))
PY
```

## GenAI Disclosure

Generative AI (ChatGPT 6.2 Sol High in Codex) was used to help aid with writing code sections, formatting latex and the README, and helped research recent papers related to what environmental parameters are most relevant to supercell and tornado formation. Designs of experiments, decisions, and some code were made by myself.

## Sources

- Warren, Richter, Thompson, and Dalal (2021), [research article](https://doi.org/10.1175/MWR-D-21-0006.1) and [Supercell SOMs dataset](https://figshare.com/s/14bc7786a821522e975d), CC BY 4.0.
- [UMAP estimator documentation](https://umap-learn.readthedocs.io/en/latest/api.html) and [scikit-learn trustworthiness definition](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html).
- [MetPy fixed-layer STP](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.significant_tornado.html), [Bunkers storm motion](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.bunkers_storm_motion.html), [effective inflow and shear](https://doi.org/10.1175/WAF969.1), and [effective STP](https://repository.library.noaa.gov/view/noaa/71013/noaa_71013_DS1.pdf#page=21).
- [Moist pseudoadiabatic lapse-rate equation](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.moist_lapse.html), [scikit-learn HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html), and [silhouette score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html).
