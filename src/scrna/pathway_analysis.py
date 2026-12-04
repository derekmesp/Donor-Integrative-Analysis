"""Donor-level pathway scoring and demographic comparisons."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import statsmodels.api as sm
from scipy import sparse
from statsmodels.stats.multitest import multipletests


ETHNICITY_GROUPS = ("White", "Hispanic or Latin")
_ETHNICITY_ALIASES = {
    "white": "White",
    "hispanic or latin": "Hispanic or Latin",
    "hispanic/latin": "Hispanic or Latin",
    "hispanic/latino": "Hispanic or Latin",
    "hispanic or latino": "Hispanic or Latin",
    "latino": "Hispanic or Latin",
}


def load_gmt(path):
    """
    Load a GMT file of named gene sets into a dictionary mapping pathway names
    to sets of gene symbols.

    Parameters
    ----------
    path : str or Path
        Path to a GMT file.

    Returns
    -------
    dict
        A dictionary where keys are pathway names and values are sets of gene symbols.
    Raises
    ------ 
    ValueError
        If the GMT file is empty or contains no valid gene sets.
    """
    gene_sets = {}
    with Path(path).open(encoding="utf-8") as gmt_file:
        for line_number, line in enumerate(gmt_file, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                continue
            pathway = fields[0].strip()
            genes = {gene.strip() for gene in fields[2:] if gene.strip()}
            if pathway and genes:
                gene_sets[pathway] = genes
            elif not pathway:
                raise ValueError(
                    f"Missing pathway name on GMT line {line_number}.")
    if not gene_sets:
        raise ValueError(f"No gene sets were found in {path}.")
    return gene_sets


def _canonical_ethnicity(values):
    normalized = values.astype("string").str.strip().str.casefold()
    return normalized.map(_ETHNICITY_ALIASES)


def _donor_level_scores(
    adata,
    gene_sets,
    counts_layer,
    min_cells_per_sample,
    min_genes_per_pathway,
):
    """
    Compute donor pseudobulk pathway scores and matched gene counts.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with single-cell expression data.
    gene_sets : dict
        Dictionary mapping pathway names to sets of gene symbols.
    counts_layer : str
        Name of the layer in `adata` containing raw counts.
    min_cells_per_sample : int
        Minimum number of cells required for a donor-tissue-cell-type sample to be included.
    min_genes_per_pathway : int
        Minimum number of genes required for a pathway to be included in the analysis.

    Returns
    -------
    pathway_scores : DataFrame
        DataFrame containing pathway scores for each donor-tissue-cell-type sample.
    matched_gene_counts : dict
        Dictionary mapping pathway names to the number of matched genes in the expression matrix.
    skipped_sets : DataFrame
        DataFrame containing information about pathways that were skipped due to insufficient matched genes.

    Raises
    ------
    ValueError
        If required columns are missing in `adata.obs` or if no donor-tissue-cell-type samples meet the minimum cell threshold.

    """
    required_obs = [
        "donor_id", "tissue", "self_reported_ethnicity", "sex",
        "MMoCHi_annotation",
    ]
    missing = [column for column in required_obs if column not in adata.obs]
    if missing:
        raise ValueError(f"AnnData is missing required obs columns: {missing}")
    if counts_layer not in adata.layers:
        raise ValueError(
            f"AnnData is missing the '{counts_layer}' count layer.")

    metadata = adata.obs[required_obs].copy()
    metadata["ethnicity"] = _canonical_ethnicity(
        metadata["self_reported_ethnicity"]
    )
    metadata = metadata.drop(columns="self_reported_ethnicity")
    valid = metadata[[
        "donor_id", "tissue", "ethnicity", "sex", "MMoCHi_annotation"
    ]].notna().all(axis=1).to_numpy()
    metadata = metadata.iloc[np.flatnonzero(valid)].copy()
    if metadata.empty:
        raise ValueError(
            "No cells with complete donor, tissue, sex, ethnicity, and cell-type labels.")

    donor_labels = metadata.groupby(
        ["donor_id", "tissue"], observed=True
    )[["ethnicity", "sex"]].nunique()
    if donor_labels.gt(1).any(axis=None):
        raise ValueError(
            "A donor-tissue sample has inconsistent ethnicity or sex labels.")

    group_columns = [
        "donor_id", "tissue", "ethnicity", "sex", "MMoCHi_annotation"
    ]
    group_index = pd.MultiIndex.from_frame(metadata[group_columns])
    group_codes, unique_groups = pd.factorize(group_index, sort=False)
    cells_per_group = np.bincount(group_codes, minlength=len(unique_groups))
    aggregation = sparse.csr_matrix(
        (
            np.ones(len(group_codes), dtype=np.int8),
            (group_codes, np.arange(len(group_codes))),
        ),
        shape=(len(unique_groups), len(group_codes)),
    )

    counts = adata.layers[counts_layer]
    if sparse.issparse(counts):
        counts = counts.tocsr()
    else:
        counts = sparse.csr_matrix(np.asarray(counts))
    pseudobulk_counts = aggregation @ counts[valid]
    keep = cells_per_group >= min_cells_per_sample
    if not np.any(keep):
        raise ValueError(
            "No donor-tissue-cell-type samples meet the minimum cell threshold."
        )
    pseudobulk_counts = pseudobulk_counts[keep].tocsr()
    sample_metadata = (
        unique_groups.to_frame(index=False)
        .set_axis(group_columns, axis=1)
        .loc[keep]
        .reset_index(drop=True)
    )
    sample_metadata["n_cells"] = cells_per_group[keep]

    gene_to_index = {
        str(gene).strip().casefold(): index
        for index, gene in enumerate(adata.var_names)
    }
    matched_sets = {}
    skipped_sets = []
    for pathway, genes in gene_sets.items():
        indices = sorted({
            gene_to_index[gene.strip().casefold()]
            for gene in genes
            if gene.strip().casefold() in gene_to_index
        })
        if len(indices) < min_genes_per_pathway:
            skipped_sets.append({
                "pathway": pathway,
                "status": "Skipped: too few genes matched the expression matrix",
                "n_genes_matched": len(indices),
            })
        else:
            matched_sets[pathway] = indices
    if not matched_sets:
        raise ValueError(
            "No pathways had enough matching gene symbols. Confirm the GMT uses "
            "human gene symbols and matches adata.var_names."
        )

    library_sizes = np.asarray(pseudobulk_counts.sum(axis=1)).ravel()
    if np.any(library_sizes <= 0):
        raise ValueError("A retained donor pseudobulk has zero total counts.")
    pathway_scores = sample_metadata.copy()
    matched_gene_counts = {}
    for pathway, indices in matched_sets.items():
        selected = pseudobulk_counts[:, indices].toarray().astype(float)
        log_cpm = np.log2(
            selected * (1_000_000 / library_sizes[:, None]) + 1
        )
        pathway_scores[pathway] = log_cpm.mean(axis=1)
        matched_gene_counts[pathway] = len(indices)

    return pathway_scores, matched_gene_counts, pd.DataFrame(skipped_sets)


def analyze_pathway_gene_contributors(
    adata,
    findings,
    gene_sets,
    marker_panels=None,
    counts_layer="counts",
    min_cells_per_sample=20,
    min_donors_per_group=3,
    alpha=0.05,
):
    """Test pathway-member and focused marker genes at the donor pseudobulk level.

    For each requested tissue/cell-type/pathway finding, raw counts are summed
    per donor, converted to log2(CPM + 1), and modeled as Hispanic/Latin versus
    White with sex adjustment when estimable. BH correction is applied across
    all tested genes from all requested findings.
    """
    required_obs = {
        "donor_id", "tissue", "sex", "self_reported_ethnicity",
        "MMoCHi_annotation",
    }
    missing_obs = sorted(required_obs.difference(adata.obs.columns))
    if missing_obs:
        raise ValueError(f"AnnData obs is missing columns: {missing_obs}")
    if counts_layer not in adata.layers:
        raise ValueError(f"AnnData is missing the '{counts_layer}' count layer.")
    if not {"tissue", "cell_type", "pathway"}.issubset(findings.columns):
        raise ValueError("Findings must contain tissue, cell_type, and pathway.")

    marker_panels = marker_panels or {}
    var_names = pd.Index(adata.var_names.astype(str))
    gene_index = {gene.strip().casefold(): i for i, gene in enumerate(var_names)}
    counts = adata.layers[counts_layer]
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(np.asarray(counts))
    else:
        counts = counts.tocsr()

    metadata = adata.obs[list(required_obs)].copy()
    metadata["_position"] = np.arange(adata.n_obs)
    metadata["_ethnicity"] = _canonical_ethnicity(
        metadata["self_reported_ethnicity"]
    )
    metadata["_tissue_key"] = metadata["tissue"].astype("string").str.strip().str.casefold()
    metadata["_cell_key"] = metadata["MMoCHi_annotation"].astype("string").str.strip().str.casefold()
    metadata["_sex"] = metadata["sex"].astype("string").str.strip()

    result_rows = []
    status_rows = []
    for finding in findings.drop_duplicates(
        ["tissue", "cell_type", "pathway"]
    ).itertuples(index=False):
        tissue_key = str(finding.tissue).strip().casefold()
        cell_key = str(finding.cell_type).strip().casefold()
        pathway = str(finding.pathway)
        if pathway not in gene_sets:
            status_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "status": "Skipped: pathway gene set not available",
            })
            continue

        labels_by_gene = {}
        for gene in gene_sets[pathway]:
            labels_by_gene.setdefault(gene.strip().casefold(), set()).add(
                "pathway member"
            )
        for panel_name, genes in marker_panels.get(pathway, {}).items():
            for gene in genes:
                labels_by_gene.setdefault(gene.strip().casefold(), set()).add(
                    panel_name
                )
        matched = {
            gene: (gene_index[gene], labels)
            for gene, labels in labels_by_gene.items()
            if gene in gene_index
        }
        if not matched:
            status_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "status": "Skipped: no pathway or marker genes matched var_names",
            })
            continue

        tissue_cells = metadata.loc[
            metadata["_tissue_key"].eq(tissue_key)
            & metadata["_cell_key"].eq(cell_key)
            & metadata["_ethnicity"].isin(ETHNICITY_GROUPS)
            & metadata["_sex"].notna()
        ].copy()
        donor_label_counts = tissue_cells.groupby(
            "donor_id", observed=True
        )[["_ethnicity", "_sex"]].nunique()
        if donor_label_counts.gt(1).any(axis=None):
            raise ValueError(
                f"Inconsistent ethnicity or sex labels in {finding.tissue}, "
                f"{finding.cell_type}."
            )

        sample_rows = []
        for donor_id, donor_cells in tissue_cells.groupby(
            "donor_id", observed=True, sort=False
        ):
            if len(donor_cells) < min_cells_per_sample:
                continue
            positions = donor_cells["_position"].to_numpy()
            donor_counts = counts[positions].sum(axis=0)
            library_size = float(np.asarray(donor_counts).sum())
            if library_size <= 0:
                continue
            selected = np.asarray(
                counts[positions][:, [value[0] for value in matched.values()]]
                .sum(axis=0)
            ).ravel().astype(float)
            sample = {
                "donor_id": donor_id,
                "ethnicity": donor_cells["_ethnicity"].iloc[0],
                "sex": donor_cells["_sex"].iloc[0],
            }
            sample.update(dict(zip(matched, np.log2(selected * 1_000_000 / library_size + 1))))
            sample_rows.append(sample)
        sample_data = pd.DataFrame(sample_rows)
        donor_counts = sample_data["ethnicity"].value_counts() if not sample_data.empty else pd.Series(dtype=int)
        if any(donor_counts.get(group, 0) < min_donors_per_group for group in ETHNICITY_GROUPS):
            status_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "status": "Skipped: insufficient donor pseudobulks in an ethnicity group",
                "n_white_donors": int(donor_counts.get("White", 0)),
                "n_hispanic_or_latin_donors": int(donor_counts.get("Hispanic or Latin", 0)),
            })
            continue

        sex_values = sample_data["sex"].astype("string")
        sex_levels = sorted(sex_values.dropna().unique().tolist())
        male_reference = next(
            (value for value in sex_levels if value.casefold() == "male"),
            sex_levels[0] if sex_levels else None,
        )
        if male_reference is not None:
            sex_levels = [male_reference] + [
                value for value in sex_levels if value != male_reference
            ]
        design = pd.DataFrame({
            "Intercept": np.ones(len(sample_data)),
            "Hispanic or Latin": sample_data["ethnicity"]
            .eq("Hispanic or Latin").astype(float).to_numpy(),
        })
        if sample_data["sex"].nunique() > 1:
            design = pd.concat([
                design,
                pd.get_dummies(
                    pd.Categorical(sex_values, categories=sex_levels),
                    prefix="sex", drop_first=True, dtype=float,
                ).reset_index(drop=True),
            ], axis=1)
        if len(sample_data) <= design.shape[1] or np.linalg.matrix_rank(
            design.to_numpy()
        ) < design.shape[1]:
            status_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "status": "Skipped: ethnicity and sex effects are not identifiable",
            })
            continue

        for gene, (_, labels) in matched.items():
            try:
                fit = sm.OLS(sample_data[gene].astype(float), design).fit(
                    cov_type="HC3"
                )
                result_rows.append({
                    "tissue": finding.tissue,
                    "cell_type": finding.cell_type,
                    "pathway": pathway,
                    "gene": var_names[gene_index[gene]],
                    "gene_panel": "; ".join(sorted(labels)),
                    "is_marker": any(label != "pathway member" for label in labels),
                    "n_white_donors": int(donor_counts.get("White", 0)),
                    "n_hispanic_or_latin_donors": int(
                        donor_counts.get("Hispanic or Latin", 0)
                    ),
                    "effect_hispanic_vs_white": float(
                        fit.params["Hispanic or Latin"]
                    ),
                    "standard_error": float(fit.bse["Hispanic or Latin"]),
                    "p_value": float(fit.pvalues["Hispanic or Latin"]),
                })
            except Exception as exc:
                status_rows.append({
                    "tissue": finding.tissue,
                    "cell_type": finding.cell_type,
                    "pathway": pathway,
                    "gene": var_names[gene_index[gene]],
                    "status": f"Gene model failed: {exc}",
                })

    results = pd.DataFrame(result_rows)
    if not results.empty:
        results["q_value_bh"] = np.nan
        valid_p = results["p_value"].notna()
        if valid_p.any():
            results.loc[valid_p, "q_value_bh"] = multipletests(
                results.loc[valid_p, "p_value"], method="fdr_bh", alpha=alpha
            )[1]
        results["absolute_effect"] = results["effect_hispanic_vs_white"].abs()
        results = results.sort_values(
            ["pathway", "is_marker", "absolute_effect"],
            ascending=[True, False, False],
        ).reset_index(drop=True)
    return {"results": results, "status": pd.DataFrame(status_rows)}


def analyze_donor_pathway_scores(
    adata,
    gene_sets,
    counts_layer="counts",
    min_cells_per_sample=20,
    min_genes_per_pathway=10,
    min_donors_per_group=3,
    alpha=0.05,
):
    """
    Compute donor-level pathway scores and fit ethnicity contrasts with sex adjustment.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix with single-cell expression data.
    gene_sets : dict
        Dictionary mapping pathway names to sets of gene symbols.
    counts_layer : str, optional
        Name of the layer in `adata` containing raw counts. Default is "counts".
    min_cells_per_sample : int, optional
        Minimum number of cells required for a donor-tissue-cell-type sample to be included. Default
        is 20.
    min_genes_per_pathway : int, optional
        Minimum number of genes required for a pathway to be included in the analysis. Default is 10.
    min_donors_per_group : int, optional
        Minimum number of donors required in each ethnicity group for a tissue-cell-type sample to be analyzed. Default is 3.
    alpha : float, optional
        Significance level for FDR correction. Default is 0.05.
    Returns
    -------
    dict
        A dictionary containing:
        - "scores": DataFrame of donor-level pathway scores.
        - "results": DataFrame of fitted ethnicity contrasts with p-values and q-values.
        - "significant": DataFrame of significant results after FDR correction.
        - "status": DataFrame of skipped pathways and samples with reasons.

    Raises
    ------
    ValueError
        If required columns are missing in `adata.obs`, if no donor-tissue-cell-type samples meet the minimum cell threshold, or if no pathways have enough matching genes.
    """
    if not gene_sets:
        raise ValueError("Provide at least one named pathway gene set.")

    scores, matched_gene_counts, skipped_sets = _donor_level_scores(
        adata,
        gene_sets,
        counts_layer,
        min_cells_per_sample,
        min_genes_per_pathway,
    )
    pathway_names = list(matched_gene_counts)
    analysis_scores = scores.loc[
        scores["ethnicity"].isin(ETHNICITY_GROUPS)
    ].copy()
    result_rows = []
    status_rows = []

    for (tissue, cell_type), sample_group in analysis_scores.groupby(
        ["tissue", "MMoCHi_annotation"], observed=True
    ):
        donor_counts = sample_group.groupby("ethnicity", observed=True)[
            "donor_id"
        ].nunique()
        if any(
            donor_counts.get(group, 0) < min_donors_per_group
            for group in ETHNICITY_GROUPS
        ):
            status_rows.append({
                "tissue": tissue,
                "cell_type": cell_type,
                "status": "Skipped: insufficient donors in both ethnicity groups",
                "n_white_donors": int(donor_counts.get("White", 0)),
                "n_hispanic_or_latin_donors": int(
                    donor_counts.get("Hispanic or Latin", 0)
                ),
            })
            continue

        model_data = sample_group.copy()
        model_data["ethnicity"] = pd.Categorical(
            model_data["ethnicity"], categories=list(ETHNICITY_GROUPS)
        )
        sex_values = model_data["sex"].astype("string")
        sex_levels = sorted(sex_values.dropna().unique().tolist())
        preferred_reference = next(
            (value for value in sex_levels if value.casefold() == "male"),
            sex_levels[0] if sex_levels else None,
        )
        if preferred_reference is not None:
            sex_levels = [preferred_reference] + [
                value for value in sex_levels if value != preferred_reference
            ]
        model_data["sex"] = pd.Categorical(sex_values, categories=sex_levels)

        for pathway in pathway_names:
            design = pd.DataFrame({
                "Intercept": np.ones(len(model_data), dtype=float),
                "Hispanic or Latin": model_data["ethnicity"]
                .eq("Hispanic or Latin").astype(float).to_numpy(),
            }, index=model_data.index)
            if model_data["sex"].nunique() > 1:
                sex_design = pd.get_dummies(
                    model_data["sex"], prefix="sex", drop_first=True, dtype=float
                )
                design = pd.concat([design, sex_design], axis=1)
            if (
                len(model_data) <= design.shape[1]
                or np.linalg.matrix_rank(design.to_numpy()) < design.shape[1]
            ):
                status_rows.append({
                    "tissue": tissue,
                    "cell_type": cell_type,
                    "pathway": pathway,
                    "status": "Skipped: ethnicity and sex effects are not identifiable",
                    "n_white_donors": int(donor_counts.get("White", 0)),
                    "n_hispanic_or_latin_donors": int(
                        donor_counts.get("Hispanic or Latin", 0)
                    ),
                })
                continue
            try:
                fit = sm.OLS(
                    model_data[pathway].astype(float), design
                ).fit(cov_type="HC3")
                ci_lower, ci_upper = fit.conf_int().loc[
                    "Hispanic or Latin"
                ].astype(float)
                result_rows.append({
                    "tissue": tissue,
                    "cell_type": cell_type,
                    "pathway": pathway,
                    "n_genes_matched": matched_gene_counts[pathway],
                    "n_white_donors": int(donor_counts.get("White", 0)),
                    "n_hispanic_or_latin_donors": int(
                        donor_counts.get("Hispanic or Latin", 0)
                    ),
                    "effect_hispanic_vs_white": float(
                        fit.params["Hispanic or Latin"]
                    ),
                    "standard_error": float(
                        fit.bse["Hispanic or Latin"]
                    ),
                    "ci_lower": float(ci_lower),
                    "ci_upper": float(ci_upper),
                    "p_value": float(fit.pvalues["Hispanic or Latin"]),
                    "status": "Fit sex-adjusted OLS with HC3 standard errors"
                    if model_data["sex"].nunique() > 1
                    else "Fit unadjusted OLS with HC3 standard errors",
                })
            except Exception as exc:
                status_rows.append({
                    "tissue": tissue,
                    "cell_type": cell_type,
                    "pathway": pathway,
                    "status": f"Model failed: {exc}",
                    "n_white_donors": int(donor_counts.get("White", 0)),
                    "n_hispanic_or_latin_donors": int(
                        donor_counts.get("Hispanic or Latin", 0)
                    ),
                })

    results = pd.DataFrame(result_rows)
    if not results.empty:
        results["q_value"] = np.nan
        p_values = pd.to_numeric(results["p_value"], errors="coerce")
        valid_p = p_values.between(0, 1) & np.isfinite(p_values)
        if valid_p.any():
            results.loc[valid_p, "q_value"] = multipletests(
                p_values.loc[valid_p], method="fdr_bh", alpha=alpha
            )[1]
        significant = results.loc[results["q_value"] < alpha].sort_values(
            ["q_value", "tissue", "cell_type", "pathway"]
        ).reset_index(drop=True)
    else:
        results["q_value"] = pd.Series(dtype=float)
        significant = results.copy()

    status = pd.concat(
        [pd.DataFrame(status_rows), skipped_sets], ignore_index=True, sort=False
    )
    return {
        "scores": scores,
        "results": results,
        "significant": significant,
        "status": status,
    }


def analyze_pathway_leave_one_donor_out(
    pathway_scores,
    findings,
    adata_obs,
    min_donors_per_group=3,
):
    """Assess pathway-effect sensitivity to removing each donor in turn.

    Each model compares Hispanic/Latin with White donors using HC3-robust OLS,
    adjusted for sex when sex varies. CMV is attached for plotting only and is
    not included in these models. Full-data q-values are carried through from
    the original pathway analysis; leave-one-out p-values are diagnostic and
    are not presented as newly FDR-adjusted results.
    """
    required_scores = {
        "donor_id", "tissue", "ethnicity", "sex", "MMoCHi_annotation"
    }
    missing_scores = sorted(required_scores.difference(pathway_scores.columns))
    if missing_scores:
        raise ValueError(f"Pathway scores are missing columns: {missing_scores}")
    required_obs = {"donor_id", "tissue", "cmv"}
    missing_obs = sorted(required_obs.difference(adata_obs.columns))
    if missing_obs:
        raise ValueError(f"AnnData obs is missing columns: {missing_obs}")
    required_findings = {"tissue", "cell_type", "pathway"}
    if not required_findings.issubset(findings.columns):
        raise ValueError("Findings must contain tissue, cell_type, and pathway.")

    cmv = adata_obs[["donor_id", "tissue", "cmv"]].dropna(
        subset=["donor_id", "tissue"]
    ).copy()
    cmv["_cmv"] = cmv["cmv"].astype("string").str.strip().str.casefold().map({
        "negative": "Negative", "neg": "Negative", "cmv-": "Negative",
        "positive": "Positive", "pos": "Positive", "cmv+": "Positive",
    })
    cmv = cmv.dropna(subset=["_cmv"]).copy()
    cmv_conflicts = cmv.groupby(
        ["donor_id", "tissue"], observed=True
    )["_cmv"].nunique()
    if cmv_conflicts.gt(1).any():
        raise ValueError("A donor-tissue sample has inconsistent CMV labels.")
    cmv = cmv.drop_duplicates(["donor_id", "tissue"])
    donor_scores = pathway_scores.merge(
        cmv[["donor_id", "tissue", "_cmv"]],
        on=["donor_id", "tissue"],
        how="left",
        validate="many_to_one",
    ).rename(columns={"_cmv": "cmv_status"})
    donor_scores["cmv_status"] = donor_scores["cmv_status"].fillna("Not available")

    def fit_model(data, pathway):
        model_data = data.dropna(subset=[pathway, "ethnicity", "sex"]).copy()
        if model_data["ethnicity"].nunique() != 2:
            return None
        sex_values = model_data["sex"].astype("string")
        sex_levels = sorted(sex_values.dropna().unique().tolist())
        male_reference = next(
            (value for value in sex_levels if value.casefold() == "male"),
            sex_levels[0] if sex_levels else None,
        )
        if male_reference is not None:
            sex_levels = [male_reference] + [
                value for value in sex_levels if value != male_reference
            ]
        design = pd.DataFrame({
            "Intercept": np.ones(len(model_data), dtype=float),
            "Hispanic or Latin": model_data["ethnicity"]
            .eq("Hispanic or Latin").astype(float).to_numpy(),
        }, index=model_data.index)
        if model_data["sex"].nunique() > 1:
            sex_design = pd.get_dummies(
                pd.Categorical(sex_values, categories=sex_levels),
                prefix="sex",
                drop_first=True,
                dtype=float,
            )
            sex_design.index = model_data.index
            design = pd.concat([design, sex_design], axis=1)
        if (
            len(model_data) <= design.shape[1]
            or np.linalg.matrix_rank(design.to_numpy()) < design.shape[1]
        ):
            return None
        outcome = model_data[pathway].astype(float)
        ols_fit = sm.OLS(outcome, design).fit()
        if np.any(ols_fit.get_influence().hat_matrix_diag >= 1 - 1e-10):
            return None
        fit = sm.OLS(outcome, design).fit(cov_type="HC3")
        interval = fit.conf_int().loc["Hispanic or Latin"].to_numpy()
        return {
            "effect_hispanic_vs_white": float(fit.params["Hispanic or Latin"]),
            "standard_error": float(fit.bse["Hispanic or Latin"]),
            "p_value": float(fit.pvalues["Hispanic or Latin"]),
            "ci_lower": float(interval[0]),
            "ci_upper": float(interval[1]),
            "n_white_donors": int(
                model_data.loc[model_data["ethnicity"].eq("White"), "donor_id"].nunique()
            ),
            "n_hispanic_or_latin_donors": int(
                model_data.loc[
                    model_data["ethnicity"].eq("Hispanic or Latin"), "donor_id"
                ].nunique()
            ),
            "status": "Fit sex-adjusted HC3 OLS"
            if model_data["sex"].nunique() > 1
            else "Fit HC3 OLS without sex adjustment",
        }

    result_rows = []
    status_rows = []
    donor_score_rows = []
    for finding in findings.drop_duplicates(
        ["tissue", "cell_type", "pathway"]
    ).itertuples(index=False):
        pathway = str(finding.pathway)
        if pathway not in donor_scores.columns:
            status_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "status": "Skipped: pathway score column is missing",
            })
            continue
        sample_group = donor_scores.loc[
            donor_scores["tissue"].astype("string").str.strip().str.casefold().eq(
                str(finding.tissue).strip().casefold()
            )
            & donor_scores["MMoCHi_annotation"].astype("string").str.strip().str.casefold().eq(
                str(finding.cell_type).strip().casefold()
            )
            & donor_scores["ethnicity"].isin(ETHNICITY_GROUPS)
        ].dropna(subset=[pathway, "sex"]).copy()
        if sample_group["donor_id"].duplicated().any():
            status_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "status": "Skipped: expected one score per donor",
            })
            continue
        group_counts = sample_group.groupby("ethnicity", observed=True)[
            "donor_id"
        ].nunique()
        if any(
            group_counts.get(group, 0) < min_donors_per_group
            for group in ETHNICITY_GROUPS
        ):
            status_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "status": "Skipped: too few donors in an ethnicity group",
                "n_white_donors": int(group_counts.get("White", 0)),
                "n_hispanic_or_latin_donors": int(
                    group_counts.get("Hispanic or Latin", 0)
                ),
            })
            continue

        q_value = getattr(
            finding,
            "original_q_value",
            getattr(finding, "q_value", np.nan),
        )
        full_fit = fit_model(sample_group, pathway)
        if full_fit is None:
            status_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "status": (
                    "Skipped: full-data model is not identifiable or has "
                    "a leverage-1 observation"
                ),
            })
            continue
        donor_score_rows.append(sample_group.assign(
            cell_type=finding.cell_type,
            pathway_name=pathway,
            pathway_score=sample_group[pathway].astype(float),
        ))
        result_rows.append({
            "tissue": finding.tissue,
            "cell_type": finding.cell_type,
            "pathway": pathway,
            "omission_label": "Full cohort",
            "omitted_ethnicity": "All",
            "full_data_q_value": q_value,
            **full_fit,
        })

        # Give anonymous, stable-within-group labels for the diagnostic plot.
        ordered = sample_group.sort_values(
            ["ethnicity", "donor_id"], key=lambda col: col.astype(str)
        )
        group_ordinals = {"White": 0, "Hispanic or Latin": 0}
        for _, donor_row in ordered.iterrows():
            donor_id = donor_row["donor_id"]
            ethnicity = donor_row["ethnicity"]
            group_ordinals[ethnicity] += 1
            ethnicity_label = "Latino" if ethnicity == "Hispanic or Latin" else "White"
            omission_label = f"Omit {ethnicity_label} #{group_ordinals[ethnicity]}"
            leave_out = sample_group.loc[
                sample_group["donor_id"].ne(donor_id)
            ]
            remaining = leave_out.groupby("ethnicity", observed=True)[
                "donor_id"
            ].nunique()
            if any(
                remaining.get(group, 0) < min_donors_per_group
                for group in ETHNICITY_GROUPS
            ):
                status_rows.append({
                    "tissue": finding.tissue,
                    "cell_type": finding.cell_type,
                    "pathway": pathway,
                    "omission_label": omission_label,
                    "status": "Skipped: too few donors remain in an ethnicity group",
                })
                continue
            fit_result = fit_model(leave_out, pathway)
            if fit_result is None:
                status_rows.append({
                    "tissue": finding.tissue,
                    "cell_type": finding.cell_type,
                    "pathway": pathway,
                    "omission_label": omission_label,
                    "status": (
                        "Skipped: omitted-donor model is not identifiable or "
                        "has a leverage-1 observation"
                    ),
                })
                continue
            result_rows.append({
                "tissue": finding.tissue,
                "cell_type": finding.cell_type,
                "pathway": pathway,
                "omission_label": omission_label,
                "omitted_ethnicity": ethnicity,
                "full_data_q_value": q_value,
                **fit_result,
            })

    results = pd.DataFrame(result_rows)
    summary_rows = []
    if not results.empty:
        for keys, group in results.groupby(
            ["tissue", "cell_type", "pathway"], sort=False
        ):
            full = group.loc[group["omission_label"].eq("Full cohort")].iloc[0]
            leave_one_out = group.loc[
                ~group["omission_label"].eq("Full cohort")
            ]
            summary_rows.append({
                "tissue": keys[0],
                "cell_type": keys[1],
                "pathway": keys[2],
                "full_data_effect": full["effect_hispanic_vs_white"],
                "full_data_q_value": full["full_data_q_value"],
                "loo_effect_min": leave_one_out[
                    "effect_hispanic_vs_white"
                ].min(),
                "loo_effect_max": leave_one_out[
                    "effect_hispanic_vs_white"
                ].max(),
                "direction_retained_for_all_omissions": bool(
                    (
                        leave_one_out["effect_hispanic_vs_white"]
                        * full["effect_hispanic_vs_white"]
                    ).gt(0).all()
                ) if not leave_one_out.empty else False,
                "loo_nominal_p_below_0_05": int(
                    leave_one_out["p_value"].lt(0.05).sum()
                ),
                "n_leave_one_out_fits": int(len(leave_one_out)),
            })
    return {
        "results": results,
        "summary": pd.DataFrame(summary_rows),
        "donor_scores": (
            pd.concat(donor_score_rows, ignore_index=True)
            if donor_score_rows else pd.DataFrame()
        ),
        "status": pd.DataFrame(status_rows),
    }


def analyze_cmv_sensitivity_for_pathways(
    pathway_scores,
    adata_obs,
    baseline_results=None,
    min_donors_per_group=3,
    alpha=0.05,
):
    """
    Fit CMV-adjusted ethnicity contrasts for donor-level pathway scores.

    Parameters
    ----------
    pathway_scores : DataFrame
        DataFrame containing donor-level pathway scores with required columns.
    adata_obs : DataFrame
        DataFrame containing AnnData obs with donor_id, tissue, and cmv columns.
    baseline_results : DataFrame, optional
        DataFrame of baseline ethnicity contrasts for comparison. Default is None.
    min_donors_per_group : int, optional
        Minimum number of donors required in each ethnicity group for a tissue-cell-type sample to be analyzed. Default is 3.
    alpha : float, optional
        Significance level for FDR correction. Default is 0.05.

    Returns
    -------
    dict
        A dictionary containing:
        - "results": DataFrame of fitted CMV-adjusted ethnicity contrasts with p-values and q-values.
        - "status": DataFrame of skipped pathways and samples with reasons.

    Raises
    ------
    ValueError
        If required columns are missing in `pathway_scores` or `adata_obs`, or if CMV labels are inconsistent.
    """
    required_scores = {
        "donor_id", "tissue", "ethnicity", "sex", "MMoCHi_annotation"
    }
    missing_scores = sorted(required_scores.difference(pathway_scores.columns))
    if missing_scores:
        raise ValueError(
            f"Pathway scores are missing columns: {missing_scores}")
    if not {"donor_id", "tissue", "cmv"}.issubset(adata_obs.columns):
        raise ValueError("AnnData obs must contain donor_id, tissue, and cmv.")

    cmv_labels = adata_obs[["donor_id", "tissue", "cmv"]].dropna().copy()
    cmv_labels["cmv"] = (
        cmv_labels["cmv"].astype("string").str.strip().str.casefold()
    )
    cmv_aliases = {
        "negative": "negative", "neg": "negative", "cmv-": "negative",
        "positive": "positive", "pos": "positive", "cmv+": "positive",
    }
    cmv_labels["cmv"] = cmv_labels["cmv"].map(cmv_aliases)
    if cmv_labels["cmv"].isna().any():
        raise ValueError("CMV labels must be positive/negative (or pos/neg).")
    conflicts = cmv_labels.groupby(
        ["donor_id", "tissue"], observed=True
    )["cmv"].nunique()
    if conflicts.gt(1).any():
        raise ValueError("A donor-tissue sample has inconsistent CMV labels.")
    cmv_labels = cmv_labels.drop_duplicates(["donor_id", "tissue"])

    scores = pathway_scores.merge(
        cmv_labels,
        on=["donor_id", "tissue"],
        how="left",
        validate="many_to_one",
    )
    pathway_names = [
        column for column in pathway_scores.columns
        if column not in required_scores | {"n_cells"}
    ]
    scores = scores.loc[
        scores["ethnicity"].isin(ETHNICITY_GROUPS)
        & scores["cmv"].isin(["negative", "positive"])
    ].copy()
    result_rows = []
    status_rows = []

    for (tissue, cell_type), group in scores.groupby(
        ["tissue", "MMoCHi_annotation"], observed=True
    ):
        donor_counts = group.groupby("ethnicity", observed=True)[
            "donor_id"
        ].nunique()
        cmv_counts = (
            group.groupby(["ethnicity", "cmv"], observed=True)["donor_id"]
            .nunique()
        )
        cmv_count_values = {
            f"n_{ethnicity_key}_{cmv}": int(cmv_counts.get((ethnicity, cmv), 0))
            for ethnicity, ethnicity_key in [
                ("White", "white"),
                ("Hispanic or Latin", "hispanic_or_latin"),
            ]
            for cmv in ("negative", "positive")
        }
        if any(
            donor_counts.get(ethnicity, 0) < min_donors_per_group
            for ethnicity in ETHNICITY_GROUPS
        ):
            status_rows.append({
                "tissue": tissue,
                "cell_type": cell_type,
                "status": "Skipped: too few CMV-complete donors in an ethnicity group",
                "n_white_donors": int(donor_counts.get("White", 0)),
                "n_hispanic_or_latin_donors": int(
                    donor_counts.get("Hispanic or Latin", 0)
                ),
                **cmv_count_values,
            })
            continue

        model_data = group.copy()
        sex_values = model_data["sex"].astype("string")
        sex_levels = sorted(sex_values.dropna().unique().tolist())
        sex_reference = next(
            (value for value in sex_levels if value.casefold() == "male"),
            sex_levels[0] if sex_levels else None,
        )
        if sex_reference is not None:
            sex_levels = [sex_reference] + [
                value for value in sex_levels if value != sex_reference
            ]
        model_data["sex"] = pd.Categorical(sex_values, categories=sex_levels)

        def design_matrix(include_cmv):
            design = pd.DataFrame({
                "Intercept": np.ones(len(model_data), dtype=float),
                "Hispanic or Latin": (
                    model_data["ethnicity"].eq("Hispanic or Latin")
                    .astype(float).to_numpy()
                ),
            }, index=model_data.index)
            if model_data["sex"].nunique() > 1:
                sex_design = pd.get_dummies(
                    model_data["sex"], prefix="sex", drop_first=True, dtype=float
                )
                design = pd.concat([design, sex_design], axis=1)
            if include_cmv:
                design["CMV positive"] = model_data["cmv"].eq(
                    "positive"
                ).astype(float).to_numpy()
            return design

        baseline_design = design_matrix(include_cmv=False)
        adjusted_design = design_matrix(include_cmv=True)
        base_identifiable = (
            len(model_data) > baseline_design.shape[1]
            and np.linalg.matrix_rank(baseline_design.to_numpy())
            == baseline_design.shape[1]
        )
        adjusted_identifiable = (
            len(model_data) > adjusted_design.shape[1]
            and np.linalg.matrix_rank(adjusted_design.to_numpy())
            == adjusted_design.shape[1]
        )
        if not adjusted_identifiable:
            status_rows.append({
                "tissue": tissue,
                "cell_type": cell_type,
                "status": (
                    "Skipped: ethnicity and CMV effects are not separately "
                    "identifiable in these donors"
                ),
                "n_white_donors": int(donor_counts.get("White", 0)),
                "n_hispanic_or_latin_donors": int(
                    donor_counts.get("Hispanic or Latin", 0)
                ),
                **cmv_count_values,
            })
            continue

        for pathway in pathway_names:
            try:
                score = model_data[pathway].astype(float)
                if base_identifiable:
                    base_fit = sm.OLS(score, baseline_design).fit(
                        cov_type="HC3")
                    base_effect = float(base_fit.params["Hispanic or Latin"])
                    base_se = float(base_fit.bse["Hispanic or Latin"])
                    base_p = float(base_fit.pvalues["Hispanic or Latin"])
                else:
                    base_effect = base_se = base_p = np.nan
                adjusted_fit = sm.OLS(
                    score, adjusted_design
                ).fit(cov_type="HC3")
                base_interval = (
                    base_fit.conf_int().loc["Hispanic or Latin"].to_numpy()
                    if base_identifiable else [np.nan, np.nan]
                )
                adjusted_interval = adjusted_fit.conf_int().loc[
                    "Hispanic or Latin"
                ].to_numpy()
                cmv_interval = adjusted_fit.conf_int().loc[
                    "CMV positive"
                ].to_numpy()
                result_rows.append({
                    "tissue": tissue,
                    "cell_type": cell_type,
                    "pathway": pathway,
                    "n_white_donors": int(donor_counts.get("White", 0)),
                    "n_hispanic_or_latin_donors": int(
                        donor_counts.get("Hispanic or Latin", 0)
                    ),
                    **cmv_count_values,
                    "complete_case_ethnicity_effect": base_effect,
                    "complete_case_standard_error": base_se,
                    "complete_case_p_value": base_p,
                    "complete_case_ci_lower": float(base_interval[0]),
                    "complete_case_ci_upper": float(base_interval[1]),
                    "cmv_adjusted_ethnicity_effect": float(
                        adjusted_fit.params["Hispanic or Latin"]
                    ),
                    "cmv_adjusted_standard_error": float(
                        adjusted_fit.bse["Hispanic or Latin"]
                    ),
                    "cmv_adjusted_p_value": float(
                        adjusted_fit.pvalues["Hispanic or Latin"]
                    ),
                    "cmv_adjusted_ci_lower": float(adjusted_interval[0]),
                    "cmv_adjusted_ci_upper": float(adjusted_interval[1]),
                    "cmv_effect": float(adjusted_fit.params["CMV positive"]),
                    "cmv_standard_error": float(adjusted_fit.bse["CMV positive"]),
                    "cmv_p_value": float(adjusted_fit.pvalues["CMV positive"]),
                    "cmv_ci_lower": float(cmv_interval[0]),
                    "cmv_ci_upper": float(cmv_interval[1]),
                    "effect_change_after_cmv_adjustment": float(
                        adjusted_fit.params["Hispanic or Latin"] - base_effect
                    ),
                    "status": "Fit complete-case and CMV-adjusted HC3 OLS",
                })
            except Exception as exc:
                status_rows.append({
                    "tissue": tissue,
                    "cell_type": cell_type,
                    "pathway": pathway,
                    "status": f"Model failed: {exc}",
                    **cmv_count_values,
                })

    results = pd.DataFrame(result_rows)
    if not results.empty:
        for p_column, q_column in [
            ("complete_case_p_value", "complete_case_q_value"),
            ("cmv_adjusted_p_value", "cmv_adjusted_q_value"),
            ("cmv_p_value", "cmv_q_value"),
        ]:
            results[q_column] = np.nan
            valid = results[p_column].notna()
            if valid.any():
                results.loc[valid, q_column] = multipletests(
                    results.loc[valid, p_column], method="fdr_bh", alpha=alpha
                )[1]
    else:
        for q_column in [
            "complete_case_q_value", "cmv_adjusted_q_value", "cmv_q_value"
        ]:
            results[q_column] = pd.Series(dtype=float)

    if (
        not results.empty
        and baseline_results is not None
        and not baseline_results.empty
    ):
        baseline_columns = [
            "tissue", "cell_type", "pathway", "effect_hispanic_vs_white",
            "p_value", "q_value",
        ]
        available = [column for column in baseline_columns
                     if column in baseline_results.columns]
        baseline = baseline_results[available].rename(columns={
            "effect_hispanic_vs_white": "original_ethnicity_effect",
            "p_value": "original_p_value",
            "q_value": "original_q_value",
        })
        results = results.merge(
            baseline,
            on=["tissue", "cell_type", "pathway"],
            how="left",
            validate="one_to_one",
        )

    return {
        "results": results.sort_values(
            ["cmv_adjusted_q_value", "tissue", "cell_type", "pathway"],
            na_position="last",
        ).reset_index(drop=True) if not results.empty else results,
        "status": pd.DataFrame(status_rows),
    }


def plot_cmv_pathway_sensitivity(results, significant_original_only=True):
    """
    Plot the sensitivity of CMV-adjusted pathway results to the original ethnicity effects.

    Parameters
    ----------
    results : DataFrame
        DataFrame containing CMV-adjusted pathway results with required columns.
    significant_original_only : bool, optional
        If True, only plot pathways that were originally FDR-significant. Default is True.

    Returns
    -------
    tuple or None
        A tuple containing the matplotlib Figure and Axes objects if results are available to plot, otherwise None.

    Raises
    ------
    ValueError
        If required columns are missing in `results`.
    """
    import matplotlib.pyplot as plt

    if results.empty:
        print("No CMV-adjusted pathway results are available to plot.")
        return None
    plot_data = results.copy()
    if significant_original_only and "original_q_value" in plot_data:
        plot_data = plot_data.loc[plot_data["original_q_value"] < 0.05].copy()
    if plot_data.empty:
        print("No originally FDR-significant pathway findings are available to plot.")
        return None

    plot_data = plot_data.sort_values(
        ["original_q_value", "tissue", "cell_type", "pathway"],
        na_position="last",
    ).reset_index(drop=True)
    base_color = "#53636e"
    adjusted_color = "#7353a6"
    y_positions = np.arange(len(plot_data))
    offsets = (-0.12, 0.12)
    fig_height = max(4.0, 0.85 * len(plot_data) + 2.0)
    fig, (ax, details_ax) = plt.subplots(
        ncols=2,
        sharey=True,
        figsize=(12, fig_height),
        gridspec_kw={"width_ratios": [1.7, 0.75], "wspace": 0.03},
    )
    for index, row in plot_data.iterrows():
        base_x = row["complete_case_ethnicity_effect"]
        adjusted_x = row["cmv_adjusted_ethnicity_effect"]
        ax.plot(
            [base_x, adjusted_x],
            [y_positions[index] + offsets[0], y_positions[index] + offsets[1]],
            color="#b5bdc3",
            linewidth=1.2,
            zorder=1,
        )
        ax.errorbar(
            base_x,
            y_positions[index] + offsets[0],
            xerr=[[base_x - row["complete_case_ci_lower"]],
                  [row["complete_case_ci_upper"] - base_x]],
            fmt="o",
            color=base_color,
            ecolor=base_color,
            capsize=3,
            markersize=6,
            zorder=2,
        )
        ax.errorbar(
            adjusted_x,
            y_positions[index] + offsets[1],
            xerr=[[adjusted_x - row["cmv_adjusted_ci_lower"]],
                  [row["cmv_adjusted_ci_upper"] - adjusted_x]],
            fmt="o",
            color=adjusted_color,
            ecolor=adjusted_color,
            capsize=3,
            markersize=6,
            zorder=3,
        )

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    short_labels = [
        f"{row.tissue} — {row.cell_type}\n{row.pathway.replace('HALLMARK_', '').replace('_', ' ').title()}"
        for row in plot_data.itertuples(index=False)
    ]
    ax.set_yticks(y_positions, short_labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Hispanic/Latin − White pathway score difference")
    ax.set_title("Ethnicity pathway effects before and after CMV adjustment")
    ax.grid(axis="x", alpha=0.25)
    details_ax.set_xlim(0, 1)
    details_ax.set_xticks([])
    details_ax.tick_params(axis="y", left=False, labelleft=False)
    for spine in details_ax.spines.values():
        spine.set_visible(False)
    detail_columns = [0.04, 0.62]
    detail_headers = ["Ethnicity q\nbefore → after", "CMV q"]
    for x, header in zip(detail_columns, detail_headers):
        details_ax.text(
            x, 1.01, header, transform=details_ax.transAxes,
            fontsize=7, va="bottom", ha="left",
        )
    for index, row in plot_data.iterrows():
        detail_values = [
            f"{row['original_q_value']:.3g} → {row['cmv_adjusted_q_value']:.3g}",
            f"{row['cmv_q_value']:.3g}",
        ]
        for x, value in zip(detail_columns, detail_values):
            details_ax.text(
                x, y_positions[index], value,
                transform=details_ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8,
            )
    details_ax.set_ylim(ax.get_ylim())
    fig.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", linestyle="", color=base_color,
                       label="Sex-adjusted, CMV-complete donors"),
            plt.Line2D([0], [0], marker="o", linestyle="", color=adjusted_color,
                       label="Sex- and CMV-adjusted"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.62, 0.005),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.36, right=0.98, top=0.84,
                        bottom=0.23, wspace=0.03)
    plt.show()
    return fig, ax
