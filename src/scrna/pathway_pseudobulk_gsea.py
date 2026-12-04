"""Donor-level pseudobulk differential expression and preranked GSEA."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from statsmodels.stats.multitest import multipletests


def _enrichment_score_from_positions(n_genes, hit_positions):
    """
    Calculate the classic unweighted, signed GSEA enrichment score from hit positions.

    Parameters
    ----------
    n_genes : int
        Total number of genes in the ranked list.
    hit_positions : array-like of int
        Zero-based indices of the genes in the gene set within the ranked list.

    Returns
    -------
    score : float
        The enrichment score (ES) for the gene set.
    leading_edge : ndarray of int
        The zero-based indices of the leading edge subset of the gene set.
    """
    hit_positions = np.sort(np.asarray(hit_positions, dtype=int))
    n_hits = len(hit_positions)
    if n_hits == 0 or n_hits == n_genes:
        return np.nan, np.array([], dtype=int)
    hit_number = np.arange(1, n_hits + 1, dtype=float)
    after_hit = hit_number / n_hits - \
        (hit_positions - hit_number + 1) / (n_genes - n_hits)
    before_hit = (hit_number - 1) / n_hits - \
        (hit_positions - hit_number + 1) / (n_genes - n_hits)
    candidates = np.concatenate((after_hit, before_hit))
    extreme = int(np.argmax(np.abs(candidates)))
    score = float(candidates[extreme])
    hit_index = extreme % n_hits
    if score >= 0:
        leading_edge = hit_positions[:hit_index + 1]
    else:
        leading_edge = hit_positions[hit_index:]
    return score, leading_edge


def _enrichment_score(ranked_genes, gene_set):
    """
    Calculate the enrichment score for a gene set in a ranked list of genes.

    Parameters
    ----------
    ranked_genes : array-like of str
        The ranked list of gene names.
    gene_set : set of str
        The set of gene names to test for enrichment.

    Returns
    -------
    score : float
        The enrichment score (ES) for the gene set.
    leading_edge : ndarray of int
        The zero-based indices of the leading edge subset of the gene set.
    """
    ranked_genes = np.asarray(ranked_genes, dtype=object)
    hits = np.flatnonzero(np.isin(ranked_genes, list(gene_set)))
    return _enrichment_score_from_positions(len(ranked_genes), hits)[0]


def _permutation_gsea(ranked_genes, gene_sets, n_permutations, random_state):
    """
    Perform gene-set permutations for classic, unweighted preranked GSEA.

    Parameters
    ----------
    ranked_genes : array-like of str
        The ranked list of gene names.
    gene_sets : dict[str, set[str]]
        A dictionary mapping gene set names to sets of gene names.
    n_permutations : int
        The number of gene-set permutations to perform for each gene set.
    random_state : int
        Seed for the random number generator to ensure reproducibility.

    Returns
    -------
    results : pandas.DataFrame
        A DataFrame containing the enrichment results for each gene set, including
        the number of matched genes, enrichment score, normalized enrichment score,
        p-value, and leading edge genes.
    """
    rng = np.random.default_rng(random_state)
    n_genes = len(ranked_genes)
    rows = []
    normalized_ranking = np.asarray(
        [str(gene).casefold() for gene in ranked_genes], dtype=object
    )
    for pathway, genes in gene_sets.items():
        ranked_lookup = {
            gene: index for index, gene in enumerate(normalized_ranking)
        }
        normalized_set = {str(gene).casefold() for gene in genes}
        hit_positions = np.array(sorted(
            ranked_lookup[gene] for gene in normalized_set if gene in ranked_lookup
        ), dtype=int)
        size = len(hit_positions)
        if size < 10 or size >= n_genes:
            continue

        observed, leading_edge_positions = _enrichment_score_from_positions(
            n_genes, hit_positions
        )
        null_scores = np.empty(n_permutations, dtype=float)
        for index in range(n_permutations):
            positions = rng.choice(n_genes, size=size, replace=False)
            null_scores[index] = _enrichment_score_from_positions(
                n_genes, positions
            )[0]

        same_sign = null_scores[null_scores * observed >= 0]
        scale = np.mean(np.abs(same_sign)) if same_sign.size else np.nan
        nes = observed / scale if np.isfinite(scale) and scale > 0 else np.nan
        if observed >= 0:
            tail = null_scores[null_scores >= observed]
        else:
            tail = null_scores[null_scores <= observed]
        p_value = (len(tail) + 1) / (n_permutations + 1)
        rows.append({
            "gene_set": pathway,
            "n_genes_matched": size,
            "enrichment_score": observed,
            "normalized_enrichment_score": nes,
            "p_value": p_value,
            "leading_edge_genes": ", ".join(
                ranked_genes[leading_edge_positions].astype(str)
            ),
        })

    results = pd.DataFrame(rows)
    if not results.empty:
        results["q_value"] = multipletests(
            results["p_value"], method="fdr_bh")[1]
        results = results.sort_values("q_value").reset_index(drop=True)
    return results


def _fit_deseq2(counts, metadata, design, contrast, alpha):
    """
    Fit a DESeq2 model and return gene-level results.

    Parameters
    ----------
    counts : pandas.DataFrame
        A DataFrame of raw counts with genes as columns and samples as rows.
    metadata : pandas.DataFrame
        A DataFrame of sample metadata with samples as rows.
    design : str
        A formula string specifying the design of the model.
    contrast : list
        A list specifying the contrast for differential expression testing.
    alpha : float
        The significance threshold for adjusted p-values.

    Returns
    -------
    results : pandas.DataFrame
        A DataFrame containing the differential expression results for each gene,
        including log2 fold change, standard error, Wald statistic, p-value, and
        adjusted p-value.
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design=design,
        quiet=True,
    )
    dds.deseq2()
    stats = DeseqStats(
        dds,
        contrast=contrast,
        alpha=alpha,
        quiet=True,
    )
    stats.summary()
    return stats.results_df.rename_axis("gene").reset_index()


def analyze_pathway_pseudobulk_gsea(
    adata,
    findings,
    gene_sets,
    counts_layer="counts",
    min_cells_per_donor=20,
    min_donors_per_group=3,
    n_permutations=1000,
    alpha=0.05,
    random_state=0,
):
    """Fit sex- and CMV-adjusted ethnicity DE and Hallmark GSEA.

    Each tissue/cell-type analysis aggregates raw counts to one row per donor.
    The sex-plus-CMV model is fit only when its design matrix is full rank and
    residual degrees of freedom remain. Genes must have at least 10 pseudobulk
    counts in at least `min_donors_per_group` donors. GSEA uses signed DESeq2 Wald statistics
    and gene-set permutations; BH correction is applied across tested sets per
    model.

    Parameters
    ----------
    adata : AnnData
        Cell-level data with raw integer counts in `counts_layer`.
    findings : pandas.DataFrame
        Rows naming `tissue` and `cell_type`; optional `pathway` is retained.
    gene_sets : dict[str, set[str]]
        Hallmark gene sets from the local GMT file.
    counts_layer : str
        Layer containing raw counts.
    min_cells_per_donor : int
        Minimum cells required in a donor/tissue/cell-type pseudobulk.
    min_donors_per_group : int
        Minimum complete-case donors required in each ethnicity group.
    n_permutations : int
        Number of gene-set permutations for each ranked enrichment analysis.
    alpha : float
        DESeq2 significance threshold.
    random_state : int
        Seed for reproducible gene-set permutations.

    Returns
    -------
    dict
        `differential_expression`, `gsea`, and per-model `status` tables.
    """
    required_obs = {
        "donor_id", "tissue", "MMoCHi_annotation", "self_reported_ethnicity",
        "sex", "cmv",
    }
    missing = sorted(required_obs.difference(adata.obs.columns))
    if missing:
        raise ValueError(f"AnnData obs is missing columns: {missing}")
    if counts_layer not in adata.layers:
        raise ValueError(
            f"AnnData is missing the '{counts_layer}' count layer.")
    if not {"tissue", "cell_type"}.issubset(findings.columns):
        raise ValueError("Findings must contain tissue and cell_type columns.")
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive.")

    ethnicity_aliases = {
        "white": "White",
        "hispanic or latin": "Hispanic or Latin",
        "hispanic/latin": "Hispanic or Latin",
        "hispanic/latino": "Hispanic or Latin",
        "hispanic or latino": "Hispanic or Latin",
        "latino": "Hispanic or Latin",
    }
    de_frames = []
    gsea_frames = []
    status_rows = []
    obs = adata.obs

    for finding_index, finding in findings.drop_duplicates(
        ["tissue", "cell_type"]
    ).reset_index(drop=True).iterrows():
        mask = (
            obs["tissue"].eq(finding["tissue"])
            & obs["MMoCHi_annotation"].eq(finding["cell_type"])
        ).to_numpy()
        cell_positions = np.flatnonzero(mask)
        if not len(cell_positions):
            status_rows.append({
                **finding.to_dict(),
                "model": "all",
                "status": "Skipped: no matching cells",
            })
            continue

        cell_meta = obs.iloc[cell_positions][[
            "donor_id", "self_reported_ethnicity", "sex", "cmv"
        ]].copy()
        cell_meta["ethnicity"] = (
            cell_meta["self_reported_ethnicity"].astype(
                "string").str.strip().str.casefold()
            .map(ethnicity_aliases)
        )
        cell_meta["sex"] = cell_meta["sex"].astype(
            "string").str.strip().str.casefold()
        cell_meta["cmv"] = cell_meta["cmv"].astype(
            "string").str.strip().str.casefold()
        donor_metadata = cell_meta.groupby("donor_id", observed=True).agg(
            ethnicity_n=("ethnicity", "nunique"),
            sex_n=("sex", "nunique"),
            cmv_n=("cmv", "nunique"),
            ethnicity=("ethnicity", "first"),
            sex=("sex", "first"),
            cmv=("cmv", "first"),
            n_cells=("donor_id", "size"),
        )
        complete_cells = cell_meta.groupby(
            "donor_id", observed=True
        )[["ethnicity", "sex", "cmv"]].apply(
            lambda group: int(group.notna().all(axis=1).sum())
        )
        donor_metadata["complete_cells"] = complete_cells
        if donor_metadata[["ethnicity_n", "sex_n", "cmv_n"]].gt(1).any(axis=None):
            status_rows.append({
                **finding.to_dict(),
                "model": "all",
                "status": "Skipped: inconsistent donor metadata",
            })
            continue
        donor_metadata = donor_metadata.loc[
            donor_metadata["n_cells"].ge(min_cells_per_donor)
            & donor_metadata["complete_cells"].eq(donor_metadata["n_cells"])
            & donor_metadata["ethnicity"].isin(["White", "Hispanic or Latin"])
            & donor_metadata["sex"].isin(["female", "male"])
            & donor_metadata["cmv"].isin(["positive", "negative"])
        ].copy()
        group_counts = donor_metadata["ethnicity"].value_counts()
        if any(
            group_counts.get(group, 0) < min_donors_per_group
            for group in ["White", "Hispanic or Latin"]
        ):
            status_rows.append({
                **finding.to_dict(), "model": "all",
                "status": "Skipped: fewer than the minimum complete-case donors per ethnicity",
                "n_white": int(group_counts.get("White", 0)),
                "n_hispanic_or_latin": int(group_counts.get("Hispanic or Latin", 0)),
            })
            continue

        donor_ids = donor_metadata.index
        retained = cell_meta["donor_id"].isin(donor_ids).to_numpy()
        selected_positions = cell_positions[retained]
        selected_donors = cell_meta.loc[retained,
                                        "donor_id"].astype(str).to_numpy()
        donor_order = donor_ids.astype(str).to_list()
        row_codes = pd.Categorical(
            selected_donors, categories=donor_order).codes
        aggregate = sparse.csr_matrix(
            (np.ones(len(row_codes), dtype=np.int8),
             (row_codes, np.arange(len(row_codes)))),
            shape=(len(donor_order), len(row_codes)),
        )
        raw_counts = adata.layers[counts_layer][selected_positions]
        if not sparse.issparse(raw_counts):
            raw_counts = sparse.csr_matrix(np.asarray(raw_counts))
        pseudobulk_counts = (aggregate @ raw_counts).toarray()
        counts = pd.DataFrame(
            pseudobulk_counts,
            index=donor_order,
            columns=adata.var_names.astype(str),
        ).round().astype("int64")
        counts = counts.loc[:, counts.ge(10).sum(
            axis=0).ge(min_donors_per_group)]
        if counts.shape[1] == 0:
            status_rows.append({
                **finding.to_dict(), "model": "all",
                "status": "Skipped: no genes passed the pseudobulk count filter",
                "n_donors": len(donor_metadata),
            })
            continue
        metadata = donor_metadata.loc[donor_ids,
                                      ["ethnicity", "sex", "cmv"]].copy()
        metadata.index = metadata.index.astype(str)
        metadata["ethnicity"] = pd.Categorical(
            metadata["ethnicity"], categories=["White", "Hispanic or Latin"]
        )
        metadata["sex"] = pd.Categorical(
            metadata["sex"], categories=["female", "male"])
        metadata["cmv"] = pd.Categorical(
            metadata["cmv"], categories=["negative", "positive"])

        model_name = "sex_cmv_adjusted"
        design = "~ sex + cmv + ethnicity"
        design_matrix = pd.get_dummies(
            metadata[["sex", "cmv", "ethnicity"]],
            drop_first=True,
            dtype=float,
        )
        design_matrix.insert(0, "Intercept", 1.0)
        is_rank_deficient = (
            np.linalg.matrix_rank(design_matrix.to_numpy())
            < design_matrix.shape[1]
        )
        has_no_residual_df = len(metadata) <= design_matrix.shape[1]
        if is_rank_deficient or has_no_residual_df:
            status_rows.append({
                **finding.to_dict(), "model": model_name,
                "status": (
                    "Skipped: design is rank deficient or has no residual "
                    "degrees of freedom"
                ),
                "n_donors": len(metadata),
            })
            continue
        try:
            result = _fit_deseq2(
                counts,
                metadata[["sex", "cmv", "ethnicity"]],
                design,
                ["ethnicity", "Hispanic or Latin", "White"],
                alpha,
            )
        except Exception as exc:
            status_rows.append({
                **finding.to_dict(), "model": model_name,
                "status": f"Skipped: DESeq2 fit failed ({type(exc).__name__}: {exc})",
                "n_donors": len(metadata),
            })
            continue

        result["model"] = model_name
        for key in ["tissue", "cell_type", "pathway"]:
            if key in finding:
                result[key] = finding[key]
        result["n_white_donors"] = int(metadata["ethnicity"].eq("White").sum())
        result["n_hispanic_or_latin_donors"] = int(
            metadata["ethnicity"].eq("Hispanic or Latin").sum()
        )
        result["n_genes_tested"] = int(result["stat"].notna().sum())
        de_frames.append(result)
        ranked = result.loc[result["stat"].notna(), ["gene", "stat"]].sort_values(
            "stat", ascending=False
        )
        ranked["_gene_key"] = ranked["gene"].astype(str).str.casefold()
        ranked["_abs_stat"] = ranked["stat"].abs()
        ranked = (
            ranked.sort_values("_abs_stat", ascending=False)
            .drop_duplicates("_gene_key")
            .sort_values("stat", ascending=False)
        )
        gsea = _permutation_gsea(
            ranked["gene"].astype(str).to_numpy(),
            gene_sets,
            n_permutations,
            random_state + finding_index,
        )
        gsea["model"] = model_name
        for key in ["tissue", "cell_type"]:
            if key in finding:
                gsea[key] = finding[key]
        if "pathway" in finding:
            gsea["source_pathway"] = finding["pathway"]
        gsea_frames.append(gsea)
        status_rows.append({
            **finding.to_dict(), "model": model_name,
            "status": "Fit sex- and CMV-adjusted DESeq2 and GSEA",
            "n_donors": len(metadata),
            "n_white_donors": int(metadata["ethnicity"].eq("White").sum()),
            "n_hispanic_or_latin_donors": int(
                metadata["ethnicity"].eq("Hispanic or Latin").sum()
            ),
            "n_genes_tested": int(result["stat"].notna().sum()),
        })

    return {
        "differential_expression": (
            pd.concat(de_frames, ignore_index=True)
            if de_frames else pd.DataFrame()
        ),
        "gsea": pd.concat(gsea_frames, ignore_index=True) if gsea_frames else pd.DataFrame(),
        "status": pd.DataFrame(status_rows),
    }
