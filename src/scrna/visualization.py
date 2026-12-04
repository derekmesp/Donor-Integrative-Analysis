"""Reusable single-cell embedding visualizations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy import sparse
from src.shared.palettes import antibody_status_palette, publication_palette


_ETHNICITY_ALIASES = {
    "White": {"white"},
    "Hispanic or Latin": {
        "hispanic or latin",
        "hispanic/latin",
        "hispanic/latino",
        "hispanic or latino",
        "latino",
    },
}


def plot_umap_by_ethnicity(
    adata,
    annotation_column="MMoCHi_annotation",
    ethnicity_column="self_reported_ethnicity",
    donor_column="donor_id",
):
    """
    Plot UMAP embeddings of single-cell data, colored by a specified annotation,
    and faceted by ethnicity groups.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    annotation_column : str, optional
        Column in `adata.obs` containing the annotation to color by. Default is "MMoCHi_annotation".
    ethnicity_column : str, optional
        Column in `adata.obs` containing the self-reported ethnicity. Default is "self_reported_ethnicity".
    donor_column : str, optional
        Column in `adata.obs` containing the donor ID. Default is "donor_id".

    Raises
    ------
    ValueError
        If required columns are missing in `adata.obs` or if no cells are found for any ethnicity group.
    """
    required = {annotation_column, ethnicity_column, donor_column}
    missing = sorted(required.difference(adata.obs.columns))
    if missing:
        raise ValueError(
            f"AnnData is missing required observation columns: {missing}")
    if "X_umap" not in adata.obsm:
        raise ValueError(
            "AnnData does not contain an X_umap embedding. Compute UMAP first."
        )

    ethnicity = (
        adata.obs[ethnicity_column].astype("string").str.strip().str.casefold()
    )
    group_masks = {
        group: ethnicity.isin(aliases)
        for group, aliases in _ETHNICITY_ALIASES.items()
    }
    empty_groups = [group for group,
                    mask in group_masks.items() if not mask.any()]
    if empty_groups:
        raise ValueError(
            "No cells found for ethnicity group(s): " + ", ".join(empty_groups)
        )

    categories = list(
        adata.obs[annotation_column].astype("category").cat.categories
    )
    palette_key = f"{annotation_column}_colors"
    palette = adata.uns.get(palette_key)
    if palette is None or len(palette) != len(categories):
        palette = sc.pl.palettes.default_102
        if len(categories) <= len(palette):
            palette = list(palette[:len(categories)])
        else:
            palette = [
                plt.get_cmap("hsv", len(categories))(i)
                for i in range(len(categories))
            ]

    n_cells = {group: int(mask.sum()) for group, mask in group_masks.items()}
    n_donors = {
        group: int(adata.obs.loc[mask, donor_column].nunique())
        for group, mask in group_masks.items()
    }
    fig_height = max(6, 0.28 * len(categories) + 1)
    fig, axes = plt.subplots(
        1, 2, figsize=(15, fig_height), sharex=True, sharey=True
    )
    for group, ax in zip(group_masks, axes):
        subset = adata[group_masks[group].to_numpy()].copy()
        sc.pl.umap(
            subset,
            color=annotation_column,
            palette=palette,
            ax=ax,
            show=False,
            legend_loc=None,
            title=(
                f"{group.replace('Hispanic or Latin', 'Hispanic/Latin')}\n"
                f"{n_cells[group]:,} cells, {n_donors[group]} donors"
            ),
            frameon=False,
        )

    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", markersize=6,
            markerfacecolor=palette[index], markeredgecolor="none",
            label=str(category),
        )
        for index, category in enumerate(categories)
    ]
    fig.legend(
        handles=handles,
        title=annotation_column,
        loc="center left",
        bbox_to_anchor=(0.78, 0.5),
        frameon=False,
        fontsize=8,
    )
    fig.suptitle("T-cell annotations by ethnicity on the shared UMAP", y=0.98)
    fig.tight_layout(rect=[0, 0, 0.77, 0.94])
    plt.show()


def plot_pathway_scores_on_umap(
    adata,
    donor_pathway_scores,
    findings,
    donor_column="donor_id",
    tissue_column="tissue",
    cell_type_column="MMoCHi_annotation",
    ethnicity_column="ethnicity",
):
    """
    Plot donor-level pathway scores on a shared UMAP embedding, faceted by ethnicity.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix containing UMAP embeddings in `adata.obsm["X_umap"]
    donor_pathway_scores : pd.DataFrame
        DataFrame containing donor-level pathway scores with columns for donor ID, tissue, cell type, and ethnicity.
    findings : pd.DataFrame
        DataFrame containing pathway findings with columns for tissue, cell type, and pathway.
    donor_column : str, optional
        Column name in `donor_pathway_scores` and `adata.obs` for donor ID
    tissue_column : str, optional
        Column name in `donor_pathway_scores` and `adata.obs` for tissue type
    cell_type_column : str, optional
        Column name in `donor_pathway_scores` and `adata.obs` for cell type
    ethnicity_column : str, optional
        Column name in `donor_pathway_scores` for ethnicity

    Raises
    ------
    ValueError
        If required columns are missing in `adata.obs`, `donor_pathway_scores`, or `findings`, or if no pathway findings are available to plot.
    """
    if "X_umap" not in adata.obsm:
        raise ValueError("AnnData does not contain an X_umap embedding.")
    required_score_columns = {
        donor_column, tissue_column, "MMoCHi_annotation", "ethnicity"
    }
    missing_scores = sorted(required_score_columns.difference(
        donor_pathway_scores.columns
    ))
    if missing_scores:
        raise ValueError(
            f"Donor pathway scores are missing columns: {missing_scores}"
        )
    required_obs = {donor_column, tissue_column,
                    cell_type_column, "self_reported_ethnicity"}
    missing_obs = sorted(required_obs.difference(adata.obs.columns))
    if missing_obs:
        raise ValueError(f"AnnData obs is missing columns: {missing_obs}")
    required_findings = {"tissue", "cell_type", "pathway"}
    missing_findings = sorted(required_findings.difference(findings.columns))
    if missing_findings:
        raise ValueError(f"Findings are missing columns: {missing_findings}")
    if findings.empty:
        print("No pathway findings are available to map onto the UMAP.")
        return None

    ethnicity_aliases = {
        "white": "White",
        "hispanic or latin": "Hispanic or Latin",
        "hispanic/latin": "Hispanic or Latin",
        "hispanic/latino": "Hispanic or Latin",
        "hispanic or latino": "Hispanic or Latin",
        "latino": "Hispanic or Latin",
    }
    ethnicity_groups = ("White", "Hispanic or Latin")
    coords = np.asarray(adata.obsm["X_umap"])
    obs = adata.obs[[donor_column, tissue_column,
                     cell_type_column, "self_reported_ethnicity"]].copy()
    obs["_umap_x"] = coords[:, 0]
    obs["_umap_y"] = coords[:, 1]
    obs["_tissue_key"] = obs[tissue_column].astype(
        "string").str.strip().str.casefold()
    obs["_cell_type_key"] = obs[cell_type_column].astype(
        "string").str.strip().str.casefold()
    obs["_ethnicity"] = obs["self_reported_ethnicity"].astype(
        "string").str.strip().str.casefold().map(ethnicity_aliases)

    score_metadata = donor_pathway_scores.copy()
    score_metadata["_tissue_key"] = score_metadata[tissue_column].astype(
        "string").str.strip().str.casefold()
    score_metadata["_cell_type_key"] = score_metadata["MMoCHi_annotation"].astype(
        "string").str.strip().str.casefold()
    score_metadata["_ethnicity"] = score_metadata[ethnicity_column].astype(
        "string").str.strip().str.casefold().map(ethnicity_aliases)

    findings_to_plot = findings.drop_duplicates(
        ["tissue", "cell_type", "pathway"]
    ).reset_index(drop=True)
    n_findings = len(findings_to_plot)
    fig_height = max(4.0, 3.6 * n_findings + 1.0)
    fig, axes = plt.subplots(
        n_findings,
        3,
        figsize=(12, fig_height),
        squeeze=False,
        gridspec_kw={"width_ratios": [1, 1, 0.045],
                     "wspace": 0.14, "hspace": 0.38},
    )
    plotted_rows = 0

    for row_index, finding in findings_to_plot.iterrows():
        tissue_key = str(finding["tissue"]).strip().casefold()
        cell_type_key = str(finding["cell_type"]).strip().casefold()
        pathway = finding["pathway"]
        if pathway not in score_metadata.columns:
            for ax in axes[row_index, :2]:
                ax.set_axis_off()
                ax.text(
                    0.5, 0.5, f"Missing pathway score: {pathway}", ha="center", va="center")
            axes[row_index, 2].set_axis_off()
            continue

        samples = score_metadata.loc[
            score_metadata["_tissue_key"].eq(tissue_key)
            & score_metadata["_cell_type_key"].eq(cell_type_key)
            & score_metadata["_ethnicity"].isin(ethnicity_groups)
            & score_metadata[pathway].notna(),
            [donor_column, pathway],
        ].copy()
        if samples.duplicated(donor_column).any():
            raise ValueError(
                "Expected one pathway score per donor, tissue, and cell type."
            )
        panel_cells = obs.loc[
            obs["_tissue_key"].eq(tissue_key)
            & obs["_cell_type_key"].eq(cell_type_key)
        ].merge(samples, on=donor_column, how="inner", validate="many_to_one")
        if panel_cells.empty:
            for ax in axes[row_index, :2]:
                ax.set_axis_off()
                ax.text(0.5, 0.5, "No scored cells", ha="center", va="center")
            axes[row_index, 2].set_axis_off()
            continue

        plotted_rows += 1
        score_values = panel_cells[pathway].astype(float)
        lower, upper = float(score_values.min()), float(score_values.max())
        if lower == upper:
            lower -= 0.5
            upper += 0.5
        norm = Normalize(vmin=lower, vmax=upper)
        tissue_cells = panel_cells
        x_margin = max(0.5, 0.04 * np.ptp(tissue_cells["_umap_x"]))
        y_margin = max(0.5, 0.04 * np.ptp(tissue_cells["_umap_y"]))
        x_limits = (tissue_cells["_umap_x"].min() - x_margin,
                    tissue_cells["_umap_x"].max() + x_margin)
        y_limits = (tissue_cells["_umap_y"].min() - y_margin,
                    tissue_cells["_umap_y"].max() + y_margin)

        for ethnicity, ax in zip(ethnicity_groups, axes[row_index, :2]):
            ethnicity_cells = panel_cells.loc[
                panel_cells["_ethnicity"].eq(ethnicity)
            ]
            if ethnicity_cells.empty:
                ax.text(0.5, 0.5, "No donors", transform=ax.transAxes,
                        ha="center", va="center")
            group = ethnicity_cells
            if not group.empty:
                ax.scatter(
                    group["_umap_x"], group["_umap_y"],
                    c=group[pathway].astype(float), cmap="viridis", norm=norm,
                    marker="o", s=9, alpha=0.78, linewidths=0,
                    rasterized=True,
                )
            ax.set_xlim(x_limits)
            ax.set_ylim(y_limits)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(ethnicity.replace(
                "Hispanic or Latin", "Hispanic/Latin"))
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)

        pathway_label = str(pathway).replace(
            "HALLMARK_", "").replace("_", " ").title()
        q_value = finding.get("original_q_value",
                              finding.get("q_value", np.nan))
        q_label = f"; ethnicity q={q_value:.3g}" if pd.notna(q_value) else ""
        axes[row_index, 0].set_title(
            f"{finding['tissue']} · {finding['cell_type']} · {pathway_label}{q_label}\nWhite",
            fontsize=9,
        )
        axes[row_index, 1].set_title("Hispanic/Latin")
        colorbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap="viridis"), cax=axes[row_index, 2]
        )
        colorbar.set_label("Donor pathway score", fontsize=8)
        colorbar.ax.tick_params(labelsize=7)

    fig.suptitle(
        "Donor-level pathway scores mapped onto the shared UMAP by ethnicity",
        y=0.995,
        fontsize=12,
    )
    fig.subplots_adjust(
        left=0.06, right=0.97, top=0.87, bottom=0.04,
        wspace=0.14, hspace=0.38,
    )
    if plotted_rows == 0:
        plt.close(fig)
        print("No pathway finding had matching cells with pathway scores.")
        return None
    plt.show()
    return fig, axes


def plot_pathway_gsea_dotplot(
    gsea_results,
    q_threshold=0.05,
    top_n=12,
):
    """
    Plot a dot plot of GSEA results, faceted by tissue and cell type.

    Parameters
    ----------
    gsea_results : pd.DataFrame
        DataFrame containing GSEA results with columns for tissue, cell type, source pathway, gene set, model, normalized enrichment score, and q value.
    q_threshold : float, optional
        Adjusted p-value threshold for significance. Default is 0.05.
    top_n : int, optional
        Number of top significant gene sets to display per tissue/cell type. Default is 12.

    Raises
    ------
    ValueError
        If required columns are missing in `gsea_results` or if no significant findings are available to plot.
    """
    required = {
        "tissue", "cell_type", "source_pathway", "gene_set", "model",
        "normalized_enrichment_score", "q_value",
    }
    missing = sorted(required.difference(gsea_results.columns))
    if missing:
        raise ValueError(f"GSEA results are missing columns: {missing}")
    data = gsea_results.loc[
        gsea_results["q_value"].lt(q_threshold)
        & gsea_results["normalized_enrichment_score"].notna()
        & gsea_results["model"].eq("sex_cmv_adjusted")
    ].copy()
    if data.empty:
        print(f"No GSEA terms pass q < {q_threshold:g}.")
        return None, None

    finding_columns = ["tissue", "cell_type", "source_pathway"]
    finding_keys = data[finding_columns].drop_duplicates(
    ).reset_index(drop=True)
    selected_panels = []
    for _, finding in finding_keys.iterrows():
        match = np.ones(len(data), dtype=bool)
        for column in finding_columns:
            match &= data[column].eq(finding[column]).to_numpy()
        panel = data.loc[match].copy()
        term_order = (
            panel.groupby("gene_set", observed=True)["q_value"]
            .min().sort_values().head(top_n).index.tolist()
        )
        panel = panel.loc[panel["gene_set"].isin(term_order)].copy()
        panel["_finding_index"] = len(selected_panels)
        selected_panels.append((finding, panel, term_order))

    fig, axes = plt.subplots(
        1, len(selected_panels),
        figsize=(8.2 * len(selected_panels), max(4.2, 0.34 * top_n + 1.5)),
        squeeze=False,
    )
    negative_color = "#B44C5A"
    positive_color = "#2878B5"
    for ax, (finding, panel, term_order) in zip(axes[0], selected_panels):
        y_positions = {term: index for index, term in enumerate(term_order)}
        for term in term_order:
            term_rows = panel.loc[panel["gene_set"].eq(term)]
            for _, row in term_rows.iterrows():
                y = y_positions[term]
                nes = float(row["normalized_enrichment_score"])
                q_value = max(float(row["q_value"]), np.finfo(float).tiny)
                size = 28 + 22 * min(-np.log10(q_value), 8)
                color = positive_color if nes >= 0 else negative_color
                ax.scatter(
                    nes, y, s=size, color=color,
                    marker="o",
                    edgecolor="white", linewidth=0.6, zorder=3,
                )

        ax.axvline(0, color="#333333", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(term_order)))
        ax.set_yticklabels([
            term.replace("HALLMARK_", "").replace("_", " ").title()
            for term in term_order
        ], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Normalized enrichment score (NES)")
        ax.set_title(
            f"{finding['tissue']} · {finding['cell_type']}\n"
            "Original pathway-score hit: "
            f"{finding['source_pathway'].replace('HALLMARK_', '').replace('_', ' ').title()}",
            fontsize=10,
        )
        ax.grid(axis="x", alpha=0.25)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=negative_color,
               markeredgecolor="white", label="NES < 0", markersize=8),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=positive_color,
               markeredgecolor="white", label="NES > 0", markersize=8),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.5, 1.015),
        ncol=2, frameon=False, fontsize=9,
    )
    fig.suptitle(
        f"Sex + CMV adjusted · top GSEA findings "
        f"(q < {q_threshold:g}; dot size = −log10(q))",
        y=1.08, fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2)
    plt.show()
    return fig, axes


def plot_pseudobulk_de_volcano(
    de_results,
    q_threshold=0.05,
    top_n_labels=5,
    figure_title="Pseudobulk differential expression",
):
    """
    Plot volcano plots of pseudobulk differential-expression results. 

    Each panel represents one tissue/cell-type combination. Dots show log2 fold change (Hispanic/Latin vs White) on the x-axis and -log10(adjusted p-value) on the y-axis.

    Parameters
    ----------
    de_results : pd.DataFrame
        DataFrame containing pseudobulk differential-expression results with columns for tissue, cell type, model, gene, log2FoldChange, and padj.
    q_threshold : float, optional
        Adjusted p-value threshold for significance. Default is 0.05.
    top_n_labels : int, optional
        Number of top significant genes to label in each panel. Default is 5.
    figure_title : str, optional
        Title for the entire figure. Default is "Pseudobulk differential expression".

    Raises
    ------
    ValueError
        If required columns are missing in `de_results` or if no significant findings are available to plot.
    """
    required = {
        "tissue", "cell_type", "model", "gene", "log2FoldChange", "padj",
    }
    missing = sorted(required.difference(de_results.columns))
    if missing:
        raise ValueError(
            f"Differential-expression results are missing columns: {missing}")
    data = de_results.loc[
        de_results["log2FoldChange"].notna() & de_results["padj"].notna()
    ].copy()
    if data.empty:
        print("No DESeq2 results with adjusted p-values are available to plot.")
        return None, None

    models = ["sex_cmv_adjusted"]
    data = data.loc[data["model"].isin(models)].copy()
    significant_findings = data.loc[data["padj"].lt(q_threshold)]
    findings = (
        significant_findings[["tissue", "cell_type"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if findings.empty:
        print(
            f"No tissue/cell-type panels have genes passing FDR "
            f"(adjusted p-value < {q_threshold:g}) for the selected model."
        )
        return None, None

    n_rows = len(findings)
    n_columns = max(1, len(models))
    fig, axes = plt.subplots(
        n_rows, n_columns,
        figsize=(5.4 * n_columns, 4.0 * n_rows),
        squeeze=False,
    )
    negative_color = "#B44C5A"
    positive_color = "#2878B5"

    for row_index, finding in findings.iterrows():
        for column_index, model in enumerate(models):
            ax = axes[row_index, column_index]
            mask = (
                data["tissue"].eq(finding["tissue"])
                & data["cell_type"].eq(finding["cell_type"])
                & data["model"].eq(model)
            )
            panel = data.loc[mask].copy()
            if panel.empty:
                ax.set_visible(False)
                continue
            panel["_neg_log10_q"] = -np.log10(
                panel["padj"].clip(lower=np.finfo(float).tiny)
            )
            significant = panel["padj"].lt(q_threshold)
            colors = np.where(
                panel["log2FoldChange"].ge(0), positive_color, negative_color
            )
            ax.scatter(
                panel.loc[~significant, "log2FoldChange"],
                panel.loc[~significant, "_neg_log10_q"],
                s=12, color="#BFC4C9", alpha=0.55, linewidth=0,
            )
            ax.scatter(
                panel.loc[significant, "log2FoldChange"],
                panel.loc[significant, "_neg_log10_q"],
                s=20, color=colors[significant.to_numpy()], alpha=0.85,
                linewidth=0,
            )
            label_rows = panel.loc[significant].nsmallest(
                top_n_labels, "padj"
            )
            for label_index, (_, gene_row) in enumerate(label_rows.iterrows()):
                ax.annotate(
                    str(gene_row["gene"]),
                    (gene_row["log2FoldChange"], gene_row["_neg_log10_q"]),
                    xytext=(4, 4 + (label_index % 3) * 4),
                    textcoords="offset points", fontsize=7,
                )
            ax.axvline(0, color="#444444", linestyle="--", linewidth=0.8)
            ax.axhline(-np.log10(q_threshold), color="#666666",
                       linestyle=":", linewidth=0.8)
            ax.set_xlabel("Log2 fold change (Hispanic/Latin vs White)")
            ax.set_ylabel("−log10(adjusted p-value)")
            ax.set_title(
                f"{finding['tissue']} · {finding['cell_type']}\n"
                f"{'Sex-adjusted' if model == 'sex_adjusted' else 'Sex + CMV-adjusted'}",
                fontsize=10,
            )
            ax.grid(alpha=0.2)

    fig.suptitle(figure_title, y=1.01, fontsize=13)
    fig.tight_layout()
    plt.show()
    return fig, axes


def plot_pathway_leading_edge_heatmap(
    adata,
    gsea_results,
    tissue,
    cell_type,
    source_pathway,
    gene_set,
    model="sex_cmv_adjusted",
    counts_layer="counts",
    min_cells_per_donor=20,
    n_genes=20,
):
    """
    Plot a heatmap of leading-edge genes from GSEA results, aggregated at the donor level.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix containing single-cell counts and metadata.
    gsea_results : pd.DataFrame
        DataFrame containing GSEA results with columns for tissue, cell type, source pathway, gene set, model, and leading-edge genes.
    tissue : str
        Tissue type to filter GSEA results and AnnData observations.
    cell_type : str
        Cell type to filter GSEA results and AnnData observations.
    source_pathway : str
        Source pathway to filter GSEA results.
    gene_set : str
        Gene set to filter GSEA results.
    model : str, optional
        Model name to filter GSEA results. Default is "sex_cmv_adjusted".
    counts_layer : str, optional
        Name of the count layer in `adata.layers` to use for aggregation. Default is "counts".
    min_cells_per_donor : int, optional
        Minimum number of cells required per donor to include in the heatmap. Default is 20.
    n_genes : int, optional
        Maximum number of leading-edge genes to include in the heatmap. Default is 20.

    Raises
    ------
    ValueError
        If required columns are missing in `gsea_results` or `adata.obs`, or if the specified count layer is not present in `adata.layers`. Also raises an error if no donors meet
        the cell-count and metadata requirements for the heatmap.
    """
    required_results = {
        "tissue", "cell_type", "source_pathway", "gene_set", "model",
        "leading_edge_genes",
    }
    missing_results = sorted(required_results.difference(gsea_results.columns))
    if missing_results:
        raise ValueError(
            f"GSEA results are missing columns: {missing_results}")
    required_obs = {
        "donor_id", "tissue", "MMoCHi_annotation",
        "self_reported_ethnicity", "sex", "cmv",
    }
    missing_obs = sorted(required_obs.difference(adata.obs.columns))
    if missing_obs:
        raise ValueError(f"AnnData obs is missing columns: {missing_obs}")
    if counts_layer not in adata.layers:
        raise ValueError(
            f"AnnData is missing the '{counts_layer}' count layer.")

    rows = gsea_results.loc[
        gsea_results["tissue"].eq(tissue)
        & gsea_results["cell_type"].eq(cell_type)
        & gsea_results["source_pathway"].eq(source_pathway)
        & gsea_results["gene_set"].eq(gene_set)
        & gsea_results["model"].eq(model)
    ]
    if rows.empty:
        print(
            f"No GSEA result found for {gene_set} in {tissue} / {cell_type} ({model}).")
        return None, None
    leading_edge = [
        gene.strip() for gene in str(rows.iloc[0]["leading_edge_genes"]).split(",")
        if gene.strip()
    ][:n_genes]
    if not leading_edge:
        print(f"No leading-edge genes are available for {gene_set}.")
        return None, None

    gene_lookup = {}
    for index, gene in enumerate(adata.var_names.astype(str)):
        gene_lookup.setdefault(gene.casefold(), index)
    selected_genes = [
        gene for gene in leading_edge if gene.casefold() in gene_lookup
    ]
    if not selected_genes:
        print("Leading-edge genes do not match adata.var_names.")
        return None, None

    obs = adata.obs
    mask = (
        obs["tissue"].eq(tissue)
        & obs["MMoCHi_annotation"].eq(cell_type)
    ).to_numpy()
    positions = np.flatnonzero(mask)
    if not len(positions):
        print(f"No cells are available for {tissue} / {cell_type}.")
        return None, None

    metadata = obs.iloc[positions][[
        "donor_id", "self_reported_ethnicity", "sex", "cmv"
    ]].copy()
    metadata["donor_id"] = metadata["donor_id"].astype(str)
    ethnicity = metadata["self_reported_ethnicity"].astype(
        "string").str.strip().str.casefold()
    ethnicity_map = {
        alias: "White" for alias in ["white", "unknown"]
    }
    ethnicity_map.update({
        alias: "Hispanic or Latin"
        for alias in [
            "hispanic or latin", "hispanic/latin", "hispanic/latino",
            "hispanic or latino", "latino",
        ]
    })
    metadata["ethnicity"] = ethnicity.map(ethnicity_map)
    metadata["sex"] = metadata["sex"].astype(
        "string").str.strip().str.casefold()
    metadata["cmv"] = metadata["cmv"].astype(
        "string").str.strip().str.casefold()
    grouped = metadata.groupby("donor_id", observed=True)
    donor_meta = grouped.agg(
        ethnicity=("ethnicity", "first"),
        sex=("sex", "first"),
        cmv=("cmv", "first"),
        n_cells=("donor_id", "size"),
        ethnicity_n=("ethnicity", "nunique"),
        sex_n=("sex", "nunique"),
        cmv_n=("cmv", "nunique"),
    )
    donor_meta.index = donor_meta.index.astype(str)
    donor_meta = donor_meta.loc[
        donor_meta["n_cells"].ge(min_cells_per_donor)
        & donor_meta["ethnicity"].isin(["White", "Hispanic or Latin"])
        & donor_meta["sex"].isin(["female", "male"])
        & donor_meta["cmv"].isin(["positive", "negative"])
        & donor_meta["ethnicity_n"].le(1)
        & donor_meta["sex_n"].le(1)
        & donor_meta["cmv_n"].le(1)
    ].copy()
    if donor_meta.empty:
        print("No donors meet the cell-count and metadata requirements for this heatmap.")
        return None, None

    donor_ids = donor_meta.index
    keep_cells = metadata["donor_id"].isin(donor_ids).to_numpy()
    sample_positions = positions[keep_cells]
    sample_donors = metadata.loc[keep_cells, "donor_id"].astype(str).to_numpy()
    donor_order = donor_ids.astype(str).to_list()
    codes = pd.Categorical(sample_donors, categories=donor_order).codes
    aggregation = sparse.csr_matrix(
        (np.ones(len(codes), dtype=np.int8), (codes, np.arange(len(codes)))),
        shape=(len(donor_order), len(codes)),
    )
    counts = adata.layers[counts_layer][sample_positions]
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(np.asarray(counts))
    pseudobulk = aggregation @ counts
    library_sizes = np.asarray(pseudobulk.sum(axis=1)).ravel()
    if np.any(library_sizes <= 0):
        print("At least one donor pseudobulk has zero counts; cannot normalize heatmap.")
        return None, None
    gene_indices = [gene_lookup[gene.casefold()] for gene in selected_genes]
    selected_counts = pseudobulk[:, gene_indices].toarray().astype(float)
    log_cpm = np.log2(selected_counts *
                      (1_000_000 / library_sizes[:, None]) + 1)
    means = log_cpm.mean(axis=0, keepdims=True)
    standard_deviations = log_cpm.std(axis=0, ddof=0, keepdims=True)
    standard_deviations[standard_deviations == 0] = 1
    scaled = ((log_cpm - means) / standard_deviations).T

    plot_metadata = donor_meta.loc[donor_ids, ["ethnicity", "cmv"]].copy()
    plot_metadata["_ethnicity_order"] = plot_metadata["ethnicity"].map(
        {"White": 0, "Hispanic or Latin": 1}
    )
    plot_metadata["_cmv_order"] = plot_metadata["cmv"].map(
        {"negative": 0, "positive": 1}
    )
    plot_metadata = plot_metadata.sort_values(
        ["_ethnicity_order", "_cmv_order"], kind="stable"
    )
    order = plot_metadata.index.astype(str).to_list()
    donor_index = {donor: index for index, donor in enumerate(donor_order)}
    scaled = scaled[:, [donor_index[donor] for donor in order]]
    plot_metadata = plot_metadata.loc[order]

    fig = plt.figure(
        figsize=(max(8, 0.32 * len(order) + 3),
                 max(5.5, 0.28 * len(selected_genes) + 3)),
    )
    grid = fig.add_gridspec(
        2, 1,
        height_ratios=[1.5, max(2, len(selected_genes))],
        hspace=0.12,
    )
    annotation_ax = fig.add_subplot(grid[0])
    heatmap_ax = fig.add_subplot(grid[1])
    ethnicity_colors = {
        "White": publication_palette["White"],
        "Hispanic or Latin": publication_palette["Hispanic/Latino"],
    }
    cmv_colors = {
        "negative": antibody_status_palette["Negative"],
        "positive": antibody_status_palette["Positive"],
    }
    for y, (label, column, palette) in enumerate([
        ("Ethnicity", "ethnicity", ethnicity_colors),
        ("CMV", "cmv", cmv_colors),
    ]):
        annotation_ax.scatter(
            np.arange(len(order)), np.full(len(order), 1 - y),
            c=plot_metadata[column].map(palette).to_list(),
            marker="s", s=30, linewidth=0,
        )
    annotation_ax.set_yticks([1, 0], ["Ethnicity", "CMV"])
    annotation_ax.set_xlim(-0.5, len(order) - 0.5)
    annotation_ax.set_ylim(-0.5, 1.5)
    annotation_ax.set_xticks([])
    annotation_ax.tick_params(axis="y", length=0, labelsize=8)
    for spine in annotation_ax.spines.values():
        spine.set_visible(False)

    image = heatmap_ax.imshow(
        scaled, aspect="auto", interpolation="nearest",
        cmap="RdBu_r", vmin=-2, vmax=2,
    )
    heatmap_ax.set_yticks(np.arange(len(selected_genes)),
                          selected_genes, fontsize=8)
    heatmap_ax.set_xticks([])
    heatmap_ax.set_xlabel("Donor pseudobulks, ordered by ethnicity and CMV")
    model_title = {
        "sex_cmv_adjusted": "Sex + CMV adjusted",
    }.get(model, model.replace("_", " ").title())
    fig.suptitle(
        f"{tissue} · {cell_type} · {gene_set.replace('HALLMARK_', '').replace('_', ' ').title()}\n"
        f"{model_title} · n = {len(order)} donors",
        y=0.985,
        fontsize=10,
    )
    cbar = fig.colorbar(image, ax=heatmap_ax, fraction=0.025, pad=0.02)
    cbar.set_label("Within-gene z-score of log2(CPM + 1)", fontsize=8)
    annotation_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=color,
               markeredgecolor="none", label=label, markersize=7)
        for label, color in [
            ("White", ethnicity_colors["White"]),
            ("Hispanic or Latin", ethnicity_colors["Hispanic or Latin"]),
            ("CMV negative", cmv_colors["negative"]),
            ("CMV positive", cmv_colors["positive"]),
        ]
    ]
    fig.legend(
        handles=annotation_handles, loc="upper center",
        bbox_to_anchor=(0.5, 0.90), ncol=4, frameon=False, fontsize=8,
    )
    fig.subplots_adjust(left=0.20, right=0.92, top=0.79, bottom=0.10)
    plt.show()
    return fig, (annotation_ax, heatmap_ax)


def plot_pathway_leave_one_donor_out(analysis):
    """
    Plot the results of a leave-one-donor-out analysis for a given pathway.

    Parameters
    ----------
    analysis : dict
        A dictionary containing the results of the leave-one-donor-out analysis. It should have two
        keys: "results" and "donor_scores". The "results" key should map to a DataFrame containing
        the results of the analysis, and the "donor_scores" key should map to a DataFrame containing the donor-level pathway scores.

    Raises
    ------
    ValueError
        If the required keys are missing in the analysis dictionary or if the DataFrames are empty.
    """
    results = analysis.get("results", pd.DataFrame())
    donor_scores = analysis.get("donor_scores", pd.DataFrame())
    if results.empty or donor_scores.empty:
        print("No pathway leave-one-donor-out results are available to plot.")
        return None

    findings = results[["tissue", "cell_type", "pathway"]].drop_duplicates()
    max_rows = max(
        int(results.loc[
            results["tissue"].eq(row.tissue)
            & results["cell_type"].eq(row.cell_type)
            & results["pathway"].eq(row.pathway)
        ].shape[0])
        for row in findings.itertuples(index=False)
    )
    fig_height = max(4.2, 0.28 * max_rows + 1.8) * len(findings)
    fig, axes = plt.subplots(
        len(findings),
        2,
        figsize=(12, fig_height),
        squeeze=False,
        gridspec_kw={"width_ratios": [0.9, 1.5],
                     "hspace": 0.48, "wspace": 0.28},
    )
    ethnicity_groups = ("White", "Hispanic or Latin")
    ethnicity_labels = ("White", "Hispanic/Latin")
    cmv_colors = {
        "Negative": antibody_status_palette["Negative"],
        "Positive": antibody_status_palette["Positive"],
        "Not available": antibody_status_palette["Not tested"],
    }
    rng = np.random.default_rng(42)

    for index, finding in enumerate(findings.itertuples(index=False)):
        mask = (
            donor_scores["tissue"].eq(finding.tissue)
            & donor_scores["cell_type"].eq(finding.cell_type)
            & donor_scores["pathway_name"].eq(finding.pathway)
        )
        scores = donor_scores.loc[mask].copy()
        fit_rows = results.loc[
            results["tissue"].eq(finding.tissue)
            & results["cell_type"].eq(finding.cell_type)
            & results["pathway"].eq(finding.pathway)
        ].reset_index(drop=True)
        score_ax, effect_ax = axes[index]

        x_positions = []
        tick_labels = []
        values_by_ethnicity = []
        for x, (ethnicity, label) in enumerate(
            zip(ethnicity_groups, ethnicity_labels)
        ):
            group = scores.loc[scores["ethnicity"].eq(ethnicity)]
            x_positions.append(x)
            tick_labels.append(f"{label}\n(n={group['donor_id'].nunique()})")
            values_by_ethnicity.append(
                group["pathway_score"].astype(float).to_numpy())

        boxplot = score_ax.boxplot(
            values_by_ethnicity,
            positions=x_positions,
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#263238", "linewidth": 1.4},
            whiskerprops={"color": "#53636e", "linewidth": 1},
            capprops={"color": "#53636e", "linewidth": 1},
            boxprops={"edgecolor": "#53636e", "linewidth": 1},
        )
        ethnicity_box_colors = [
            publication_palette["White"],
            publication_palette["Hispanic/Latino"],
        ]
        for box, color in zip(boxplot["boxes"], ethnicity_box_colors):
            box.set_facecolor(color)
            box.set_edgecolor(color)
            box.set_alpha(0.35)

        for x, ethnicity in enumerate(ethnicity_groups):
            group = scores.loc[scores["ethnicity"].eq(ethnicity)]
            for cmv_status, color in cmv_colors.items():
                points = group.loc[group["cmv_status"].eq(cmv_status)]
                if points.empty:
                    continue
                jitter = rng.uniform(-0.075, 0.075, size=len(points))
                score_ax.scatter(
                    x + jitter,
                    points["pathway_score"].astype(float),
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    s=48,
                    zorder=3,
                )
        score_ax.set_xticks(x_positions, tick_labels)
        score_ax.set_ylabel("Donor pathway score")
        pathway_label = (
            finding.pathway.replace("HALLMARK_", "").replace("_", " ").title()
        )
        score_ax.set_title(
            f"{finding.tissue} · {finding.cell_type} · {pathway_label}\n"
            "Individual donor scores"
        )
        score_ax.grid(axis="y", alpha=0.2)

        full_row = fit_rows.loc[fit_rows["omission_label"].eq("Full cohort")]
        q_value = (
            float(full_row["full_data_q_value"].iloc[0])
            if not full_row.empty
            and pd.notna(full_row["full_data_q_value"].iloc[0])
            else np.nan
        )
        all_scores = np.concatenate([
            values for values in values_by_ethnicity if len(values)
        ])
        score_min = float(np.min(all_scores))
        score_max = float(np.max(all_scores))
        score_span = max(score_max - score_min, abs(score_max) * 0.08, 0.1)
        bracket_y = score_max + 0.12 * score_span
        bracket_height = 0.045 * score_span
        score_ax.plot(
            [0, 0, 1, 1],
            [
                bracket_y - bracket_height, bracket_y,
                bracket_y, bracket_y - bracket_height,
            ],
            color="#263238",
            linewidth=1.2,
            clip_on=False,
        )
        significance_label = (
            f"* (q={q_value:.3g})"
            if pd.notna(q_value) and q_value < 0.05
            else f"ns (q={q_value:.3g})"
            if pd.notna(q_value)
            else "q unavailable"
        )
        score_ax.text(
            0.5,
            bracket_y + 0.035 * score_span,
            significance_label,
            ha="center",
            va="bottom",
            fontsize=8,
        )
        current_bottom, _ = score_ax.get_ylim()
        score_ax.set_ylim(
            current_bottom,
            bracket_y + 0.26 * score_span,
        )
        fit_rows["_full"] = fit_rows["omission_label"].eq("Full cohort")
        fit_rows = fit_rows.iloc[::-1].reset_index(drop=True)
        y_positions = np.arange(len(fit_rows))
        for y, (_, row) in zip(y_positions, fit_rows.iterrows()):
            full_fit = bool(row["_full"])
            color = "#263238" if full_fit else "#77838c"
            effect_ax.errorbar(
                row["effect_hispanic_vs_white"],
                y,
                xerr=[[
                    row["effect_hispanic_vs_white"] - row["ci_lower"]
                ], [
                    row["ci_upper"] - row["effect_hispanic_vs_white"]
                ]],
                fmt="D" if full_fit else "o",
                color=color,
                ecolor=color,
                markersize=5 if full_fit else 4,
                capsize=2,
                linewidth=1,
                zorder=3,
            )
        effect_ax.set_yticks(
            y_positions, fit_rows["omission_label"].tolist(), fontsize=7
        )
        effect_ax.axvline(0, color="black", linestyle="--", linewidth=1)
        effect_ax.set_xlabel("Hispanic/Latin − White score difference")
        effect_ax.set_title(
            "Leave-one-donor-out estimates"
            + (f" (full-data q={q_value:.3g})" if pd.notna(q_value) else "")
        )
        effect_ax.grid(axis="x", alpha=0.2)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", color=color,
               label=f"CMV {status}")
        for status, color in cmv_colors.items()
    ] + [
        Line2D([0], [0], marker="D", linestyle="", color="#263238",
               label="Full cohort"),
        Line2D([0], [0], marker="o", linestyle="", color="#77838c",
               label="Leave one donor out"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(
        "Pathway-score distributions and donor influence",
        y=0.995,
        fontsize=12,
    )
    fig.subplots_adjust(
        left=0.13, right=0.98, top=0.91, bottom=0.09,
        hspace=0.58, wspace=0.28,
    )
    plt.show()
    return fig, axes


def plot_pathway_score_distributions(pathway_scores, findings, adata_obs):
    """
    Plot distributions of pathway scores by ethnicity and CMV status for selected tissue/cell-type/pathway combinations.

    Parameters
    ----------
    pathway_scores : pd.DataFrame
        DataFrame containing pathway scores with columns for donor_id, tissue, ethnicity, MMoCHi_annotation, and pathway score columns.
    findings : pd.DataFrame
        DataFrame containing selected pathway findings with columns for tissue, cell_type, and pathway.
    adata_obs : pd.DataFrame
        DataFrame containing AnnData observations with columns for donor_id, tissue, and cmv status.

    Raises
    ------
    ValueError
        If required columns are missing in `pathway_scores`, `findings`, or `adata_obs`, or if there are inconsistencies in CMV labels for donor-tissue samples.
    """
    required_scores = {
        "donor_id", "tissue", "ethnicity", "MMoCHi_annotation",
    }
    missing = sorted(required_scores.difference(pathway_scores.columns))
    if missing:
        raise ValueError(f"Pathway scores are missing columns: {missing}")
    required_findings = {"tissue", "cell_type", "pathway"}
    missing = sorted(required_findings.difference(findings.columns))
    if missing:
        raise ValueError(f"Pathway findings are missing columns: {missing}")
    if findings.empty:
        print("No retained pathway findings are available to plot.")
        return None, None
    if not {"donor_id", "tissue", "cmv"}.issubset(adata_obs.columns):
        raise ValueError("AnnData obs must include donor_id, tissue, and cmv.")

    cmv = adata_obs[["donor_id", "tissue", "cmv"]].dropna(
        subset=["donor_id", "tissue"]
    ).copy()
    cmv["donor_id"] = cmv["donor_id"].astype(str)
    cmv["tissue"] = cmv["tissue"].astype("string").str.strip()
    cmv["cmv_status"] = (
        cmv["cmv"].astype("string").str.strip().str.casefold().map({
            "negative": "Negative", "neg": "Negative", "cmv-": "Negative",
            "positive": "Positive", "pos": "Positive", "cmv+": "Positive",
        })
    )
    cmv_conflicts = cmv.dropna(subset=["cmv_status"]).groupby(
        ["donor_id", "tissue"], observed=True
    )["cmv_status"].nunique()
    if cmv_conflicts.gt(1).any():
        raise ValueError("A donor-tissue sample has inconsistent CMV labels.")
    cmv = cmv.drop_duplicates(["donor_id", "tissue"])[
        ["donor_id", "tissue", "cmv_status"]
    ]

    data = pathway_scores.merge(
        cmv, on=["donor_id", "tissue"], how="left", validate="many_to_one"
    )
    data["cmv_status"] = data["cmv_status"].fillna("Not available")
    ethnicity_groups = ("White", "Hispanic or Latin")
    ethnicity_colors = (
        publication_palette["White"], publication_palette["Hispanic/Latino"]
    )
    cmv_colors = {
        "Negative": antibody_status_palette["Negative"],
        "Positive": antibody_status_palette["Positive"],
        "Not available": antibody_status_palette["Not tested"],
    }

    findings = findings.drop_duplicates(["tissue", "cell_type", "pathway"])
    n_panels = len(findings)
    fig, axes = plt.subplots(
        n_panels, 1, figsize=(7.5, max(3.8, 3.25 * n_panels)), squeeze=False
    )
    for ax, finding in zip(axes[:, 0], findings.itertuples(index=False)):
        panel = data.loc[
            data["tissue"].astype("string").str.strip().str.casefold().eq(
                str(finding.tissue).strip().casefold()
            )
            & data["MMoCHi_annotation"].astype("string").str.strip().str.casefold().eq(
                str(finding.cell_type).strip().casefold()
            )
        ].copy()
        if finding.pathway not in panel:
            raise ValueError(
                f"Pathway score column {finding.pathway!r} is missing."
            )
        panel = panel.dropna(subset=[finding.pathway, "ethnicity"])
        values_by_ethnicity = [
            panel.loc[panel["ethnicity"].eq(group), finding.pathway]
            .astype(float).to_numpy()
            for group in ethnicity_groups
        ]
        positions = [0, 1]
        boxplot = ax.boxplot(
            values_by_ethnicity,
            positions=positions,
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#263238", "linewidth": 1.4},
            whiskerprops={"color": "#53636e", "linewidth": 1},
            capprops={"color": "#53636e", "linewidth": 1},
            boxprops={"edgecolor": "#53636e", "linewidth": 1},
        )
        for box, color in zip(boxplot["boxes"], ethnicity_colors):
            box.set_facecolor(color)
            box.set_edgecolor(color)
            box.set_alpha(0.35)

        rng = np.random.default_rng(42)
        for x, ethnicity in enumerate(ethnicity_groups):
            group = panel.loc[panel["ethnicity"].eq(ethnicity)]
            for cmv_status, color in cmv_colors.items():
                points = group.loc[group["cmv_status"].eq(cmv_status)]
                if points.empty:
                    continue
                jitter = rng.uniform(-0.075, 0.075, size=len(points))
                ax.scatter(
                    x + jitter,
                    points[finding.pathway].astype(float),
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    s=48,
                    zorder=3,
                )

        tick_labels = [
            f"{label}\n(n={panel.loc[panel['ethnicity'].eq(group), 'donor_id'].nunique()})"
            for group, label in zip(ethnicity_groups, ("White", "Hispanic/Latin"))
        ]
        ax.set_xticks(positions, tick_labels)
        ax.set_ylabel("Donor pathway score")
        pathway_label = (
            str(finding.pathway).replace(
                "HALLMARK_", "").replace("_", " ").title()
        )
        ax.set_title(
            f"{finding.tissue} · {finding.cell_type} · {pathway_label}\n"
            "Individual donor scores"
        )
        ax.grid(axis="y", alpha=0.2)

        q_value = getattr(finding, "cmv_adjusted_q_value", np.nan)
        if pd.isna(q_value):
            q_value = getattr(finding, "q_value", np.nan)
        all_values = panel[finding.pathway].astype(float).to_numpy()
        if len(all_values):
            score_min, score_max = float(
                all_values.min()), float(all_values.max())
            score_span = max(score_max - score_min, abs(score_max) * 0.08, 0.1)
            bracket_y = score_max + 0.12 * score_span
            bracket_height = 0.045 * score_span
            ax.plot(
                [0, 0, 1, 1],
                [bracket_y - bracket_height, bracket_y, bracket_y,
                 bracket_y - bracket_height],
                color="#263238", linewidth=1.1, clip_on=False,
            )
            label = (
                f"* (CMV-adjusted q={q_value:.3g})"
                if pd.notna(q_value) and q_value < 0.05
                else f"ns (CMV-adjusted q={q_value:.3g})"
                if pd.notna(q_value)
                else "q unavailable"
            )
            ax.text(
                0.5, bracket_y + 0.035 * score_span, label,
                ha="center", va="bottom", fontsize=8,
            )
            bottom, _ = ax.get_ylim()
            ax.set_ylim(bottom, bracket_y + 0.26 * score_span)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", color=color,
               label=f"CMV {status}")
        for status, color in cmv_colors.items()
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=8,
    )
    fig.suptitle("Donor pathway scores by ethnicity", y=0.995, fontsize=12)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    plt.show()
    return fig, axes
