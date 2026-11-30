"""Reusable single-cell embedding visualizations."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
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
