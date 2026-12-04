"""Donor-matched association analysis between flow and scRNA-seq data."""

from __future__ import annotations

import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.formula.api as smf

from src.shared.palettes import publication_palette


ETHNICITY_ALIASES = {
    "hispanic/latino": "Hispanic or Latin",
    "hispanic or latino": "Hispanic or Latin",
    "hispanic or latin": "Hispanic or Latin",
    "white": "White",
    "black or african american": "African American",
}
ETHNICITY_COLORS = {
    "White": publication_palette["White"],
    "Hispanic or Latin": publication_palette["Hispanic/Latino"],
    "Black or African American": publication_palette["Black or African American"],
    "Asian": publication_palette["Asian"],
    "African American": publication_palette["Black or African American"],
}
OTHER_COLOR = "#8C8C8C"


def _canonical_donor(value):
    """
    Normalize whitespace, case, and zero padding in letter-prefixed IDs.

    Examples:
        "D001" -> "d1"
        "d 0002" -> "d2"
        "D003" -> "d3"
    """
    if pd.isna(value):
        return pd.NA
    donor_id = re.sub(r"\s+", "", str(value)).casefold()
    match = re.fullmatch(r"([a-z]+)0+(\d+)", donor_id)
    if match:
        return f"{match.group(1)}{int(match.group(2))}"
    return donor_id


def _canonical_ethnicity(value):
    """
    Normalize case and whitespace in self-reported ethnicity labels.

    Examples:
        "Hispanic/Latino" -> "Hispanic or Latin"
        "hispanic or latin" -> "Hispanic or Latin"
    """
    if pd.isna(value):
        return pd.NA
    label = str(value).strip()
    return ETHNICITY_ALIASES.get(label.casefold(), label)


def _resolve_column(frame, requested, alternatives, label):
    """
    Resolve a column name from a requested name and alternatives.
    Raises ValueError if none of the requested or alternative names are present.
    """
    if requested in frame.columns:
        return requested
    for candidate in alternatives:
        if candidate in frame.columns:
            return candidate
    raise ValueError(
        f"Could not find {label} column; tried {requested!r} and {alternatives}.")


def _check_consistent_metadata(frame, keys, columns, source):
    """
    Check that metadata columns are consistent within donor-tissue samples.
    Raises ValueError if any donor-tissue sample has conflicting values.
    """
    for column in columns:
        if column not in frame:
            continue
        inconsistent = frame.groupby(keys, dropna=False)[
            column].nunique(dropna=True).gt(1)
        if inconsistent.any():
            raise ValueError(
                f"{source} has conflicting {column!r} values within a donor-tissue sample."
            )


def _bh_adjust(p_values):
    """
    Benjamini-Hochberg FDR adjustment for multiple hypothesis testing.
    """
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return adjusted
    p = values[valid]
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    restored = np.empty_like(ranked)
    restored[order] = np.minimum(ranked, 1.0)
    adjusted[valid] = restored
    return adjusted


def analyze_flow_scrna_concordance(
    flow_df,
    adata,
    flow_subset_map,
    tissue_map,
    *,
    donor_column="Donor",
    flow_tissue_column="Tissue",
    flow_ethnicity_column="Ethnicity",
    flow_sex_column="Sex",
    flow_age_column="Age",
    flow_bmi_column="BMI",
    flow_cmv_column="Ab CMV:",
    scrna_donor_column="donor_id",
    scrna_tissue_column="tissue",
    scrna_cell_type_column="MMoCHi_annotation",
    scrna_ethnicity_column="self_reported_ethnicity",
    scrna_sex_column="sex",
    scrna_age_column="donor_age",
    scrna_bmi_column="donor_BMI_at_collection",
    scrna_cmv_column="cmv",
    min_cells_per_sample=100,
    min_pairs_per_tissue=5,
    min_donors_for_mixed_model=20,
):
    """
    Analyze concordance between flow cytometry subset frequencies and scRNA-seq cell-type proportions.
    Returns a dictionary with the following keys:
        - "overlap": DataFrame of donor-tissue overlap counts between flow and scRNA
        - "paired_data": DataFrame of matched donor-tissue observations with flow and scRNA measurements
        - "correlations": DataFrame of Spearman correlations by flow subset, cell type, and tissue
        - "mixed_models": DataFrame of mixed model results for each flow subset
        - "status": DataFrame of status messages for each flow subset analysis
        - "metadata_discrepancies": DataFrame of metadata discrepancies between flow and scRNA
    """
    if not isinstance(flow_df, pd.DataFrame):
        raise TypeError("flow_df must be a pandas DataFrame.")
    if not hasattr(adata, "obs"):
        raise TypeError("adata must expose cell metadata through .obs.")
    if not flow_subset_map or not tissue_map:
        raise ValueError(
            "Provide explicit flow_subset_map and tissue_map mappings.")

    flow = flow_df.copy()
    flow_donor = _resolve_column(flow, donor_column, [], "flow donor ID")
    flow_tissue = _resolve_column(flow, flow_tissue_column, [], "flow tissue")
    flow = flow.rename(
        columns={flow_donor: "_donor_raw", flow_tissue: "_tissue_raw"})
    flow["_donor"] = flow["_donor_raw"].map(_canonical_donor)
    tissue_lookup = {str(key).strip().casefold()
                         : value for key, value in tissue_map.items()}
    flow["_tissue"] = (
        flow["_tissue_raw"].astype(
            "string").str.strip().str.casefold().map(tissue_lookup)
    )
    flow = flow.dropna(subset=["_donor", "_tissue"])

    flow_metadata_columns = {
        "ethnicity": flow_ethnicity_column,
        "sex": flow_sex_column,
        "age": flow_age_column,
        "bmi": flow_bmi_column,
        "cmv": flow_cmv_column,
    }
    for normalized, original in flow_metadata_columns.items():
        if original in flow:
            flow[normalized] = flow[original]
    if "ethnicity" in flow:
        flow["ethnicity"] = flow["ethnicity"].map(_canonical_ethnicity)
    if "sex" in flow:
        flow["sex"] = flow["sex"].astype(
            "string").str.strip().str.casefold().str.title()
    if "cmv" in flow:
        flow["cmv"] = flow["cmv"].astype("string").str.strip().str.title()
        flow["cmv"] = flow["cmv"].replace(
            {"Pos": "Positive", "Neg": "Negative"})
    _check_consistent_metadata(
        flow, ["_donor", "_tissue"], list(flow_metadata_columns), "Flow data"
    )
    flow_metadata_aggregation = {
        key: (lambda values: values.dropna(
        ).iloc[0] if values.notna().any() else np.nan)
        for key in flow_metadata_columns if key in flow
    }
    if flow_metadata_aggregation:
        flow_metadata = (
            flow.groupby(
                ["_donor", "_tissue"], dropna=False, observed=True
            )
            .agg(flow_metadata_aggregation)
            .reset_index()
        )
    else:
        flow_metadata = flow[["_donor", "_tissue"]].drop_duplicates()

    flow_measurements = []
    for flow_subset, cell_type in flow_subset_map.items():
        if flow_subset not in flow:
            continue
        values = pd.to_numeric(flow[flow_subset], errors="coerce")
        part = flow[["_donor", "_tissue"]].copy()
        part["flow_subset"] = str(flow_subset)
        part["cell_type"] = str(cell_type)
        part["flow_frequency"] = values
        flow_measurements.append(part.dropna(subset=["flow_frequency"]))
    if not flow_measurements:
        missing = [column for column in flow_subset_map if column not in flow]
        raise ValueError(
            f"None of the configured flow subset columns are present: {missing}")
    flow_long = pd.concat(flow_measurements, ignore_index=True)
    flow_long = (
        flow_long.groupby(
            ["_donor", "_tissue", "flow_subset", "cell_type"], as_index=False)
        ["flow_frequency"].mean()
    )
    flow_long = flow_long.merge(
        flow_metadata, on=["_donor", "_tissue"], how="left")

    required_obs = [scrna_donor_column,
                    scrna_tissue_column, scrna_cell_type_column]
    missing_obs = [
        column for column in required_obs if column not in adata.obs]
    if missing_obs:
        raise ValueError(
            f"AnnData is missing required .obs columns: {missing_obs}")
    obs_columns = list(dict.fromkeys(required_obs + [
        scrna_ethnicity_column, scrna_sex_column, scrna_age_column,
        scrna_bmi_column, scrna_cmv_column,
    ]))
    obs_columns = [column for column in obs_columns if column in adata.obs]
    cells = adata.obs[obs_columns].copy()
    cells = cells.dropna(subset=required_obs)
    cells["_donor"] = cells[scrna_donor_column].map(_canonical_donor)
    cells["_tissue"] = cells[scrna_tissue_column].astype("string").str.strip()
    cells["cell_type"] = cells[scrna_cell_type_column].astype(
        "string").str.strip()

    metadata_rename = {
        scrna_ethnicity_column: "ethnicity",
        scrna_sex_column: "sex",
        scrna_age_column: "age",
        scrna_bmi_column: "bmi",
        scrna_cmv_column: "cmv",
    }
    for original, normalized in metadata_rename.items():
        if original in cells:
            cells[normalized] = cells[original]
    if "ethnicity" in cells:
        cells["ethnicity"] = cells["ethnicity"].map(_canonical_ethnicity)
    if "sex" in cells:
        cells["sex"] = cells["sex"].astype(
            "string").str.strip().str.casefold().str.title()
    if "cmv" in cells:
        cells["cmv"] = cells["cmv"].astype("string").str.strip().str.title()
        cells["cmv"] = cells["cmv"].replace(
            {"Pos": "Positive", "Neg": "Negative"})
    _check_consistent_metadata(
        cells, ["_donor", "_tissue"], list(
            metadata_rename.values()), "scRNA data"
    )

    metadata_aggregations = {
        key: (lambda values: values.dropna(
        ).iloc[0] if values.notna().any() else np.nan)
        for key in metadata_rename.values() if key in cells
    }
    sc_counts = (
        cells.groupby(["_donor", "_tissue", "cell_type"], observed=True)
        .size().rename("n_cells").reset_index()
    )
    sc_totals = sc_counts.groupby(["_donor", "_tissue"], as_index=False)[
        "n_cells"].sum()
    target_cell_types = sorted(set(map(str, flow_subset_map.values())))
    sample_index = sc_totals.set_index(["_donor", "_tissue"]).index
    target_counts = (
        sc_counts.set_index(["_donor", "_tissue", "cell_type"])["n_cells"]
        .reindex(pd.MultiIndex.from_tuples(
            [(donor, tissue, cell_type)
             for (donor, tissue) in sample_index for cell_type in target_cell_types],
            names=["_donor", "_tissue", "cell_type"],
        ), fill_value=0)
        .rename("n_cells")
        .reset_index()
    )
    if metadata_aggregations:
        sc_metadata = (
            cells.groupby(
                ["_donor", "_tissue"], dropna=False, observed=True
            )
            .agg(metadata_aggregations)
            .reset_index()
        )
    else:
        sc_metadata = cells[["_donor", "_tissue"]].drop_duplicates()
    sc_proportions = target_counts.merge(
        sc_totals, on=["_donor", "_tissue"], suffixes=("_target", "_total")
    )
    sc_proportions = sc_proportions.loc[
        sc_proportions["n_cells_total"].ge(min_cells_per_sample)
    ].copy()
    sc_proportions["scrna_proportion"] = (
        sc_proportions["n_cells_target"] / sc_proportions["n_cells_total"]
    )
    sc_proportions = sc_proportions.merge(
        sc_metadata, on=["_donor", "_tissue"], how="left")

    paired = flow_long.merge(
        sc_proportions,
        on=["_donor", "_tissue", "cell_type"],
        how="inner",
        suffixes=("_flow", "_scrna"),
    )
    metadata_discrepancies = []
    paired_metadata = paired.drop_duplicates(["_donor", "_tissue"])
    for column in ["ethnicity", "sex", "cmv", "age", "bmi"]:
        flow_column, scrna_column = f"{column}_flow", f"{column}_scrna"
        if flow_column not in paired_metadata or scrna_column not in paired_metadata:
            continue
        left, right = paired_metadata[flow_column], paired_metadata[scrna_column]
        if column in {"age", "bmi"}:
            left = pd.to_numeric(left, errors="coerce")
            right = pd.to_numeric(right, errors="coerce")
            equal = np.isclose(left, right, rtol=0.01,
                               atol=0.1, equal_nan=False)
        else:
            equal = left.astype("string").str.casefold().eq(
                right.astype("string").str.casefold()
            )
        comparable = left.notna() & right.notna()
        metadata_discrepancies.append({
            "metadata": column,
            "n_compared_donor_tissue_rows": int(comparable.sum()),
            "n_disagreements": int((~equal[comparable]).sum()),
        })
    # Prefer scRNA metadata when available and fill gaps from flow metadata.
    for column in ["ethnicity", "sex", "age", "bmi", "cmv"]:
        flow_column, scrna_column = f"{column}_flow", f"{column}_scrna"
        if flow_column in paired and scrna_column in paired:
            paired[column] = paired[scrna_column].where(
                paired[scrna_column].notna(), paired[flow_column])
            paired = paired.drop(columns=[flow_column, scrna_column])
        elif scrna_column in paired:
            paired = paired.rename(columns={scrna_column: column})
        elif flow_column in paired:
            paired = paired.rename(columns={flow_column: column})
    paired = paired.rename(columns={"_donor": "donor_id", "_tissue": "tissue"})

    flow_pairs = flow_long.groupby(["_tissue", "cell_type"], observed=True)[
        "_donor"].nunique()
    scrna_pairs = sc_proportions.groupby(["_tissue", "cell_type"], observed=True)[
        "_donor"].nunique()
    overlap = pd.DataFrame(
        {"flow_donors": flow_pairs, "scrna_donors": scrna_pairs}).fillna(0).astype(int)
    paired_counts = paired.groupby(["tissue", "cell_type"], observed=True)[
        "donor_id"].nunique()
    overlap["matched_donors"] = paired_counts.fillna(0).astype(int)
    overlap = overlap.reset_index().rename(columns={"_tissue": "tissue"})
    overlap = overlap.sort_values(
        ["cell_type", "tissue"]).reset_index(drop=True)

    correlations = []
    for (subset, cell_type, tissue), group in paired.groupby(
        ["flow_subset", "cell_type", "tissue"], observed=True
    ):
        n = group["donor_id"].nunique()
        if n < min_pairs_per_tissue:
            continue
        rho, p_value = spearmanr(
            group["flow_frequency"], group["scrna_proportion"])
        correlations.append({
            "flow_subset": subset, "cell_type": cell_type, "tissue": tissue,
            "n_matched_donors": n, "spearman_rho": rho, "p_value": p_value,
        })
    correlation_results = pd.DataFrame(correlations)
    if not correlation_results.empty:
        correlation_results["q_value"] = _bh_adjust(
            correlation_results["p_value"])

    model_rows, status_rows = [], []
    for subset, group in paired.groupby("flow_subset", observed=True):
        model_data = group.copy()
        model_data = model_data.dropna(
            subset=["donor_id", "flow_frequency", "scrna_proportion"])
        n_donors = model_data["donor_id"].nunique()
        n_rows = len(model_data)
        if n_donors < min_donors_for_mixed_model:
            status_rows.append({
                "flow_subset": subset,
                "status": f"Skipped: {n_donors} matched donors; requires {min_donors_for_mixed_model}",
                "n_matched_donors": n_donors, "n_donor_tissue_rows": n_rows,
            })
            continue
        sd = model_data["flow_frequency"].std(ddof=0)
        if not np.isfinite(sd) or sd == 0:
            status_rows.append({
                "flow_subset": subset, "status": "Skipped: flow frequency has no variation",
                "n_matched_donors": n_donors, "n_donor_tissue_rows": n_rows,
            })
            continue
        model_data["flow_frequency_z"] = (
            model_data["flow_frequency"] - model_data["flow_frequency"].mean()
        ) / sd
        terms = ["flow_frequency_z"]
        for column in ["sex", "ethnicity", "cmv"]:
            if column in model_data and model_data[column].nunique(dropna=True) > 1:
                model_data[column] = model_data[column].astype("category")
                terms.append(f"C({column})")
        for column in ["age", "bmi"]:
            if column in model_data:
                model_data[column] = pd.to_numeric(
                    model_data[column], errors="coerce")
                if model_data[column].notna().nunique() > 1:
                    terms.append(column)
        if model_data["tissue"].nunique() > 1:
            model_data["tissue"] = model_data["tissue"].astype("category")
            terms.append("C(tissue)")
        formula = "scrna_proportion ~ " + " + ".join(terms)
        model_columns = ["scrna_proportion", "flow_frequency_z", "donor_id"] + [
            c for c in ["sex", "ethnicity", "cmv", "age", "bmi", "tissue"] if c in terms or f"C({c})" in terms
        ]
        model_data = model_data.dropna(subset=model_columns)
        n_donors_after_covariates = model_data["donor_id"].nunique()
        if n_donors_after_covariates < min_donors_for_mixed_model:
            status_rows.append({
                "flow_subset": subset,
                "status": (
                    "Skipped after removing missing covariates: "
                    f"{n_donors_after_covariates} matched donors; requires "
                    f"{min_donors_for_mixed_model}"
                ),
                "n_matched_donors": n_donors_after_covariates,
                "n_donor_tissue_rows": len(model_data),
            })
            continue
        try:
            fitted = smf.mixedlm(formula, data=model_data, groups=model_data["donor_id"]).fit(
                reml=False, method="lbfgs", disp=False
            )
            coefficient = float(fitted.params["flow_frequency_z"])
            standard_error = float(fitted.bse["flow_frequency_z"])
            p_value = float(fitted.pvalues["flow_frequency_z"])
            model_rows.append({
                "flow_subset": subset,
                "cell_type": group["cell_type"].iloc[0],
                "effect_per_flow_sd": coefficient,
                "standard_error": standard_error,
                "ci_lower": coefficient - 1.96 * standard_error,
                "ci_upper": coefficient + 1.96 * standard_error,
                "p_value": p_value,
                "n_matched_donors": model_data["donor_id"].nunique(),
                "n_donor_tissue_rows": len(model_data),
                "formula": formula,
            })
            status_rows.append({
                "flow_subset": subset, "status": "Fit donor-random-intercept mixed model",
                "n_matched_donors": model_data["donor_id"].nunique(),
                "n_donor_tissue_rows": len(model_data),
            })
        # statsmodels convergence/data errors are reported per outcome.
        except Exception as error:
            status_rows.append({
                "flow_subset": subset, "status": f"Model failed: {type(error).__name__}: {error}",
                "n_matched_donors": model_data["donor_id"].nunique(),
                "n_donor_tissue_rows": len(model_data),
            })
    mixed_models = pd.DataFrame(model_rows)
    if not mixed_models.empty:
        mixed_models["q_value"] = _bh_adjust(mixed_models["p_value"])

    return {
        "overlap": overlap,
        "paired_data": paired,
        "correlations": correlation_results,
        "mixed_models": mixed_models,
        "status": pd.DataFrame(status_rows),
        "metadata_discrepancies": pd.DataFrame(metadata_discrepancies),
    }


def plot_flow_scrna_concordance(analysis, flow_subset=None, max_columns=3):
    """
    Plot matched donor flow frequency against scRNA proportion by tissue.

    Parameters:
        analysis: dict
            The output of analyze_flow_scrna_concordance().
        flow_subset: str or None
            If specified, only plot this flow subset; otherwise, plot all subsets.
        max_columns: int
            Maximum number of columns in the facet grid. 

    Returns:
        list of matplotlib.figure.Figure
            A list of figures, one per flow subset.
    """
    paired = analysis.get("paired_data", pd.DataFrame()).copy()
    if paired.empty:
        print("No matched donor-tissue observations are available to plot.")
        return None
    subsets = [flow_subset] if flow_subset else sorted(
        paired["flow_subset"].unique())
    figures = []
    for subset in subsets:
        data = paired.loc[paired["flow_subset"].eq(subset)].copy()
        if data.empty:
            continue
        tissues = sorted(data["tissue"].unique())
        columns = min(max_columns, len(tissues))
        rows = math.ceil(len(tissues) / columns)
        fig, axes = plt.subplots(
            rows, columns, figsize=(5.0 * columns, 4.0 * rows), squeeze=False
        )
        for ax, tissue in zip(axes.flat, tissues):
            tissue_data = data.loc[data["tissue"].eq(tissue)]
            for ethnicity, group in tissue_data.groupby("ethnicity", dropna=False, observed=True):
                color = ETHNICITY_COLORS.get(str(ethnicity), OTHER_COLOR)
                ax.scatter(
                    group["flow_frequency"], group["scrna_proportion"],
                    color=color, alpha=0.85, edgecolor="white", linewidth=0.4,
                    label=str(ethnicity) if pd.notna(ethnicity) else "Unknown",
                )
            statistic = analysis.get("correlations", pd.DataFrame())
            stat = statistic.loc[
                statistic["flow_subset"].eq(
                    subset) & statistic["tissue"].eq(tissue)
            ] if not statistic.empty else pd.DataFrame()
            title = f"{tissue} (n={tissue_data['donor_id'].nunique()})"
            if not stat.empty:
                title += f"\nSpearman ρ={stat.iloc[0]['spearman_rho']:.2f}, q={stat.iloc[0]['q_value']:.3g}"
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Flow subset frequency (input scale)")
            ax.set_ylabel("scRNA cell-type proportion")
            ax.grid(axis="both", alpha=0.2)
        for ax in axes.flat[len(tissues):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, title="Ethnicity", loc="upper center",
                       bbox_to_anchor=(0.5, 1.0), ncol=min(len(labels), 5), frameon=False)
        fig.suptitle(f"Matched flow and scRNA measurements: {subset}", y=1.06)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        figures.append(fig)
    return figures
