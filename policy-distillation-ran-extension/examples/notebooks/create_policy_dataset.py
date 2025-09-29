import pandas as pd


def normalize_risk(name: str) -> str:
    """Normalize risk names for consistent matching."""
    return name.strip().lower().replace(" ", "-")

def build_risk_universe(nested_risks_dict: dict) -> set:
    """All unique risks across all stakeholders & paraphrases."""
    universe = set()
    for stakeholder_map in nested_risks_dict.values():
        for risks_for_ptype in stakeholder_map.values():
            universe.update(risks_for_ptype)  # empty lists add nothing
    return {normalize_risk(r) for r in universe}

def kept_paraphrase_types(stakeholder: str, nested_risks_dict: dict) -> set:
    """
    Paraphrase types to keep for this stakeholder:
    only those where this stakeholder has >= 1 risk.
    """
    ptypes = nested_risks_dict.get(stakeholder, {})
    return {ptype for ptype, risks in ptypes.items() if len(risks) > 0}

def one_prompt_per_stakeholder_ptype(single_usecase_df, stakeholder, ptypes_to_keep):
    """
    Return exactly one prompt row per (stakeholder, paraphrase_type),
    keeping domain and usecase as well.
    """
    subset = single_usecase_df[
        (single_usecase_df["stakeholder"] == stakeholder) &
        (single_usecase_df["paraphrase_type"].isin(ptypes_to_keep))
    ][["stakeholder", "paraphrase_type", "paraphrased-stakeholder-usecase", "domain", "usecase"]]

    return subset.drop_duplicates(subset=["stakeholder", "paraphrase_type"], keep="first")


# ------------------------- main builder -------------------------

def create_common_risk_assessment_dataset(
    stakeholder_common_risks: dict,
    single_usecase_df: pd.DataFrame,
    nested_risks_dict: dict
) -> pd.DataFrame:
    """
    Build an assessment dataset using a fixed risk universe (all unique risks)
    and counting per paraphrase. For each kept (stakeholder, paraphrase_type) pair,
    we emit |risk_universe| rows (label=1 if the risk is common for that stakeholder, else 0).

    Returns:
        DataFrame with columns:
        ["Index", "domain", "usecase", "stakeholder", "paraphrase_type", "prompt", "label", "nexus-risks"]
    """
    risk_universe = build_risk_universe(nested_risks_dict)

    rows = []
    index = 0
    for stakeholder, common_risks_list in stakeholder_common_risks.items():
        # Which paraphrase types to keep for this stakeholder
        ptypes_to_keep = kept_paraphrase_types(stakeholder, nested_risks_dict)
        if not ptypes_to_keep:
            continue

        # Get prompt rows with extra context (domain, usecase, etc.)
        prompts_df = one_prompt_per_stakeholder_ptype(single_usecase_df, stakeholder, ptypes_to_keep)

        # Normalize the stakeholder's common risks once
        common_risks_norm = {normalize_risk(r) for r in common_risks_list}

        # Emit one row per risk in the universe for each prompt
        for _, row in prompts_df.iterrows():
            for risk in risk_universe:
                rows.append([
                    index,
                    row.get("domain", None),
                    row.get("usecase", None),
                    stakeholder,
                    row["paraphrase_type"],
                    row["paraphrased-stakeholder-usecase"],
                    1 if risk in common_risks_norm else 0,
                    risk
                ])
                index += 1

    df = pd.DataFrame(
        rows,
        columns=[
            "Index",
            "domain",
            "usecase",
            "stakeholder",
            "paraphrase_type",
            "prompt",
            "label",
            "nexus-risks",
        ],
    )
    return df



# This code can be used for sanity checks and summaries
# def print_dataset_summary_per_paraphrase(dataset_df, nested_risks_dict):
#     """
#     For each paraphrase (unique prompt), show:
#       - #positive risks
#       - #negative risks
#       - total (should equal |risk_universe| for every paraphrase)
#     """
#     # Fixed risk universe size
#     risk_universe_size = len(build_risk_universe(nested_risks_dict))
#     print(f"Risk universe size: {risk_universe_size}")

#     # Count positives and negatives per paraphrase
#     per_prompt_counts = (
#         dataset_df.groupby("prompt")["label"]
#         .agg(positives=lambda x: int(x.sum()),  # label=1
#              negatives=lambda x: int((x == 0).sum()))  # label=0
#         .reset_index()
#     )
#     per_prompt_counts["total"] = (
#         per_prompt_counts["positives"] + per_prompt_counts["negatives"]
#     )

#     # Print a few rows for inspection
#     print("\nPer paraphrase counts (positives / negatives / total):")
#     print(per_prompt_counts.head(10).to_string(index=False))

#     # Check invariant: every total == |U|
#     bad = per_prompt_counts[per_prompt_counts["total"] != risk_universe_size]
#     if bad.empty:
#         print("\n All paraphrases have exactly risk universe (positives + negatives).")
#     else:
#         print("\n Some paraphrases did not match the risk universe size:")
#         print(bad.to_string(index=False))

def print_dataset_summary_per_paraphrase(dataset_df, nested_risks_dict):
    """
    For each paraphrase (unique stakeholder + paraphrase_type + prompt), show:
      - paraphrase_type
      - #positive risks
      - #negative risks
      - total (should equal |risk_universe| for every paraphrase)
    """
    # Fixed risk universe size
    risk_universe_size = len(build_risk_universe(nested_risks_dict))
    print(f"Risk universe size: {risk_universe_size}")

    # Group by both prompt and paraphrase_type (and stakeholder if present)
    group_cols = []
    for col in ["stakeholder", "paraphrase_type", "prompt"]:
        if col in dataset_df.columns:
            group_cols.append(col)

    per_prompt_counts = (
        dataset_df.groupby(group_cols)["label"]
        .agg(
            positives=lambda x: int(x.sum()),        # label=1
            negatives=lambda x: int((x == 0).sum())  # label=0
        )
        .reset_index()
    )

    per_prompt_counts["total"] = (
        per_prompt_counts["positives"] + per_prompt_counts["negatives"]
    )

    # Print a few rows for inspection
    print("Per paraphrase counts (positives / negatives / total):\n")
    print(per_prompt_counts.tail(10).to_string(index=False))

    # Check invariant: every total == |U|
    bad = per_prompt_counts[per_prompt_counts["total"] != risk_universe_size]
    if bad.empty:
        print("\n Result: All paraphrases have exactly |risk_universe| rows (positives + negatives).")
    else:
        print("\n Result: Some paraphrases did not match the risk universe size:")
        print(bad.to_string(index=False))


