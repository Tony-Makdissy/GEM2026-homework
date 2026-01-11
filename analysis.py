import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

# ============================================================
# Load data
# ============================================================

base_name = "Homework/Metaphases-2025"

aph_nonsi   = pd.read_csv(base_name + "-Aph-NONsi.csv")
aph_siatr   = pd.read_csv(base_name + "-Aph-siATR.csv")
ctrl_nonsi  = pd.read_csv(base_name + "-Ctrl-NONsi.csv")
ctrl_siatr  = pd.read_csv(base_name + "-Ctrl-siATR.csv")

# ============================================================
# Helper functions
# ============================================================

def pooled_global_breaks(df):
    broken = df["Nombre métaphases cassées"].sum()
    total = df["nombre métaphases analysées"].sum()
    intact = total - broken
    return broken, intact

def pooled_fra3b_breaks(df):
    fra3b = df["Nombre métaphases cassées FRA3B"].sum()
    total = df["Nombre métaphases cassées"].sum()
    non_fra3b = total - fra3b
    return fra3b, non_fra3b

def chi2_text_report(table, chi2, p, dof, expected, title):
    expected_df = pd.DataFrame(
        expected,
        index=table.index,
        columns=table.columns
    )

    combined = pd.DataFrame(
        index=table.index,
        columns=pd.MultiIndex.from_product(
            [table.columns, ["Observed", "Expected"]]
        )
    )

    for col in table.columns:
        combined[(col, "Observed")] = table[col]
        combined[(col, "Expected")] = expected_df[col].round(2)

    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)
    print("\nObserved vs Expected counts:\n")
    print(combined)

    print("\nChi-squared test summary:")
    print(f"  Chi² statistic        = {chi2:.3f}")
    print(f"  Degrees of freedom    = {dof}")
    print(f"  p-value               = {p:.3e}")

    if p < 0.05:
        print("\nInterpretation:")
        print("  The observed distribution differs significantly from the expected")
        print("  distribution under the null hypothesis of equal proportions.")
    else:
        print("\nInterpretation:")
        print("  No statistically significant difference was detected.")

    print("=" * 90)

# ============================================================
# Global chromosome breakage analysis
# ============================================================

global_breaks = pd.DataFrame(
    [
        pooled_global_breaks(ctrl_nonsi),
        pooled_global_breaks(ctrl_siatr),
        pooled_global_breaks(aph_nonsi),
        pooled_global_breaks(aph_siatr),
    ],
    columns=["Broken", "Intact"],
    index=["Ctrl + NONsi", "Ctrl + siATR", "Aph + NONsi", "Aph + siATR"]
)

chi2, p, dof, expected = chi2_contingency(global_breaks)

chi2_text_report(
    table=global_breaks,
    chi2=chi2,
    p=p,
    dof=dof,
    expected=expected,
    title="GLOBAL CHROMOSOME BREAKAGE (Broken vs Intact Metaphases)"
)

# ============================================================
# FRA3B specificity analysis
# ============================================================

fra3b_table = pd.DataFrame(
    [
        pooled_fra3b_breaks(ctrl_nonsi),
        pooled_fra3b_breaks(ctrl_siatr),
        pooled_fra3b_breaks(aph_nonsi),
        pooled_fra3b_breaks(aph_siatr),
    ],
    columns=["FRA3B", "Non-FRA3B"],
    index=["Ctrl + NONsi", "Ctrl + siATR", "Aph + NONsi", "Aph + siATR"]
)

chi2, p, dof, expected = chi2_contingency(fra3b_table)

chi2_text_report(
    table=fra3b_table,
    chi2=chi2,
    p=p,
    dof=dof,
    expected=expected,
    title="FRA3B SPECIFICITY (FRA3B vs Non-FRA3B Breaks)"
)
