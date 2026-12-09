import inspect
import time
import tracemalloc
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


def load_and_clean_data(filepath):
    df_raw = pd.read_csv(filepath, encoding="latin1")
    print("1. STRUCTURA INITIALA A SETULUI DE DATE")
    print(f"Dimensiune bruta: {df_raw.shape[0]} randuri x {df_raw.shape[1]} coloane")
    print(f"Valori in coloana Element: {df_raw['Element'].value_counts().to_dict()}")

    df_food = df_raw[df_raw["Element"] == "Food"].copy()
    year_cols = [f"Y{y}" for y in range(2000, 2014)]

    missing_before = df_food[year_cols].isna().sum().sum()
    print(f"Randuri dupa filtrare Food: {df_food.shape[0]}")
    print(f"Valori lipsa (NaN) in intervalul 2000-2013: {missing_before}")

    df_food["Mean_Consumption_2000_2013"] = df_food[year_cols].mean(axis=1, skipna=True)
    df_food["Mean_Consumption_2000_2013"] = df_food["Mean_Consumption_2000_2013"].fillna(0.0)

    df_clean = (
        df_food.groupby(["Area", "Item"], as_index=False)["Mean_Consumption_2000_2013"]
        .sum()
    )

    print(f"Numar tari unice: {df_clean['Area'].nunique()}")
    print(f"Numar categorii alimentare unice: {df_clean['Item'].nunique()}")
    print("\nStatistici descriptive consum mediu anual (1000 tone):")
    print(df_clean["Mean_Consumption_2000_2013"].describe().round(2))

    return df_clean


def plot_descriptive_stats(df_clean):
    top_items = (
        df_clean.groupby("Item")["Mean_Consumption_2000_2013"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    plt.figure(figsize=(11, 6))
    sns.barplot(
        data=top_items,
        x="Mean_Consumption_2000_2013",
        y="Item",
        palette="viridis",
    )
    plt.title("Top 15 Categorii Alimentare dupa Consumul Global Mediu (2000-2013)")
    plt.xlabel("Consum mediu anual cumulat (1000 tone)")
    plt.ylabel("Categorie alimentara")
    plt.tight_layout()
    plt.savefig("fig1_top_alimente.png", dpi=300)
    plt.close()
    print("\nGrafic salvat: fig1_top_alimente.png")


def build_transaction_matrix(df_clean, quantile_threshold=0.65):
    pivot_df = df_clean.pivot(
        index="Area", columns="Item", values="Mean_Consumption_2000_2013"
    ).fillna(0.0)

    row_totals = pivot_df.sum(axis=1)
    pivot_df = pivot_df[row_totals > 0]
    share_df = pivot_df.div(pivot_df.sum(axis=1), axis=0)

    col_thresholds = share_df.quantile(quantile_threshold, axis=0)
    basket_df = share_df.gt(col_thresholds, axis=1)

    valid_cols = basket_df.sum(axis=0) > 0
    basket_df = basket_df.loc[:, valid_cols]

    avg_items = basket_df.sum(axis=1).mean()
    density = basket_df.values.mean() * 100

    print("\n2. MATRICEA TRANZACTIONALA (COSURI PE TARI)")
    print(f"Dimensiune matrice binara: {basket_df.shape[0]} tari x {basket_df.shape[1]} alimente")
    print(f"Medie alimente dominante per tara: {avg_items:.2f}")
    print(f"Densitate matrice (valori True): {density:.2f}%")

    return basket_df


def measure_algorithm(algo_func, basket_df, min_support, repeats=5):
    tracemalloc.start()
    itemsets = algo_func(basket_df, min_support=min_support, use_colnames=True)
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    start_time = time.perf_counter()
    for _ in range(repeats):
        algo_func(basket_df, min_support=min_support, use_colnames=True)
    elapsed_ms = ((time.perf_counter() - start_time) / repeats) * 1000.0

    return itemsets, elapsed_ms, peak_mem / 1024.0


def benchmark_algorithms(basket_df, support_levels):
    print("\n3. BENCHMARK COMPARATIV: FP-GROWTH VS APRIORI")
    results = []

    for sup in support_levels:
        fp_items, fp_time, fp_mem = measure_algorithm(fpgrowth, basket_df, sup)
        ap_items, ap_time, ap_mem = measure_algorithm(apriori, basket_df, sup)

        speedup = ap_time / fp_time if fp_time > 0 else 0.0
        identical = len(fp_items) == len(ap_items)

        results.append(
            {
                "min_support": sup,
                "itemsets_count": len(fp_items),
                "identical_output": identical,
                "apriori_time_ms": round(ap_time, 3),
                "fpgrowth_time_ms": round(fp_time, 3),
                "speedup_factor": round(speedup, 2),
                "apriori_mem_kb": round(ap_mem, 2),
                "fpgrowth_mem_kb": round(fp_mem, 2),
            }
        )

    bench_df = pd.DataFrame(results)
    print(bench_df.to_string(index=False))
    bench_df.to_csv("benchmark_fpgrowth_vs_apriori.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        bench_df["min_support"],
        bench_df["apriori_time_ms"],
        marker="o",
        linewidth=2,
        label="Apriori",
    )
    axes[0].plot(
        bench_df["min_support"],
        bench_df["fpgrowth_time_ms"],
        marker="s",
        linewidth=2,
        label="FP-Growth",
    )
    axes[0].invert_xaxis()
    axes[0].set_title("Timp de Executie vs. Prag Minim de Suport")
    axes[0].set_xlabel("min_support (descrescator)")
    axes[0].set_ylabel("Timp mediu de executie (ms)")
    axes[0].legend()

    axes[1].plot(
        bench_df["min_support"],
        bench_df["apriori_mem_kb"],
        marker="o",
        linewidth=2,
        label="Apriori",
    )
    axes[1].plot(
        bench_df["min_support"],
        bench_df["fpgrowth_mem_kb"],
        marker="s",
        linewidth=2,
        label="FP-Growth",
    )
    axes[1].invert_xaxis()
    axes[1].set_title("Memorie RAM de Varf vs. Prag Minim de Suport")
    axes[1].set_xlabel("min_support (descrescator)")
    axes[1].set_ylabel("Memorie maxima alocata (KB)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("fig2_comparatie_algoritmi.png", dpi=300)
    plt.close()
    print("\nGrafic salvat: fig2_comparatie_algoritmi.png")

    return bench_df


def generate_rules_compat(frequent_itemsets, num_transactions, min_confidence):
    sig = inspect.signature(association_rules)
    if "num_itemsets" in sig.parameters:
        return association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
            num_itemsets=num_transactions,
        )
    return association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )


def extract_and_plot_rules(basket_df, min_support=0.25, min_confidence=0.75, min_lift=1.2):
    frequent_itemsets = fpgrowth(basket_df, min_support=min_support, use_colnames=True)
    rules = generate_rules_compat(frequent_itemsets, len(basket_df), min_confidence)
    rules = rules[rules["lift"] >= min_lift].copy()

    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(list(x))))
    rules = rules.sort_values(by=["lift", "confidence"], ascending=False)

    print("\n4. REGULI DE ASOCIERE IDENTIFICATE (FP-GROWTH)")
    print(f"Total reguli filtrate (support>={min_support}, confidence>={min_confidence}, lift>={min_lift}): {len(rules)}")

    cols_to_show = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    print("\nTop 15 reguli sortate dupa Lift:")
    print(rules[cols_to_show].head(15).round(3).to_string(index=False))

    rules[cols_to_show + ["leverage", "conviction"]].to_csv(
        "reguli_asociere_fao.csv", index=False
    )
    print("\nFisier salvat: reguli_asociere_fao.csv")

    if len(rules) > 0:
        plt.figure(figsize=(9, 6))
        scatter = plt.scatter(
            rules["support"],
            rules["confidence"],
            c=rules["lift"],
            cmap="plasma",
            alpha=0.8,
            edgecolors="k",
            s=70,
        )
        cbar = plt.colorbar(scatter)
        cbar.set_label("Lift")
        plt.title("Distributia Regulilor de Asociere (Support vs. Confidence vs. Lift)")
        plt.xlabel("Support")
        plt.ylabel("Confidence")
        plt.tight_layout()
        plt.savefig("fig3_reguli_asociere.png", dpi=300)
        plt.close()
        print("Grafic salvat: fig3_reguli_asociere.png")

    return rules


def main():
    filepath = "FAO.csv"
    df_clean = load_and_clean_data(filepath)
    plot_descriptive_stats(df_clean)

    basket_df = build_transaction_matrix(df_clean, quantile_threshold=0.50)

    support_levels = [0.35, 0.30, 0.25, 0.20, 0.15, 0.10]
    benchmark_algorithms(basket_df, support_levels)

    extract_and_plot_rules(
        basket_df,
        min_support=0.20,
        min_confidence=0.75,
        min_lift=1.2,
    )


if __name__ == "__main__":
    main()