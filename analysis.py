"""
Analysis of the relationship between crop yield and rainfall in Norway in the period 2001 to 2024.

This includes descriptive statistics, data quality assessment and visualizations using bar charts and line charts.

Input:  datasets/merged.csv
Output: datasets/analysis_results/
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_FILE = Path("datasets/merged.csv")
OUTPUT_DIR = Path("datasets/analysis_results")

START_YEAR = 2001
END_YEAR = 2024

CROPS = ["Hvete", "Bygg", "Havre", "Rug og rughvete"]
RAINFALL_LABELS = {
    "downpour_10_3_z": "Oct-Mar",
    "downpour_4_5_z": "Apr-May",
    "downpour_6_7_z": "Jun-Jul",
    "downpour_former_8_9_z": "Previous Aug-Sep",
    "downpour_latter_8_9_z": "Harvest Aug-Sep",
}
RAINFALL = list(RAINFALL_LABELS)

# Saving and closing figures
def save_figure(ax, filename):
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)

# Data loading - load and validate cleaned crop yield datasets
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"File not found: {DATA_FILE}. Run main.py first."
        )
    
    df = pd.read_csv (
        DATA_FILE, 
        encoding="utf-8-sig",
        dtype={"region_code": str}
    )

    required = [
        "region_code",
        "region_name",
        "year",
        "crop",
        "yield_kg_per_decare",
        "yield_kg_per_decare_z",
    ] + RAINFALL

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")
    
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["yield_kg_per_decare"] = pd.to_numeric(df["yield_kg_per_decare"], errors="coerce")

    for column in RAINFALL + ["yield_kg_per_decare_z"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df[df["year"].between(START_YEAR, END_YEAR) & df["crop"].isin(CROPS)].copy()

    if df.duplicated(["region_code", "year", "crop"]).any():
        raise ValueError("Duplicate region/year/crop rows found.")
    
    return df


# Data quality - reporting missing values and available years by region
def data_quality(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df.isna().sum().rename("missing_values").to_csv(OUTPUT_DIR / "missing_values.csv")

    coverage = (df.groupby(["region_name", "crop"]).agg(
        available_years=("yield_kg_per_decare", "count"),
        first_year=("year", "min"),
        last_year=("year", "max")
    )
            .reset_index()                           
    )
    
    coverage.to_csv(OUTPUT_DIR / "regional_coverage.csv", index=False)

    print("Available yield observations: ", df["yield_kg_per_decare"].notna().sum())
    print("\nObservations by crop: ")
    print(df.groupby("crop")["yield_kg_per_decare"].count().to_string())



# Prepare data - calculating typical yields and deviations
def prepare_data(df):
    

    df = df.dropna(
        subset=["region_code", "year", "crop", "yield_kg_per_decare"]
    ).copy()

    # Check zero or negative yield values before filtering
    invalid_yields = df[df["yield_kg_per_decare"] <= 0]

    print("\nZero or negative yield observations:")
    print(
        invalid_yields[
            ["region_name", "year", "crop", "yield_kg_per_decare"]
        ].to_string(index=False)
    )

    # Exclude zero or negative yields from the analysis
    df = df[df["yield_kg_per_decare"] > 0].copy()

    groups = df.groupby(["region_code", "crop"])


    df["typical_yield"] = groups["yield_kg_per_decare"].transform("mean")
    df["available_years"] = groups["year"].transform("nunique")

    # deviation requires at least two observations
    df["yield_deviation"] = np.where(
        df["available_years"] >= 2,
        100 * (df["yield_kg_per_decare"] / df["typical_yield"] - 1),
        np.nan
    )
    
   # calculate a combined rainfall indicator
    df["rainfall_index"] = df[RAINFALL].mean(axis=1, skipna=False)

    return df


# Compare average yields between crop types
def compare_crops(df):

    # Calculate average yield and number of observations
    summary = (
        df.groupby("crop")
        .agg(
            mean_yield=("yield_kg_per_decare", "mean"),
            observations=("yield_kg_per_decare", "count")
        )
        .reset_index()
    )

    # Save the results to CSV
    summary.to_csv(
        OUTPUT_DIR / "crop_summary.csv",
        index=False
    )

    print("\nAverage yield by crop:")
    print(summary.to_string(index=False))

    # Create a bar chart
    ax = summary.plot.bar(
        x="crop",
        y="mean_yield",
        figsize=(10, 6),
        rot=0,
        legend=False,
        color="steelblue",
        edgecolor="black"
    )

    ax.bar_label(ax.containers[0], fmt="%.1f")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_title(f"Average crop yield ({START_YEAR}-{END_YEAR})")
    ax.set_xlabel("Crop")
    ax.set_ylabel("Yield (kg/decare)")

    save_figure(ax, "average_crop_yields.png")

# Vizualizing crop yield and rainfall over time
def plot_rainfall_yield(df):

    # calculating yearly average crop yields
    yearly_yield = df.groupby(["year","crop"])["yield_kg_per_decare_z"].mean().unstack()

    # calculating yearly average rainfall
    weather = df.drop_duplicates(["region_code", "year"])
    yearly_rainfall = weather.groupby("year")["rainfall_index"].mean()

    fig, ax = plt.subplots(figsize=(12, 6))
    
    # plot crop types
    for crop in CROPS:
        ax.plot(
            yearly_yield.index,
            yearly_yield[crop],
            marker = "o",
            label = crop
        )

    # plot rainfall
    ax.plot(
        yearly_rainfall.index,
        yearly_rainfall,
        color="black",
        linewidth=3,
        linestyle="--",
        label="Rainfall index"
    )
        
    ax.set_title("Rainfall and crop yield over time")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean standardized values")
    ax.axhline(0, color="black", alpha=0.5)
    ax.legend()
    ax.grid(alpha=0.3)
    
    save_figure(ax, "crop_yield_over_time.png")


# Compare crop yields under different rainfall conditions (bar chart)
def compare_rainfall_groups(df):
    
        data = df.dropna(subset=["rainfall_index", "yield_deviation"]).copy()

        if data.empty:
            return

        # define rainfall conditions
        weather = data.drop_duplicates(["region_code", "year"])
        low = weather["rainfall_index"].quantile(1/3)
        high = weather["rainfall_index"].quantile(2/3)

        if not low < high:
            print("Not enough rainfall variation.")
            return
        
        data["rainfall_group"] = pd.cut(
            data["rainfall_index"],
            bins=[-np.inf, low, high, np.inf],
            labels=["Dry", "Normal", "Wet"]
        )
        
        # calculating average yields and deviations
        summary = data.groupby(["rainfall_group", "crop"], observed=True).agg(
            mean_yield=("yield_kg_per_decare", "mean"),
            mean_deviation=("yield_deviation", "mean"),
            observations=("yield_deviation", "count")
        ).reset_index()

        summary.to_csv(OUTPUT_DIR / "rainfall_groups.csv", index=False)

        # creating a grouped bar chart
        chart = summary.pivot(
            index="rainfall_group",
            columns="crop",
            values="mean_deviation"
        ).reindex(index=["Dry", "Normal", "Wet"], columns=CROPS)

        ax = chart.plot.bar(figsize=(10, 6), rot=0)

        ax.set_title(f"Crop yield under different rainfall conditions")
        ax.set_xlabel("Rainfall conditions")
        ax.set_ylabel("Mean yield deviation (%)")
        ax.axhline(0, color="black")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Crop")

        save_figure(ax, "rainfall_groups.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    data_quality(df)
    df = prepare_data(df)
 
    # crop data only
    compare_crops(df)

    # relationship between crop yield and rainfall
    plot_rainfall_yield(df)
    compare_rainfall_groups(df)

    print(f"Loaded {len(df)} rows.")
    print("Analysis completed.")


if __name__ == "__main__":
    main()
