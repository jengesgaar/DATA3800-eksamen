import cleaning.weather_variables as weather_variables
import cleaning.cleaning_merge as cleaning_merge
import analysis.correlation as correlation
import analysis.analysis as analysis
import pandas as pd
from tools.dataset import standardized_metrics, overview
import tools.models as models
import argparse
import os
import time


def retreive_args():
    parser = argparse.ArgumentParser(description="Runs the full pipeline")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use the weather data already in datasets/weather/ instead of downloading it from API"

    )
    return parser.parse_args()


def download_weather():
    """
    Warns the user that the weather download is time consuming, and gives
    the user a few seconds to cancel.
    """
    print("="*50)
    print("WARNING:\nThe full pipeline downloads all weather data from the Frost API")
    print("This is time-consuming. 10-60 minutes depending on the computer.\n")
    print("To skip the download and use the weather data already saved, stop the program")
    print("and run it again with:\n")
    print("   uv run python main.py --skip-download")
    print("\n\nThe download starts in 10 seconds")
    print("="*50)
    time.sleep(10)
    weather_variables.main(False)


def main():
    args = retreive_args()

    if args.skip_download:
        if not os.path.exists(weather_variables.path_daily):
            raise FileNotFoundError(
                f"{weather_variables.path_daily} does not yet exist."
                "Run without --skip-download to download the weather data first."
            )
        print("Skipping weather download, using saved data in datasets/weather")
        weather_variables.main(True)
    else:
        download_weather()

    cleaning_merge.clean_crop_data("datasets/aggricultural/04610.csv", 
                                   "datasets/aggricultural/04610_cleaned.csv")

    weather = pd.read_csv("datasets/weather/weather_yearly.csv", dtype={"region_kode":str})
    crop = pd.read_csv("datasets/aggricultural/04610_cleaned.csv", dtype={"region_code":str})

    # Region and year combinations that have at least one crop yield
    region_years = crop.dropna(subset=["yield_kg_per_decare"])[["region_code", "year"]].drop_duplicates()

    # Keep only the weather rows for the regions and year combinations that are active to make sure that standardization is correct
    weather = weather.merge(
        region_years,
        left_on=["region_kode", "harvest_year"],
        right_on=["region_code", "year"],
        how="inner",
    )

    weather = weather.drop(columns=["region_code", "year"])

    # standardize
    metric_columns = [c for c in weather.columns if c not in ["region_kode", "harvest_year"]]
    weather = standardized_metrics(weather, metric_columns)
    crop = standardized_metrics(crop, ["yield_kg_per_decare"], group_by="crop")

    merged = crop.merge(weather, left_on=["region_code", "year"], right_on=["region_kode", "harvest_year"])
    merged.to_csv("datasets/merged.csv", index=False)
    overview(merged, "Merged weather metrics and yield yearly")

    df, survivors = correlation.keep_predictive(merged)

    # Split the dataset, and use the last year as input for future agent. 
    df, last = models.year_split_numeric(df, 1)
    last.to_csv("datasets/agent_input.csv", index=False)

    correlation.run_all(df, survivors)
    analysis.main()

    models.find_models(df, survivors, "yield_kg_per_decare")






main()