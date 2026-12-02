from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupShuffleSplit, train_test_split, GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.base import clone
import joblib
import pandas as pd
import numpy as np

import analysis.results as visualize


def find_models(df, predictive, target):
    """
    Split the datasets into the four types of crop.
    For each crop, it splits the data into train, test and confirm.

    Each model is trained on the train split.
    Then each model is compared on the test splits.
    Finally, once the best model is chosen, it is confirmed by the confirm split.

    A new model is then created, trained on the full data on the best model type, and then 
    saved

    """
    df_crop = {
        "Hvete":df[df["crop"]=="Hvete"],
        "Bygg":df[df["crop"]=="Bygg"],
        "Havre":df[df["crop"]=="Havre"],
        "Rug og rughvete":df[df["crop"]=="Rug og rughvete"]
    }

    models = {
        # Baselne model uses a dummy regressor. The dummy regressor does not use the 
        # x values, and only looks at the mean of the y values to find a predictor.
        "baseline_model": DummyRegressor(),

        # The ridge regression uses scaler and pipeline to make sure each metric is 
        # weighted the same way
        "ridge_model": make_pipeline(StandardScaler(), Ridge(alpha=0.1)),

        "random_forest" : RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)

    }

    results = {}

    print("MODEL RESULTS:\n")
    for crop_name, dff in df_crop.items():
        print(f"\n\n\n\n=========== {crop_name} model results ===========\n")


        # Train on  2/3, test on 1/6, confirm on 1/6
        train, latter = year_split(dff, 0.33)
        test, confirm = year_split(latter, 0.5)

        x_train, y_train = train[predictive], train[target]
        x_test, y_test = test[predictive], test[target]
        x_confirm, y_confirm = confirm[predictive], confirm[target]

        x_total, y_total = dff[predictive], dff[target]

        temp_res = {}
        best_model = None
        best_model_RMSE = float("inf")
        best_model_name = ""
        for name, model in models.items():
            models[name] = model.fit(x_train, y_train)
            temp_res[name] = result_metrics(y_test, models[name].predict(x_test))
            print(f"\n\t|{name}")

            print(f"\tRMSE:   {temp_res[name]["RMSE"]}")
            print(f"\tMAE:    {temp_res[name]["MAE"]}")
            print(f"\tR2:     {temp_res[name]["R2"]}\n")
            if (best_model_RMSE >= temp_res[name]["RMSE"] ):
                best_model = models[name]
                best_model_RMSE = temp_res[name]["RMSE"]
                best_model_name = name

        if (best_model_name != "baseline_model"):
            confirm_res = result_metrics(y_confirm, best_model.predict(x_confirm))
            base_confirm = result_metrics(y_confirm, models["baseline_model"].predict(x_confirm))

            base_improvement = (base_confirm["RMSE"]-confirm_res["RMSE"])/base_confirm["RMSE"]

            print(f"\n\t|{best_model_name} confirm results:")

            print(f"\tRMSE:   {confirm_res["RMSE"]}")
            print(f"\tMAE:    {confirm_res["MAE"]}")
            print(f"\tR2:     {confirm_res["R2"]}\n\n")
            print(f"\n\t|baseline confirm results:")

            print(f"\tRMSE:   {base_confirm["RMSE"]}")
            print(f"\tMAE:    {base_confirm["MAE"]}")
            print(f"\tR2:     {base_confirm["R2"]}\n\n")

            print(f"\tRMSE improvement over baseline:   {base_improvement:+.1%}")
            # Model needs to be at least 5% better than baseline to mitigate luck

            print("\n\t=== Crop model conclusion === ")
            if base_improvement >= 0.05:
                visualize.plot_feature_importance(best_model, x_train.columns, f"Feature Importance - {crop_name} - {best_model_name}")
                visualize.plot_prediction_actual(y_test, best_model.predict(x_test), f"Prediction Vs Actual - {crop_name} - {best_model_name}")
                visualize.plot_confusion_matrix(y_train, y_confirm, best_model.predict(x_confirm), f"Confusion Matrix - {crop_name} - {best_model_name}")

                best_model = clone(best_model).fit(x_total, y_total)
                joblib.dump(best_model, f"models/{crop_name}.joblib")
                print(f"\t{best_model_name} - model saved\n")

            elif base_improvement > -0.05:
                print("\tDifference in models less than 5%, likely due to chance.\n")
            else:
                print("\tModel was worse than baseline\n")
        else:
            print("\n\t=== Crop model conclusion === ")
            print("\tNo model better than baseline\n")


        
        results[crop_name] = temp_res
    
    # Return evaluation results
    return results

        


def result_metrics(y_true, y_pred):
    """
    Calculates metrics by comparing predicted values by true values

    Parameters
        -y_true (array-like)
            -True y values
        
        -y_pred (array-like)
            -Predicted y values

    Returns:
        NOT NAMED (library)
            RMSE : Root mean squared error
            MAE  : Mean absolute error
            R2   : R2 score
    """

    return {
        "RMSE": mean_squared_error(y_true, y_pred) **0.5,
        "MAE" : mean_absolute_error(y_true, y_pred),
        "R2"  : r2_score(y_true, y_pred)
    }


def year_split(df, percentile_split):
    """
    Creates a yearly split in the dataset, removing the rows of the final n years.
    It then returns two datasets, one excluding the n final years, and one of the 
    final n years

    Parameters:
        df (Pandas DataFrame):
            -pandas dataset

        n_test_years (Int):
            -ammount of final years to split

    Returns:    
        NOT NAMED (Pandas DataFrame):
            -df without mask, only has the years that is not in the final n years

        NOT NAMES (Pandas DataFrame):
            -df with the mask, only containing the final n years
    """
    years = np.sort(df["year"].unique())
    n = max(1, round(len(years)*percentile_split))
    mask = df["year"].isin(years[-n:])
    print(f"\tlength of subset in years:   {len(years)}")
    return df[~mask], df[mask]


def year_split_numeric(df, n_years):
    """
    Creates a yearly split in the dataset, removing the rows of the final n years.
    It then returns two datasets, one excluding the n final years, and one of the 
    final n years

    Parameters:
        df (Pandas DataFrame):
            -pandas dataset

        n_test_years (Int):
            -ammount of final years to split

    Returns:    
        NOT NAMED (Pandas DataFrame):
            -df without mask, only has the years that is not in the final n years

        NOT NAMES (Pandas DataFrame):
            -df with the mask, only containing the final n years
    """
    test_years = np.sort(df["year"].unique())[-n_years:]
    mask = df["year"].isin(test_years)
    return df[~mask], df[mask]