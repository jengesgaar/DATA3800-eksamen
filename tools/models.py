from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupShuffleSplit, train_test_split, GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import pandas as pd


def find_models(df, predictive, target):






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
    for crop_name, df in df_crop.items():
        print(f"\n{crop_name}")
        y = df[target]
        x = df[predictive]
        years = df["year"]
        x_train, x_test, y_train, y_test = year_split(x, y, years)
        temp_res = {}
        best_model = None
        best_model_RMSE = 1000
        best_model_name = ""
        for name, model in models.items():
            models[name] = model.fit(x_train, y_train)
            temp_res[name] = result_metrics(y_test, models[name].predict(x_test))
            print(f"\t|{name}")

            print(f"\tRMSE:   {temp_res[name]["RMSE"]}")
            print(f"\tMAE:    {temp_res[name]["MAE"]}")
            print(f"\tR2:     {temp_res[name]["R2"]}\n\n")
            if (best_model_RMSE >= temp_res[name]["RMSE"] ):
                best_model = models[name]
                best_model_RMSE = temp_res[name]["RMSE"]
                best_model_name = name

        if (best_model_name != "baseline_model"):
            print(f"best model for {crop_name} is {best_model_name}")
            joblib.dump(best_model, f"models/{crop_name}.joblib")
            print("Model saved")

        else:
            print("No model better than baseline")


        
        results[crop_name] = temp_res
        


def result_metrics(y_true, y_pred):
    return {
        "RMSE": mean_squared_error(y_true, y_pred) **0.5,
        "MAE" : mean_absolute_error(y_true, y_pred),
        "R2"  : r2_score(y_true, y_pred)
    }


def year_split(x, y, years, test_size=0.2, random_state=42):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(x, y, groups=years))
    
    return x.iloc[train_idx], x.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]
