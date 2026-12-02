from matplotlib import pyplot as plt
import pandas as pd

def plot_feature_importance(model, feature_names, title):
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = abs(model[-1].coef_)

    pairs = sorted(zip(values, feature_names), reverse=True)
    importances = [v for v, _ in pairs]
    names = [n for _,n in pairs]
    xs = range(len(names))

    plt.figure()
    plt.bar(xs, importances)
    plt.xticks(xs, names, rotation=90)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"results/models/{title}.png", dpi=200)
    plt.close()


def plot_prediction_actual(y_true, y_pred, title):
    lo = min(min(y_true), min(y_pred))
    hi = max(max(y_true), max(y_pred))

    plt.figure()
    plt.scatter(y_true, y_pred)
    plt.plot([lo, hi], [lo, hi], "k--", label="perfect prediction")
    plt.axis("equal")
    plt.xlabel("Actual yield (kg/daa)")
    plt.ylabel("Predicted yield (kg/daa)")
    plt.title(title)
    plt.legend()
    plt.savefig(f"results/models/{title}.png", dpi=200)
    plt.close()


def dry_day_summary(df):
    col = df["dry_pct_6_7"]
    print(f"\nAverage amount of dry days in june and july:   {col.mean()}\n")