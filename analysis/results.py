from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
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


def plot_confusion_matrix(y_train, y_true, y_pred, title):
    """
    Groups yields into low, normal and high, and plots how often they match.
    The limits come from the training data.
    """
    low, high = np.quantile(y_train, [1/3, 2/3])
    bins = [-np.inf, low, high, np.inf]
    labels = ["Low", "Normal", "High"]

    true_class = pd.cut(y_true, bins, labels=labels)
    pred_class = pd.cut(y_pred, bins, labels=labels)

    cm = confusion_matrix(true_class, pred_class, labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues", colorbar=False)
    plt.title(title)
    plt.xlabel("Predicted yield class")
    plt.ylabel("Actual yield class")
    plt.tight_layout()
    plt.savefig(f"results/models/{title}.png", dpi=200)
    plt.close()

    print(f"\tLimits: low < {low:.0f} kg/daa, high >= {high:.0f} kg/daa")
    print(classification_report(true_class, pred_class, labels=labels, zero_division=0))