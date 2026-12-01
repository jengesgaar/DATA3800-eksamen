
import pandas as pd

def overview(df, name):
    """
    Showcases dimensions of pandas dataset, as well as column names,
    duplicate rows and missing values

    Parameters:
        df (pandas DataFrame):
            -Dataset in pandas form
    """
    rows, cols = df.shape
    print(f"\n\n\n\n=========== {name} ===========")
    print("Dataset dimensions and missing data")
    print(f"Rows:   {rows}")
    print(f"Columns:   {cols}\n")
    print("Column Names:  ")
    print(df.columns.tolist())


    print(f"\nDuplicate rows:   {df.duplicated().sum()}")
    print(f"Empty cells:      {df.isna().sum().sum()}")

    missing = df.isna().sum()
    missing = missing[missing > 0]

    if not missing.empty:
        print("Empty cells per column:")
        print(missing.to_string())


def standardized_metrics(df, columns, group_by=None):
    """
    standardizes columns using z-values
    Group by is for metrics that needs to be grouped.

    z = (column value - column mean) / column std

    Parameters:
        df (Pandas DataFrame):
            - Pandas dataset

        columns (array String):
            - List of the names of the columns that should get standardized
              values
   

        group_by (String)
            - Standard value : None
            - Whether the mean and std should be grouped by a column.
              None means no, a name of a column would mean group by
              that column.  
    """

    for c in columns:
        if group_by is None:
            mean = df[c].mean()
            std = df[c].std()

        else:
            mean = df.groupby(group_by)[c].transform("mean")
            std = df.groupby(group_by)[c].transform("std")
        df[c + "_z"] = (df[c] - mean) / std

    return df