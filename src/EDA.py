import pandas as pd

def basic_eda(df):

    print("\nTotal Employees:", len(df))

    # Attrition distribution
    attrition_rate = df["Attrition"].value_counts(normalize=True) * 100
    print("\nAttrition Percentage:")
    print(attrition_rate)

    # Attrition by department
    print("\nAttrition by Department:")
    print(pd.crosstab(df["Department"], df["Attrition"], normalize="index") * 100)

    # Attrition by overtime
    print("\nAttrition by Overtime:")
    print(pd.crosstab(df["OverTime"], df["Attrition"], normalize="index") * 100)

    # Attrition by job role
    print("\nAttrition by Job Role:")
    print(pd.crosstab(df["JobRole"], df["Attrition"], normalize="index") * 100)