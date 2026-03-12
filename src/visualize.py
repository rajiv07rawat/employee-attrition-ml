import seaborn as sns
import matplotlib.pyplot as plt

def plot_attrition(df):

    plt.figure(figsize=(6,4))
    sns.countplot(x="Attrition", data=df)
    plt.title("Attrition Distribution")
    plt.show()

    plt.figure(figsize=(6,4))
    sns.countplot(x="OverTime", hue="Attrition", data=df)
    plt.title("Attrition vs Overtime")
    plt.show()

    plt.figure(figsize=(10,5))
    sns.countplot(x="JobRole", hue="Attrition", data=df)
    plt.xticks(rotation=45)
    plt.title("Attrition by Job Role")
    plt.show()