from src.data_loader import load_data
from src.EDA import basic_eda
from src.visualize import plot_attrition
from src.train_model import train_models

def main():

    path = "data/attrition.csv"
    df = load_data(path)

    print("Dataset loaded successfully")
    print("Shape:", df.shape)

    basic_eda(df)

    plot_attrition(df)
    train_models(df)

if __name__ == "__main__":
    main()