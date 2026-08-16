import kagglehub
from kagglehub import KaggleDatasetAdapter

def load_raw_data(file_path="insider_threat_clean_dataset.csv"):
    """
    Downloads and loads the insider threat dataset from Kaggle
    into a Pandas DataFrame.
    """
    print("Fetching dataset from Kaggle...")
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "ahmeduzaki/insider-threat-dataset-for-corporate-environments",
        file_path,
    )
    print("Dataset successfully loaded!")
    return df

if __name__ == "__main__":
    df = load_raw_data()
    print("\nFirst 5 records:")
    print(df.head())