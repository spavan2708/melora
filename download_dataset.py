import kagglehub

from src.config import KAGGLE_DATASET_ID

print("Starting HAM10000 download...")

path = kagglehub.dataset_download(
    KAGGLE_DATASET_ID
)

print("\nDownload completed!")
print("Dataset location:", path)
