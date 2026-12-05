import kagglehub

print("Starting HAM10000 download...")

path = kagglehub.dataset_download(
    "kmader/skin-cancer-mnist-ham10000"
)

print("\nDownload completed!")
print("Dataset location:", path)