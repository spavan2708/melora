
from src.data import resolve_dataset_dir

DATASET_PATH = resolve_dataset_dir()

print("===== DATASET INSPECTION =====")

# Check whether the directory exists
if not DATASET_PATH.exists():
    print("Dataset directory not found!")
    exit()

# Display top-level contents
print("\nTop-level contents:")

for item in DATASET_PATH.iterdir():
    if item.is_dir():
        print(f"[DIR]  {item.name}")
    else:
        print(f"[FILE] {item.name}")

# Find CSV files
print("\nMetadata CSV files:")

for csv_file in DATASET_PATH.rglob("*.csv"):
    print(csv_file)

# Count images
image_extensions = {".jpg", ".jpeg", ".png"}

image_count = sum(
    1 for file in DATASET_PATH.rglob("*")
    if file.suffix.lower() in image_extensions
)

print("\nTotal images found:", image_count)

print("\nInspection complete!")
