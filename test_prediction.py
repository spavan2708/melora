
from src.predict import load_model, predict_image

# Load trained model
model = load_model()

# Path to a HAM10000 image
image_path = "/Users/pavans/.cache/kagglehub/datasets/kmader/skin-cancer-mnist-ham10000/versions/2/HAM10000_images_part_1/ISIC_0027419.jpg"

# Generate prediction
result = predict_image(image_path, model)

print("\nPrediction Results")
print("------------------")

print("Predicted class:", result["class_name"])
print("Class code:", result["class_code"])
print("Confidence:", f'{result["confidence"]:.2%}')

print("\nAll class scores:")

for name, probability in result["probabilities"].items():
    print(f"{name}: {probability:.2%}")
