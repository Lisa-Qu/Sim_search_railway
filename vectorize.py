"""
Image to Vector Converter using ResNet50

Converts an image to a 2048-dimensional feature vector using ResNet50
with the final classification layer removed.

Usage:
    python vectorize.py <image_path>

Example:
    python vectorize.py banana_01.jpg
"""

import sys
import torch
import timm
from PIL import Image
from torchvision import transforms


def load_model():
    """Load ResNet50 without the final classification layer."""
    # Load ResNet50 with pretrained weights, num_classes=0 removes the classifier
    model = timm.create_model('resnet50', pretrained=True, num_classes=0)
    model.eval()
    return model


def get_transform():
    """Create image preprocessing transform.

    Steps:
    1. Resize to 224x224 (assumes input is already square)
    2. Convert to tensor
    3. Normalize with ImageNet mean and std
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),    # Resize to 224x224
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet mean
            std=[0.229, 0.224, 0.225]     # ImageNet std
        )
    ])
    return transform


def vectorize_image(image_path: str, model=None, transform=None) -> list:
    """
    Convert an image to a 2048-dimensional feature vector.

    Args:
        image_path: Path to the image file
        model: Optional pre-loaded model (for batch processing)
        transform: Optional pre-loaded transform

    Returns:
        List of 2048 float values
    """
    if model is None:
        model = load_model()
    if transform is None:
        transform = get_transform()

    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension

    # Extract features
    with torch.no_grad():
        features = model(image_tensor)

    # Convert to list of floats
    vector = features.squeeze().tolist()

    return vector


def main():
    if len(sys.argv) != 2:
        print("Usage: python vectorize.py <image_path>")
        print("Example: python vectorize.py banana_01.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    print(f"Loading ResNet50 model...")
    model = load_model()
    transform = get_transform()

    print(f"Processing image: {image_path}")
    vector = vectorize_image(image_path, model, transform)

    print(f"\nVector dimension: {len(vector)}")
    print(f"\nFirst 10 values: {vector[:10]}")
    print(f"\nFull vector:")
    print(vector)


if __name__ == "__main__":
    main()
