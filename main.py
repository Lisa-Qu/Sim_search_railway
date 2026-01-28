"""
FastAPI Image Similarity Search API

Endpoint: POST /search
- Input: Image file (binary upload)
- Output: Top 10 similar images from Qdrant

Usage:
    uvicorn main:app --reload

Environment variables required:
    QDRANT_URL - Your Qdrant Cloud URL
    QDRANT_API_KEY - Your Qdrant API Key
"""

import os
import tempfile
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from qdrant_client import QdrantClient
from vectorize import load_model, get_transform, vectorize_image

# Configuration
COLLECTION_NAME = "fruit_images"

# Initialize FastAPI app
app = FastAPI(
    title="Image Similarity Search API",
    description="Upload an image to find the top 10 most similar images",
    version="1.0.0"
)

# Serve images as static files
IMAGES_DIR = "/app/data/images"
if os.path.exists(IMAGES_DIR):
    app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")

# Load model once at startup
model = None
transform = None
qdrant_client = None


@app.on_event("startup")
def startup():
    """Load model and connect to Qdrant on startup."""
    global model, transform, qdrant_client

    # Load ResNet50 model
    print("Loading ResNet50 model...")
    model = load_model()
    transform = get_transform()
    print("Model loaded!")

    # Connect to Qdrant
    url = os.environ.get('QDRANT_URL')
    api_key = os.environ.get('QDRANT_API_KEY')

    if not url or not api_key:
        raise ValueError(
            "Please set QDRANT_URL and QDRANT_API_KEY environment variables."
        )

    qdrant_client = QdrantClient(url=url, api_key=api_key)
    print("Connected to Qdrant!")


@app.post("/search")
async def search_similar_images(request: Request, file: UploadFile = File(...)):
    """
    Search for similar images.

    - **file**: Image file to search with (jpg, png)

    Returns top 10 most similar images with their labels, similarity scores, and image URLs.
    """
    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image (jpg, png, etc.)"
        )

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Vectorize the uploaded image
        query_vector = vectorize_image(tmp_path, model, transform)

        # Search Qdrant for top 10 similar images
        results = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=10
        )

        # Get base URL for image links
        base_url = str(request.base_url).rstrip("/")

        # Format response
        similar_images = []
        for rank, point in enumerate(results.points, 1):
            filename = point.payload.get("filename")
            category_folder = point.payload.get("category_folder")
            label = point.payload.get("label")

            # Build image URL
            image_url = f"{base_url}/images/{category_folder}/{filename}"

            similar_images.append({
                "rank": rank,
                "filename": filename,
                "label": label,
                "score": round(point.score, 4),
                "image_url": image_url
            })

        return {
            "query_filename": file.filename,
            "results": similar_images
        }

    finally:
        # Clean up temp file
        os.unlink(tmp_path)


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/")
def root():
    """Root endpoint with API info."""
    return {
        "message": "Image Similarity Search API",
        "docs": "/docs",
        "endpoints": {
            "POST /search": "Upload an image to find top 10 similar images",
            "GET /health": "Health check"
        }
    }
