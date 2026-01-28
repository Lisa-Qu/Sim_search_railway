---
title: Fruit Image Similarity Search
emoji: 🍎
colorFrom: red
colorTo: yellow
sdk: docker
pinned: false
---

# Fruit Image Similarity Search API

Upload a fruit image and get the top 10 most similar images from our database of ~5,000 fruit images.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/search` | Upload image, get top 10 similar fruits |
| GET | `/health` | Health check |
| GET | `/docs` | Swagger UI documentation |

## Example Usage

```bash
curl -X POST "https://your-space.hf.space/search" \
  -F "file=@your_fruit_image.jpg"
```

## Response Format

```json
{
  "query_filename": "apple.jpg",
  "results": [
    {"rank": 1, "filename": "250_100.jpg", "label": "Apple Red", "score": 0.9810},
    {"rank": 2, "filename": "251_100.jpg", "label": "Apple Red", "score": 0.9788}
  ]
}
```
