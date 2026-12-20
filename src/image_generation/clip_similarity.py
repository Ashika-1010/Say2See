import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import torch.nn.functional as F

# Load pretrained CLIP
model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(model_name)
model = CLIPModel.from_pretrained(model_name)

model.eval()

# Load image
image = Image.open("outputs/dog.jpg").convert("RGB")

# Candidate descriptions
# captions = [
#     "A dog playing in a park.",
#     "A cat sitting on a sofa.",
#     "A red car parked on a road.",
#     "A person walking in a garden."
# ]

# captions = [
#     "A dog playing in a park.",
#     "A dog sleeping on a couch.",
#     "A dog running on a beach.",
#     "A dog sitting on green grass.",
#     "A puppy playing with a ball."
# ]

# captions = [
#     "A dog standing on a beach.",
#     "A dog running on a beach.",
#     "A dog swimming in the sea.",
#     "A dog sitting beside the ocean.",
#     "A dog standing on a mountain."
# ]

captions = [
    "A photo of a dog.",
    "A photo of a cat.",
    "A photo of a horse.",
    "A photo of a cow.",
    "A photo of a bird."
]

# Prepare inputs
inputs = processor(
    text=captions,
    images=image,
    return_tensors="pt",
    padding=True
)

# Calculate similarity
with torch.no_grad():
    outputs = model(**inputs)

# Extract embeddings
image_embeddings = outputs.image_embeds
text_embeddings = outputs.text_embeds

print("Image embedding shape:", image_embeddings.shape)
print("Text embedding shape:", text_embeddings.shape)

# Calculate cosine similarity
similarities = F.cosine_similarity(
    image_embeddings,
    text_embeddings
)

print("\nCosine Similarity Scores:")

for caption, score in zip(captions, similarities):
    print(f"{caption}: {score.item():.4f}")

scores = outputs.logits_per_image.softmax(dim=1)[0]

# Display results
for caption, score in zip(captions, scores):
    print(f"{caption}: {score.item():.4f}")

# Find the highest-scoring category
best_index = scores.argmax().item()

print("\nZero-shot Classification:")
print("Predicted class:", captions[best_index])
print("Confidence score:", scores[best_index].item())