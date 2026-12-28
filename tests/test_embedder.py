from app.models.transformer import QuantizedONNXEmbedder
embedder = QuantizedONNXEmbedder()
vector = embedder.encode("Testing Vigil-Drift on 4GB RAM.")
print("Embedding shape:", vector.shape)