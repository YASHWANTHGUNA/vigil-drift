import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download


class QuantizedONNXEmbedder:
    def __init__(self, model_id: str = "Xenova/all-MiniLM-L6-v2"):
        self.model_id = model_id
        self.tokenizer = None
        self.onnx_session = None
        self._load_model()

    def _load_model(self):
        print(f"Loading lightweight tokenizer and quantized ONNX model for {self.model_id}...")

        # 1. Load Rust-based tokenizer (extremely low RAM)
        tokenizer_path = hf_hub_download(repo_id=self.model_id, filename="tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

        # 2. Load INT8 Quantized ONNX Model (~22MB)
        onnx_path = hf_hub_download(repo_id=self.model_id, filename="onnx/model_quantized.onnx")

        # Optimize for CPU execution on 2 cores (Ryzen 3)
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        self.onnx_session = ort.InferenceSession(onnx_path, sess_options, providers=['CPUExecutionProvider'])
        print("Model loaded successfully into ONNX runtime.")

    def encode(self, text: str) -> np.ndarray:
        """Tokenizes text and returns an L2-normalized dense embedding vector."""
        # Tokenize
        encoded = self.tokenizer.encode(text)

        # Truncate safely to max 512 tokens and expand to batch size 1: shape (1, seq_len)
        max_len = 512
        input_ids = np.array([encoded.ids[:max_len]], dtype=np.int64)
        attention_mask = np.array([encoded.attention_mask[:max_len]], dtype=np.int64)
        token_type_ids = np.array([encoded.type_ids[:max_len]], dtype=np.int64)

        ort_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids
        }

        # Run ONNX Inference
        ort_outputs = self.onnx_session.run(None, ort_inputs)
        token_embeddings = ort_outputs[0]  # Shape: (1, seq_len, 384)

        # Mean Pooling (respecting attention mask)
        input_mask_expanded = np.expand_dims(attention_mask, -1)
        sum_embeddings = np.sum(token_embeddings * input_mask_expanded, axis=1)
        sum_mask = np.clip(np.sum(input_mask_expanded, axis=1), a_min=1e-9, a_max=None)
        vector = (sum_embeddings / sum_mask)[0]

        # L2 Normalization
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector