import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import logging
import os
from tqdm import tqdm

class CatalogMismatchDetector:
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        logging.info(f"Loading CLIP model '{model_name}' (this might take a few moments)...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        logging.info(f"CLIP model loaded on device: {self.device}")

    def get_text_embeddings(self, texts, batch_size=32):
        """
        Computes text embeddings for a list of strings in batches.
        """
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            # Replace empty text with dummy placeholder
            batch_texts = [t if t.strip() else "product item" for t in batch_texts]
            
            inputs = self.processor(text=batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                # Normalize features
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                embeddings.append(text_features.cpu().numpy())
                
        return np.concatenate(embeddings, axis=0)

    def get_image_embeddings(self, image_paths, batch_size=32):
        """
        Computes image embeddings for a list of image file paths in batches.
        """
        embeddings = []
        
        # We need a placeholder for failed/missing images (zero vector)
        embedding_dim = self.model.config.projection_dim
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = []
            valid_indices = []
            
            for idx, path in enumerate(batch_paths):
                if path and os.path.exists(path):
                    try:
                        img = Image.open(path).convert("RGB")
                        batch_images.append(img)
                        valid_indices.append(idx)
                    except Exception as e:
                        logging.warning(f"Error opening image {path}: {str(e)}")
            
            batch_embeddings = np.zeros((len(batch_paths), embedding_dim), dtype=np.float32)
            
            if batch_images:
                inputs = self.processor(images=batch_images, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    image_features = self.model.get_image_features(**inputs)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    image_features = image_features.cpu().numpy()
                    
                # Put computed embeddings in their correct positions
                for v_idx, original_idx in enumerate(valid_indices):
                    batch_embeddings[original_idx] = image_features[v_idx]
            
            embeddings.append(batch_embeddings)
            
        return np.concatenate(embeddings, axis=0)

    def compute_mismatch_scores(self, text_embeddings, image_embeddings):
        """
        Computes cosine similarities between paired image and text embeddings.
        Returns similarity scores (higher means better match, lower means mismatch).
        """
        # Cosine similarity for normalized vectors is just the dot product
        similarities = np.sum(text_embeddings * image_embeddings, axis=1)
        return similarities

    def detect_anomalies(self, similarities, threshold=0.22):
        """
        Flags listings where similarity is below the threshold.
        """
        is_anomaly = similarities < threshold
        return is_anomaly
