import os
import pandas as pd
import numpy as np
import logging
import time

import config
from utils import clean_catalog_text, extract_price, extract_value, run_image_downloader
from mismatch_detector import CatalogMismatchDetector
from price_predictor import PricePredictor

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def extract_item_name(text):
    """Helper to extract item name from the formatted catalog text."""
    if not isinstance(text, str):
        return "Unknown Item"
    for line in text.split('\n'):
        if line.startswith("Item Name:"):
            return line.replace("Item Name:", "").strip()
    return "Unknown Item"

def main():
    start_time = time.time()
    logging.info("Starting Product Quality QA and Value Prediction pipeline...")
    
    # 1. Load data (limit to first config.SAMPLE_LIMIT rows directly)
    if not os.path.exists(config.CSV_PATH):
        logging.error(f"Dataset not found at {config.CSV_PATH}. Please verify the file exists.")
        return
        
    df = pd.read_csv(config.CSV_PATH, nrows=config.SAMPLE_LIMIT)
    logging.info(f"Loaded CSV with {len(df)} rows (limited to first {config.SAMPLE_LIMIT}).")
    
    # 2. Extract product physical values for all rows to identify labeled training data
    logging.info("Scanning catalog for product physical values...")
    df['extracted_price'] = df['catalog_content'].apply(extract_value) # Map to extracted_price for app compatibility
    labeled_mask = df['extracted_price'].notna()
    num_labeled = labeled_mask.sum()
    logging.info(f"Found {num_labeled} products with physical value labels in catalog text.")
    
    # 3. Keep the first 300 rows directly
    subset_df = df.copy()
    subset_df = subset_df.reset_index(drop=True)
    
    # 4. Clean text and extract item names
    logging.info("Cleaning catalog text content...")
    subset_df['cleaned_text'] = subset_df['catalog_content'].apply(clean_catalog_text)
    subset_df['item_name'] = subset_df['catalog_content'].apply(extract_item_name)
    
    # 5. Asynchronous Image Download (Bypassed as requested)
    logging.info("Skipping image downloading as requested...")
    subset_df['local_image_path'] = None
    
    # 6. Initialize CLIP Mismatch Detector & Compute Text Embeddings
    detector = CatalogMismatchDetector(model_name=config.CLIP_MODEL_NAME)
    
    logging.info("Computing text embeddings...")
    text_embeddings = detector.get_text_embeddings(subset_df['cleaned_text'].tolist())
    
    # 7. Compute Mismatches (Bypassed - setting default values)
    logging.info("Skipping image embeddings and similarity checks...")
    subset_df['similarity_score'] = 0.0
    subset_df['is_anomaly'] = False
    
    # 8. Train Predictor and predict values
    logging.info("Training value predictor...")
    predictor = PricePredictor(alpha=1.0)
    values_list = subset_df['extracted_price'].tolist()
    predictor.train(text_embeddings, values_list)
    
    logging.info("Predicting values for all items in subset...")
    predicted_values = predictor.predict(text_embeddings)
    subset_df['predicted_price'] = predicted_values
    
    # 9. Save predictions to CSV
    output_cols = [
        'sample_id', 'item_name', 'catalog_content', 'cleaned_text', 
        'image_link', 'local_image_path', 'similarity_score', 
        'is_anomaly', 'extracted_price', 'predicted_price'
    ]
    subset_df[output_cols].to_csv(config.OUTPUT_CSV_PATH, index=False)
    logging.info(f"Successfully wrote predictions to: {config.OUTPUT_CSV_PATH}")
    
    duration = time.time() - start_time
    logging.info(f"Pipeline completed successfully in {duration:.2f} seconds!")

if __name__ == '__main__':
    main()
