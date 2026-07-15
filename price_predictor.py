import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
import logging

class PricePredictor:
    def __init__(self, alpha=1.0):
        self.model = Ridge(alpha=alpha)
        self.is_trained = False
        self.mean_price = 15.0  # Fallback baseline price (e.g. $15)
        
    def train(self, text_embeddings, prices):
        """
        Trains a Ridge regression model using CLIP text embeddings as features.
        Only trains on indices where a valid price was extracted.
        """
        # Filter out rows where price is None or NaN
        import math
        valid_indices = [i for i, p in enumerate(prices) if p is not None and not (isinstance(p, float) and math.isnan(p))]
        
        if len(valid_indices) < 5:
            logging.warning("Too few training samples with prices. Using default mean price predictor.")
            if len(valid_indices) > 0:
                self.mean_price = np.mean([prices[i] for i in valid_indices])
            return False
            
        X = text_embeddings[valid_indices]
        y = np.array([prices[i] for i in valid_indices])
        
        self.mean_price = float(np.mean(y))
        
        # Evaluate model with cross-validation
        try:
            cv_scores = cross_val_score(self.model, X, y, cv=min(5, len(X)), scoring='neg_mean_absolute_error')
            mae_scores = -cv_scores
            logging.info(f"Price Prediction Model Cross-Validation MAE: ${np.mean(mae_scores):.2f} (std: ${np.std(mae_scores):.2f})")
        except Exception as e:
            logging.warning(f"Failed cross-validation: {str(e)}")
            
        # Fit on all available price data
        self.model.fit(X, y)
        self.is_trained = True
        logging.info(f"Trained price predictor on {len(X)} labeled samples.")
        return True
        
    def predict(self, text_embeddings):
        """
        Predicts prices for all text embeddings.
        Applies clipping to avoid negative or extreme prices.
        """
        if not self.is_trained:
            # Fallback to mean price with a small random variation
            logging.warning("Price predictor is not trained. Using default baseline price.")
            return np.full(len(text_embeddings), self.mean_price)
            
        preds = self.model.predict(text_embeddings)
        
        # Clip predictions to prevent negative or unreasonably high prices
        # Minimum price $0.50, Maximum price $200.00 (standard e-commerce bounds)
        preds = np.clip(preds, 0.50, 200.00)
        return preds
