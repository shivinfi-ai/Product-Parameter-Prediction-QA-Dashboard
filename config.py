import os

# Paths
CSV_PATH = "test.csv"
OUTPUT_CSV_PATH = "predictions_result.csv"
IMAGE_CACHE_DIR = "image_cache"

# Model Configurations
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Execution Controls
# Since we are running on CPU, we limit the default run to 500 samples for swift execution.
# Change to None to run on the entire 75,000 catalog.
SAMPLE_LIMIT = 300  

# Similarity thresholds
ANOMALY_THRESHOLD = 0.22  # Cosine similarity threshold

# Downloads
NUM_DOWNLOAD_THREADS = 15
MAX_IMAGE_DOWNLOAD_RETRIES = 3
TIMEOUT_SECONDS = 5

# Ensure output directories exist
os.makedirs(IMAGE_CACHE_DIR, exist_ok=True)
