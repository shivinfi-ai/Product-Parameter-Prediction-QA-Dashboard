import os
import re
import asyncio
import aiohttp
from PIL import Image
import io
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def clean_catalog_text(text):
    """
    Cleans raw catalog content.
    Removes Value and Unit lines to avoid target leakage, and strips out excess spaces.
    """
    if not isinstance(text, str):
        return ""
    # Remove Value: and Unit: fields to prevent target leak
    text = re.sub(r'(?i)\bvalue:\s*[0-9.]+', '', text)
    text = re.sub(r'(?i)\bunit:\s*[^\n\r]+', '', text)
    
    # Strip HTML tags
    text = re.sub(r'<[^>]*>', ' ', text)
    
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_price(text):
    """
    Extracts price from product catalog description if it exists.
    Looks for patterns like '$19.99' or 'Price of $2.43'.
    Returns float or None.
    """
    if not isinstance(text, str):
        return None
    # Regular expression to extract price
    match = re.search(r'\$\s*([0-9]+(?:\.[0-9]+)?)', text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None

def extract_value(text):
    """
    Extracts the physical value parameter of the product from catalog description (e.g. Value: 10.5).
    Returns float or None.
    """
    if not isinstance(text, str):
        return None
    # Regular expression to extract Value field
    match = re.search(r'(?i)\bvalue:\s*([0-9.]+)', text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


async def download_single_image(session, sample_id, url, cache_dir, semaphore, retries=3):
    """
    Downloads a single image asynchronously with retries and concurrency limits.
    Saves it locally with sample_id as name.
    """
    filename = f"{sample_id}.jpg"
    filepath = os.path.join(cache_dir, filename)
    
    if os.path.exists(filepath):
        # Already cached
        return filepath
        
    async with semaphore:
        for attempt in range(retries):
            try:
                async with session.get(url, timeout=10) as response:
                    if response.status == 200:
                        content = await response.read()
                        # Verify it's a valid image using PIL
                        img = Image.open(io.BytesIO(content))
                        img.convert("RGB").save(filepath, "JPEG")
                        return filepath
                    else:
                        logging.warning(f"Failed download for sample {sample_id} (Status {response.status}), attempt {attempt+1}")
            except Exception as e:
                logging.warning(f"Error downloading sample {sample_id}: {str(e)}, attempt {attempt+1}")
            await asyncio.sleep(0.5 * (attempt + 1))
            
    # If failed, return None
    return None

async def download_images_async(sample_ids, urls, cache_dir, num_threads=15):
    """
    Orchestrates the async downloading of all images in the list.
    """
    semaphore = asyncio.Semaphore(num_threads)
    connector = aiohttp.TCPConnector(limit=num_threads)
    
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = []
        for sid, url in zip(sample_ids, urls):
            if isinstance(url, str) and url.startswith("http"):
                tasks.append(download_single_image(session, sid, url, cache_dir, semaphore))
            else:
                tasks.append(asyncio.sleep(0.001, result=None)) # Dummy task
                
        results = await asyncio.gather(*tasks)
        return results

def run_image_downloader(sample_ids, urls, cache_dir, num_threads=15):
    """
    Helper function to run the async download pipeline from synchronous code.
    """
    # Fix event loop policy on Windows if needed
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        
    return asyncio.run(download_images_async(sample_ids, urls, cache_dir, num_threads))
