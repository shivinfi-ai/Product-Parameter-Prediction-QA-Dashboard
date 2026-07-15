import streamlit as st
import pandas as pd
import os
import subprocess
import time

# Config page
st.set_page_config(
    page_title="Product QA & Price Predictor",
    page_icon="🛒",
    layout="wide"
)

# App Title & Header
st.title("🛒 Product Catalog QA & Price Predictor")
st.markdown("""
This dashboard identifies **image-text mismatches** (anomalies) in the e-commerce product catalog using **CLIP** 
and predicts product **prices** using a Ridge regression model trained on textual embeddings.
""")

CSV_PATH = "predictions_result.csv"

# Sidebar controls
st.sidebar.header("Pipeline Controls")

def run_pipeline():
    with st.spinner("Running pipeline (cleaning text, downloading images, encoding representations, and training models)..."):
        # Run main.py using subprocess
        proc = subprocess.run(["python", "main.py"], capture_output=True, text=True)
        if proc.returncode == 0:
            st.success("Pipeline ran successfully!")
            # Force reload
            st.rerun()
        else:
            st.error("Pipeline run failed.")
            st.code(proc.stderr)

if st.sidebar.button("🚀 Run QA & Prediction Pipeline"):
    run_pipeline()

# Check if predictions file exists
if not os.path.exists(CSV_PATH):
    st.warning("⚠️ No prediction results found. Click the button in the sidebar or run the pipeline first.")
    st.info("Showing default instructions. Once you run the pipeline, the product listings will load here.")
else:
    # Load data
    df = pd.read_csv(CSV_PATH)
    
    # Fill NAs
    df['extracted_price'] = df['extracted_price'].fillna("N/A")
    df['similarity_score'] = df['similarity_score'].fillna(0.0)
    
    # Calculate stats
    total_items = len(df)
    anomalies = df['is_anomaly'].sum()
    anomaly_rate = (anomalies / total_items) * 100 if total_items > 0 else 0
    avg_similarity = df['similarity_score'].mean()
    
    # Display KPIs in columns
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("Total Products Scanned", f"{total_items}")
    with kpi2:
        st.metric("Mismatches Flagged", f"{anomalies}", f"{anomaly_rate:.1f}% rate", delta_color="inverse")
    with kpi3:
        st.metric("Average Text-Image Match", f"{avg_similarity:.2f}")
    with kpi4:
        st.metric("Avg Predicted Price", f"${df['predicted_price'].mean():.2f}")
        
    st.markdown("---")
    
    # Filters
    st.subheader("🔍 Catalog Explorer")
    
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        search_query = st.text_input("Search by product title or ID", "")
    with col2:
        mismatch_only = st.checkbox("Show Mismatches Only", value=False)
    with col3:
        sort_by = st.selectbox(
            "Sort by", 
            ["Similarity (Low to High)", "Similarity (High to Low)", "Predicted Price (High to Low)", "Predicted Price (Low to High)"]
        )
        
    # Apply filters
    filtered_df = df.copy()
    
    if search_query:
        # Search by ID or title
        filtered_df = filtered_df[
            filtered_df['item_name'].str.contains(search_query, case=False) |
            filtered_df['sample_id'].astype(str).str.contains(search_query)
        ]
        
    if mismatch_only:
        filtered_df = filtered_df[filtered_df['is_anomaly'] == True]
        
    # Apply sorting
    if sort_by == "Similarity (Low to High)":
        filtered_df = filtered_df.sort_values(by="similarity_score", ascending=True)
    elif sort_by == "Similarity (High to Low)":
        filtered_df = filtered_df.sort_values(by="similarity_score", ascending=False)
    elif sort_by == "Predicted Price (High to Low)":
        filtered_df = filtered_df.sort_values(by="predicted_price", ascending=False)
    elif sort_by == "Predicted Price (Low to High)":
        filtered_df = filtered_df.sort_values(by="predicted_price", ascending=True)
        
    st.write(f"Showing {len(filtered_df)} products matching filters:")
    
    # Display products list in pages or tables
    # Let's show a selectbox to inspect details of a specific item
    if len(filtered_df) > 0:
        item_options = [f"{row['sample_id']} - {row['item_name'][:60]}..." for _, row in filtered_df.iterrows()]
        selected_option = st.selectbox("Select a product to inspect in detail:", item_options)
        
        # Get selected row
        selected_id = int(selected_option.split(" - ")[0])
        selected_row = df[df['sample_id'] == selected_id].iloc[0]
        
        st.markdown("### Product Detail Verification")
        detail_col1, detail_col2 = st.columns([1, 2])
        
        with detail_col1:
            st.markdown("#### Product Image")
            # Try to show local image if downloaded, otherwise fallback to remote
            image_shown = False
            local_path = selected_row['local_image_path']
            if isinstance(local_path, str) and os.path.exists(local_path):
                st.image(local_path, use_container_width=True)
                image_shown = True
            elif isinstance(selected_row['image_link'], str) and selected_row['image_link'].startswith("http"):
                st.image(selected_row['image_link'], use_container_width=True)
                image_shown = True
                
            if not image_shown:
                st.info("No image available for this product.")
                
        with detail_col2:
            st.markdown("#### Catalog Metadata")
            
            # Formatting variables
            is_anom = selected_row['is_anomaly']
            sim_score = selected_row['similarity_score']
            ext_price = selected_row['extracted_price']
            pred_price = selected_row['predicted_price']
            
            # Anomaly alert banner
            if is_anom:
                st.error(f"🚨 **MISMATCH DETECTED (Similarity: {sim_score:.2f})**\n\nThe product image and catalog text do not match the expected alignment threshold.")
            else:
                st.success(f"✅ **MATCH VERIFIED (Similarity: {sim_score:.2f})**\n\nThe image and catalog text are well aligned.")
                
            # Prices
            st.write(f"**Item ID:** `{selected_row['sample_id']}`")
            st.write(f"**Extracted Catalog Price:** `${ext_price}`" if ext_price != "N/A" else "**Extracted Catalog Price:** None")
            st.write(f"**Model Predicted Price:** `${pred_price:.2f}`")
            
            # Detailed text tabs
            tab1, tab2 = st.tabs(["Raw Catalog Text", "Cleaned Text (NLP input)"])
            with tab1:
                st.code(selected_row['catalog_content'], language="text")
            with tab2:
                st.write(selected_row['cleaned_text'])
    else:
        st.info("No items found matching the search criteria.")
