import numpy as np
import os
import random
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image, ImageDraw, ImageOps
import scipy.ndimage as ndimage

# ==========================================
# 1. CONFIGURATION
# ==========================================
TEST_PATH = r"C:\Users\hp\Downloads\BoneFractureDataset\testing"
MODEL_PATH = 'fracture_model.h5'
IMG_SIZE = (224, 224)
NUM_IMAGES_TO_TEST = 30

# ==========================================
# 2. MEDICAL IMAGING FUNCTIONS
# ==========================================
def get_medical_label(confidence_score):
    if confidence_score < 0.70: return "Grade I (Minor)"
    elif confidence_score < 0.90: return "Grade II (Moderate)"
    else: return "Grade III (Severe)"

def compute_saliency_map(model, img_array):
    """
    Computes the gradient of the prediction w.r.t the input pixels.
    """
    img_tensor = tf.convert_to_tensor(img_array)
    
    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        predictions = model(img_tensor)
        loss = predictions[0][0]

    gradients = tape.gradient(loss, img_tensor)
    gradients = tf.abs(gradients)
    saliency = tf.reduce_max(gradients, axis=-1)[0]
    
    return saliency.numpy()

def find_lesion_boxes(saliency_map, original_img_array, max_lesions=3):
    """
    Advanced Clustering to find multiple fracture sites.
    """
    # 1. Gaussian Smoothing
    saliency_map = ndimage.gaussian_filter(saliency_map, sigma=1.5)
    
    # 2. Normalize
    saliency_map = (saliency_map - np.min(saliency_map)) / (np.max(saliency_map) - np.min(saliency_map) + 1e-8)
    
    # 3. Adaptive Thresholding
    threshold = np.percentile(saliency_map, 97.5)
    binary_map = saliency_map > threshold
    
    # 4. Dynamic Anatomy Check (NEW FEATURE)
    # Calculate mean intensity of THIS specific image to adapt to exposure
    mean_intensity = np.mean(original_img_array)
    # Pixels below 60% of the mean are likely background/air
    bone_threshold = mean_intensity * 0.6 
    
    img_intensity = np.mean(original_img_array[0], axis=-1)
    clean_map = np.logical_and(binary_map, img_intensity > bone_threshold)
    
    # 5. Cluster Analysis
    labeled_array, num_features = ndimage.label(clean_map)
    
    if num_features == 0:
        return []
        
    # 6. Filter & Sort Clusters
    valid_clusters = []
    for i in range(1, num_features + 1):
        size = np.sum(labeled_array == i)
        if size > 25: # Minimum size threshold
            valid_clusters.append((i, size))
            
    # Sort by size (largest first)
    valid_clusters.sort(key=lambda x: x[1], reverse=True)
    
    # Take top N clusters
    top_clusters = valid_clusters[:max_lesions]
    
    boxes = []
    slices = ndimage.find_objects(labeled_array)
    
    for cluster_id, size in top_clusters:
        y_slice, x_slice = slices[cluster_id - 1]
        boxes.append((x_slice.start, y_slice.start, x_slice.stop, y_slice.stop))
        
    return boxes

# ==========================================
# 3. MAIN ANALYSIS
# ==========================================
def analyze_and_visualize(image_path, model):
    filename = os.path.basename(image_path)
    print(f"\nProcessing: {filename}")
    
    try:
        img = Image.open(image_path).convert('RGB')
        # Enhance contrast for better human visibility (NEW FEATURE)
        img_display = ImageOps.autocontrast(img) 
        img_resized = img_display.resize(IMG_SIZE)
        
        img_array = np.array(img_resized)
        img_batch = np.expand_dims(img_array, axis=0) / 255.0
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # 1. AI Prediction
    prediction = model.predict(img_batch, verbose=0)[0][0]
    
    # Setup Plot (Side-by-Side View)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    if prediction >= 0.5:
        print(f"   -> AI Verdict: HEALTHY")
        axes[0].imshow(img_resized)
        axes[0].set_title(f"Diagnosis: HEALTHY", color='green', fontweight='bold')
        axes[0].axis('off')
        
        # Show blank heatmap for healthy
        axes[1].imshow(np.zeros(IMG_SIZE), cmap='inferno')
        axes[1].set_title("AI Attention Map (Inactive)")
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()
        return

    print(f"   -> AI Verdict: FRACTURE. Analyzing Saliency...")
    
    # 2. Compute Saliency
    saliency_map = compute_saliency_map(model, img_batch)
    
    # 3. Find Lesions (Multiple)
    boxes = find_lesion_boxes(saliency_map, img_batch)
    
    draw = ImageDraw.Draw(img_resized)
    
    if boxes:
        confidence = 1.0 - prediction
        label = get_medical_label(confidence)
        
        print(f"   -> Found {len(boxes)} fracture site(s). Diagnosis: {label}")
        
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            
            # Padding
            pad = 8
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(IMG_SIZE[0], x2 + pad)
            y2 = min(IMG_SIZE[1], y2 + pad)
            
            # Draw Box
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            
            # Label only the primary (largest) fracture to avoid clutter
            if i == 0:
                draw.rectangle([x1, y1 - 16, x1 + 90, y1], fill="black")
                draw.text((x1 + 5, y1 - 14), label, fill="white")

        title_text = f"Diagnosis: {label}"
        title_color = 'red'
    else:
        print("   -> Fracture detected, but diffuse.")
        title_text = "Diagnosis: FRACTURE (Diffuse)"
        title_color = 'orange'

    # --- VISUALIZATION ---
    
    # Image 1: The Diagnosis
    axes[0].imshow(img_resized)
    axes[0].set_title(title_text, color=title_color, fontweight='bold', fontsize=14)
    axes[0].axis('off')
    
    # Image 2: The "Brain" (Saliency Map)
    # Overlay heatmap on the original image for context
    axes[1].imshow(img_resized, alpha=1.0)
    axes[1].imshow(saliency_map, cmap='jet', alpha=0.5) # Overlay heatmap
    axes[1].set_title("AI Saliency Heatmap", fontsize=12)
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()

# ==========================================
# 4. EXECUTION
# ==========================================
if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print("Model not found.")
    else:
        print(f"Loading Model from {MODEL_PATH}...")
        model = load_model(MODEL_PATH)
        
        all_images = []
        for folder in ['fractured', 'not fractured']:
            path = os.path.join(TEST_PATH, folder)
            if os.path.exists(path):
                all_images += [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if all_images:
            random.shuffle(all_images)
            subset = all_images[:NUM_IMAGES_TO_TEST]
            for img in subset:
                analyze_and_visualize(img, model)
