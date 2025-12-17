import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps, ImageDraw
import scipy.ndimage as ndimage

# ==========================================
# 1. CONFIGURATION & SETUP
# ==========================================
st.set_page_config(
    page_title="Bone Fracture AI",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = 'fracture_model.h5'
IMG_SIZE = (224, 224)

# Load Model (Cached for performance)
@st.cache_resource
def load_ai_model():
    try:
        model = load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_ai_model()

# ==========================================
# 2. CORE LOGIC (Reused from System)
# ==========================================
def get_medical_label(confidence_score):
    if confidence_score < 0.70: return "Grade I (Minor)"
    elif confidence_score < 0.90: return "Grade II (Moderate)"
    else: return "Grade III (Severe)"

def compute_saliency_map(model, img_array):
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
    saliency_map = ndimage.gaussian_filter(saliency_map, sigma=1.5)
    saliency_map = (saliency_map - np.min(saliency_map)) / (np.max(saliency_map) - np.min(saliency_map) + 1e-8)
    
    threshold = np.percentile(saliency_map, 97.5)
    binary_map = saliency_map > threshold
    
    mean_intensity = np.mean(original_img_array)
    bone_threshold = mean_intensity * 0.6 
    img_intensity = np.mean(original_img_array[0], axis=-1)
    clean_map = np.logical_and(binary_map, img_intensity > bone_threshold)
    
    labeled_array, num_features = ndimage.label(clean_map)
    if num_features == 0: return []
        
    valid_clusters = []
    for i in range(1, num_features + 1):
        size = np.sum(labeled_array == i)
        if size > 25: valid_clusters.append((i, size))
            
    valid_clusters.sort(key=lambda x: x[1], reverse=True)
    top_clusters = valid_clusters[:max_lesions]
    
    boxes = []
    slices = ndimage.find_objects(labeled_array)
    for cluster_id, size in top_clusters:
        y_slice, x_slice = slices[cluster_id - 1]
        boxes.append((x_slice.start, y_slice.start, x_slice.stop, y_slice.stop))
    return boxes

# ==========================================
# 3. UI LAYOUT
# ==========================================

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2966/2966334.png", width=80)
    st.title("BoneFracture AI")
    st.markdown("---")
    st.write("### ⚙️ Settings")
    show_heatmap = st.checkbox("Show AI Heatmap", value=True)
    contrast_enhance = st.checkbox("Auto-Contrast", value=True)
    st.markdown("---")
    st.info("Upload an X-ray image to detect fractures using advanced AI analysis.")

# Main Content
st.title("🦴 AI Fracture Detection System")
st.markdown("### Medical-Grade Diagnostic Assistant")

uploaded_file = st.file_uploader("Upload X-Ray Image", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    # Load Image
    image = Image.open(uploaded_file).convert('RGB')
    
    if contrast_enhance:
        image = ImageOps.autocontrast(image)
    
    # Layout: Input Image vs Results
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Input X-Ray")
        st.image(image, use_container_width=True, caption="Original Image")
        
    with col2:
        st.subheader("Analysis Results")
        
        if model:
            with st.spinner("Analyzing bone structure..."):
                # Preprocess
                img_resized = image.resize(IMG_SIZE)
                img_array = np.array(img_resized)
                img_batch = np.expand_dims(img_array, axis=0) / 255.0
                
                # Prediction
                prediction = model.predict(img_batch, verbose=0)[0][0]
                
                # Logic
                if prediction >= 0.5:
                    # HEALTHY
                    st.success(f"**Diagnosis: HEALTHY BONE**")
                    st.metric("Confidence", f"{prediction*100:.1f}%")
                    st.balloons()
                else:
                    # FRACTURE
                    confidence = 1.0 - prediction
                    grade = get_medical_label(confidence)
                    
                    st.error(f"**Diagnosis: FRACTURE DETECTED**")
                    
                    # Metrics Row
                    m1, m2 = st.columns(2)
                    m1.metric("Severity Grade", grade)
                    m2.metric("AI Confidence", f"{confidence*100:.1f}%")
                    
                    # Saliency & Boxing
                    saliency_map = compute_saliency_map(model, img_batch)
                    boxes = find_lesion_boxes(saliency_map, img_batch)
                    
                    # Draw on Image
                    result_img = img_resized.copy()
                    draw = ImageDraw.Draw(result_img)
                    
                    for i, box in enumerate(boxes):
                        x1, y1, x2, y2 = box
                        pad = 8
                        x1, y1 = max(0, x1-pad), max(0, y1-pad)
                        x2, y2 = min(IMG_SIZE[0], x2+pad), min(IMG_SIZE[1], y2+pad)
                        
                        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                        if i == 0:
                            # Estimate text width (approx 7px per char for default font)
                            text_width = len(grade) * 7
                            draw.rectangle([x1, y1-16, x1+text_width+10, y1], fill="black")
                            draw.text((x1+5, y1-14), grade, fill="white")
                    
                    # Display Result
                    st.image(result_img, use_container_width=True, caption="Localized Fracture Site")
                    
                    # Heatmap (Optional)
                    if show_heatmap:
                        st.markdown("#### 🧠 AI Vision (Saliency Map)")
                        # Overlay
                        heatmap_norm = (saliency_map - np.min(saliency_map)) / (np.max(saliency_map) - np.min(saliency_map) + 1e-8)
                        heatmap_img = Image.fromarray(np.uint8(255 * heatmap_norm))
                        heatmap_colored = ImageOps.colorize(heatmap_img, black="blue", white="red") 
                        
                        # Blend
                        blend = Image.blend(img_resized, heatmap_colored, alpha=0.4)
                        st.image(blend, use_container_width=True, caption="AI Attention Heatmap")

else:
    st.info("Please upload an image to begin analysis.")
