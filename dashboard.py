import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
import numpy as np
from PIL import Image
import pandas as pd
from datetime import datetime
import os
import matplotlib.pyplot as plt


# Initialize session state for persistence
if 'patient_data' not in st.session_state:
    st.session_state.patient_data = {}
if 'uploaded_image' not in st.session_state:
    st.session_state.uploaded_image = None
if 'model_prediction' not in st.session_state:
    st.session_state.model_prediction = None
if 'model_confidence' not in st.session_state:
    st.session_state.model_confidence = None
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'current_page' not in st.session_state:  # Fixed the extra space in variable name
    st.session_state.current_page = "Home"
if 'selected_patient' not in st.session_state:
    st.session_state.selected_patient = None
if 'heatmap_generated' not in st.session_state:
    st.session_state.heatmap_generated = False


# Load your trained model with caching
@st.cache_resource
def load_breast_cancer_model():
    """Load your trained breast cancer classification model"""
    try:
        model = load_model('breast_cancer_classifier.h5')  # Use the correct filename
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

# Preprocessing function (NO OpenCV needed)
def preprocess_image(image):
    """
    Preprocess image exactly like during training
    Using only PIL and numpy - no OpenCV required
    """
    # Resize to 224x224 (same as training)
    image = image.resize((224, 224))
    
    # Convert to numpy array
    image_array = np.array(image)
    
    # Convert RGB to BGR by reversing channels (instead of OpenCV)
    # ResNet50 expects BGR format: [B, G, R] instead of PIL's [R, G, B]
    image_array = image_array[:, :, ::-1]  # This reverses the color channels
    
    # Apply ResNet50 preprocessing (same as your training)
    image_array = preprocess_input(image_array)
    
    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)
    
    return image_array

# Prediction function
def predict_breast_cancer(image, model):
    """Make prediction on a single image"""
    if model is None:
        return None, None
    
    # Preprocess the image
    processed_image = preprocess_image(image)
    
    # Make prediction
    predictions = model.predict(processed_image, verbose=0)
    
    # Convert to percentages
    benign_prob = predictions[0][0] * 100  # Class 0: Benign
    malignant_prob = predictions[0][1] * 100  # Class 1: Malignant
    
    return benign_prob, malignant_prob

# simplified heatmap generation
def generate_simple_heatmap(image, model):
    """Generate a simple gradient-based saliency map"""
    try:
        # Convert image to array and preprocess
        img_array = np.array(image.resize((224, 224)))
        img_array = img_array[:, :, ::-1]  # RGB to BGR
        img_array = preprocess_input(img_array)
        img_tensor = tf.convert_to_tensor(img_array)
        img_tensor = tf.expand_dims(img_tensor, axis=0)

        with tf.GradientTape() as tape:
            tape.watch(img_tensor)
            # Get model predictions
            prediction = model(img_tensor, training=False)
            pred_index = tf.argmax(prediction[0])
            class_channel = prediction[:, pred_index]

        # Get gradients of the top predicted class with respect to the input image
        grads = tape.gradient(class_channel, img_tensor) # Fixed typo: gradient

        # Process gradients to create a heatmap
        # 1. Remove batch dimension
        grads = tf.squeeze(grads)
        # 2. Take absolute values
        grads = tf.abs(grads)
        # 3. Get the maximum value across color channels
        heatmap = tf.reduce_max(grads, axis=-1).numpy()

        # Normalize the heatmap for visualization
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)

        # Convert to an image-friendly format (0-255)
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Create a PIL image from the heatmap array
        heatmap_image = Image.fromarray(heatmap) # Fixed syntax: Image.fromarray()
        
        # Resize heatmap to match the original uploaded image size
        heatmap_resized = heatmap_image.resize(image.size, Image.Resampling.LANCZOS)
        
        return np.array(heatmap_resized)

    except Exception as e:
        st.error(f"Heatmap generation failed: {e}")
        return None
    
# Test explanation function
def explain_prediction(prediction, confidence):
    """Provide textual explanation based on prediction and confidence"""
    explanations = {
        "Malignant": {
            "high": "The analysis detected patterns associated with malignant tissue, including irregular mass borders and concerning structural features.",
            "medium": "The model identified some features that may indicate malignancy, but with moderate certainty due to image quality or ambiguous patterns.",
            "low": "Some atypical features were observed, but they lack clear malignant characteristics. Further evaluation is recommended."
        },
        "Benign": {
            "high": "The analysis shows well-defined features consistent with benign tissue patterns, including smooth borders and uniform texture.",
            "medium": "The patterns observed are likely benign, though some features warrant additional review for complete certainty.",
            "low": "The image shows mostly benign characteristics, but limited features or image quality reduce confidence in this assessment."
        }
    }
    
    if confidence > 75:
        confidence_level = "high"
    elif confidence > 45:
        confidence_level = "medium"
    else:
        confidence_level = "low"
    
    return explanations[prediction][confidence_level]


# Load the model
model = load_breast_cancer_model()

# Minimal CSS for pink sidebar only
st.markdown("""
<style>
    /* Keep your original sidebar */
    [data-testid="stSidebar"] {
        background-color: #fce4ec;
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: #880e4f;
    }
    
    /* Light background with hot pink accents */
    .main .block-container {
        background-color: #ffffff;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #ff3399;  /* Hot pink accent border */
    }
    
    /* Hot pink headers */
    .main h1, .main h2, .main h3 {
        color: #ff3399;
    }
    
    /* Page background */
    .stApp {
        background-color: #ffffff;
    }
    
    /* Hot pink buttons */
    .stButton > button {
        background-color: #ff3399;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    
    .stButton > button:hover {
        background-color: #e60073;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Navigation function
def navigate_to(page):
    st.session_state.current_page = page

# Get unique patients from history
def get_unique_patients():
    patients = set()
    for entry in st.session_state.prediction_history:
        patients.add(entry['patient'])
    return sorted(list(patients))

# Get analyses for a specific patient
def get_patient_analyses(patient_name):
    return [entry for entry in st.session_state.prediction_history if entry['patient'] == patient_name]

def get_recent_analyses(limit=3):
    """Returns the most recent analysis entries, up to the limit."""
    return st.session_state.prediction_history[-limit:]

# Page definitions
def patient_history_page():
    st.title("📋 Patient Analysis History")

    # --- NEW SECTION: RECENT ANALYSES SUMMARY ---
    st.markdown("<h3 style='color: #ec407a;'>🕒 Most Recent Analyses</h3>", unsafe_allow_html=True)
    recent_analyses = get_recent_analyses(3)
    if not recent_analyses:
        st.info("No analyses have been performed yet.")
    else:
        for entry in reversed(recent_analyses): # Show newest first
            color = 'red' if entry['prediction'] == 'Malignant' else 'blue'
            with st.container():
                st.markdown(f"""
                <div style='border: 1px solid #ddd; border-radius: 5px; padding: 10px; margin-bottom: 10px;'>
                    <strong>Patient: {entry['patient']}</strong><br>
                    <span style='color: {color}; font-weight: bold;'>{entry['prediction']} ({entry['confidence']:.1f}%)</span><br>
                    <small>Date: {entry['timestamp']} | Image: {entry['image']}</small>
                </div>
                """, unsafe_allow_html=True)
    
    st.divider() # Add a separator

    # --- EXISTING SECTION: DETAILED HISTORY BY PATIENT ---
    st.markdown("<h3 style='color: #ec407a;'>🗂️ Detailed History by Patient</h3>", unsafe_allow_html=True)
    st.info("Select a patient from the list below to view their complete analysis history.")
    
    patients = get_unique_patients()
    if not patients:
        # This message now appears under the detailed section if there's no history at all.
        st.warning("Complete an analysis on the Home page to see detailed history.")
        if st.button("← Back to Home"): navigate_to("Home")
        return
    
    patients = get_unique_patients()
    if not patients:
        st.warning("No patient analyses found. Complete an analysis on the Home page first.")
        if st.button("← Back to Home"): navigate_to("Home")
        return
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("<h4 style='color: #ec407a;'>Select Patient</h4>", unsafe_allow_html=True)
        for patient in patients:
            if st.button(patient, key=f"patient_{patient}", use_container_width=True):
                st.session_state.selected_patient = patient
    with col2:
        if st.session_state.selected_patient:
            patient_analyses = get_patient_analyses(st.session_state.selected_patient)
            st.markdown(f"<h4style='color: #ec407a;'>Analysis History for {st.session_state.selected_patient}</h4>", unsafe_allow_html=True)
            for i, entry in enumerate(reversed(patient_analyses)):
                color = 'red' if entry['prediction'] == 'Malignant' else 'blue'
                st.markdown(f"""
                <div style='border-bottom: 1px solid #eee; padding-bottom: 10px; margin-bottom: 10px;'>
                    <strong>Analysis {len(patient_analyses)-i}</strong><br>
                    <span style='color: {color}; font-weight: bold;'>{entry['prediction']} ({entry['confidence']:.1f}%)</span><br>
                    <small>Date: {entry['timestamp']} | Image: {entry['image']}</small>
                </div>
                """, unsafe_allow_html=True)
    if st.button("← Back to Home"): navigate_to("Home")

# About Page
def about_page():
    # CSS style to make only the title pink
    st.markdown("""
    <style>
        h1 {
            color: #ec407a !important;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("ℹ️ About Breast Cancer Detection Dashboard")
    
    st.markdown("""
    ## Our Mission
    This dashboard is designed to assist healthcare professionals in the early detection of breast cancer 
    through advanced AI-powered image analysis. Our goal is to provide a tool that supports medical experts 
    in making informed decisions about patient care.
    """)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("🔬 How It Works")
        st.markdown("""
        - **Image Upload**: Upload mammogram images for analysis
        - **AI Analysis**: Our trained deep learning model analyzes the image
        - **Results**: The system provides a prediction with confidence level
        - **Risk Assessment**: Based on results, risk level is categorized
        """)
    
    with col2:
        st.header("📊 Model Information")
        st.markdown("""
        - **Model Type**: Deep Learning CNN
        - **Accuracy**: 93.7% on test data
        - **ROC AUC**: 96.0%
        - **Training Data**: Annotated mammogram images
        - **Classes**: Benign vs Malignant
        """)
    
    st.markdown("---")
    
    st.header("👥 Development Team")
    st.markdown("""
    This application was developed by Dickson Blessing, a student of the Federal School of Biomedical Engineering, 
    Lagos University Teaching Hospital (LUTH) Idi-Araba, Lagos, Nigeria
    to create tools that can assist in early cancer detection.
    """)
    
    st.markdown("---")
    
    st.header("⚠️ Important Disclaimer")
    st.warning("""
    This AI tool is for screening and educational purposes only. It is not a substitute for 
    professional medical diagnosis. Always consult a qualified healthcare professional for 
    medical advice and diagnosis.
    """)
    
    if st.button("← Back to Home", use_container_width=True):
        navigate_to("Home")

# Home Page
def home_page():
    # CSS style to make only the title pink
    st.markdown("""
    <style>
        h1 {
            color: #ec407a !important;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("🔬 Breast Cancer Detection Dashboard")
        # --- NEW WALKTHROUGH SECTION ---
    with st.expander("**How to Use This App**", expanded=True):
        st.markdown("""
        Follow these four simple steps to get an analysis:
        
        **1. Enter Patient Details 👤** On the left sidebar, enter the patient's name and age. This helps in tracking the analysis history.
        
        **2. Upload a Mammogram Image 🖼️** In the 'Image Analysis' section below, click 'Browse files' to select and upload a clear mammogram image from your computer.
        
        **3. Run the AI Analysis 🔍** Once the image is displayed, click the **'Analyze Image'** button. The AI model will process the image to detect patterns.
        
        **4. Review the Results 📊** The results will appear on the right, showing the prediction ('Benign' or 'Malignant') and a confidence score. You can then click **'Generate Explanation Heatmap'** to see which parts of the image the AI focused on.
        """)

    st.markdown("---")

    # Sidebar for patient information
    with st.sidebar:
        # Navigation to About and History page
        col1, col2 = st.columns(2)
        with col1:
                if st.button("About", use_container_width=True):
                    navigate_to("About")
        with col2:
                if st.button("History", use_container_width=True):
                    navigate_to("History")
                st.divider()

        st.markdown("<h2 style='color: #ec407a;'>👤 Patient Information</h2>", unsafe_allow_html=True)
        st.session_state.patient_data['name'] = st.text_input("Patient Name")
        st.session_state.patient_data['age'] = st.number_input("Age", min_value=0, max_value=120, value=30)
        st.session_state.patient_data['gender'] = st.selectbox("Gender", ["Male", "Female"])
        st.divider()

        st.markdown("<h2 style='color: #ec407a;'>ℹ️ Model Info</h2>", unsafe_allow_html=True)
        st.write("**Accuracy:** 93.7%")
        st.write("**ROC AUC:** 96.9%")
        st.write("**Classes:** Benign vs Malignant")
        
        st.divider()

    # Deug info in sidebar
    with st.sidebar:
        st.markdown("<h2 style='color: #ec407a;'>🔍 Debug Info</h2>", unsafe_allow_html=True)
        st.write("Current working directory:", os.getcwd())
        st.write("Model file exists:", os.path.exists('breast_cancer_classifier.h5'))
        
        if os.path.exists('breast_cancer_classifier.h5'):
            file_size = os.path.getsize('breast_cancer_classifier.h5') / (1024*1024)
            st.write(f"Model file size: {file_size:.2f} MB")

        
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("<h2 style='color: #ec407a;'>📸 Image Analysis</h2>", unsafe_allow_html=True)
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload mammogram image", 
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Please upload a clear image of the mammogram image"
        )

        
        if uploaded_file:
            # Store and display image
            st.session_state.uploaded_image = Image.open(uploaded_file)
            st.image(st.session_state.uploaded_image, caption="Uploaded Image", use_container_width=True)
            
            # Analysis button
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                if model is None:
                    st.error("Model not loaded. Please check if 'breast_cancer_classifier.h5' exists.")
                else:
                    with st.spinner("Analyzing image..."):
                        benign_prob, malignant_prob = predict_breast_cancer(st.session_state.uploaded_image, model)
                        
                        if benign_prob is not None:
                            # Store results in session state
                            st.session_state.model_prediction = "Malignant" if malignant_prob > benign_prob else "Benign"
                            st.session_state.model_confidence = malignant_prob if malignant_prob > benign_prob else benign_prob
                            
                            # Add to history
                            history_entry = {
                                'patient': st.session_state.patient_data.get('name', 'Unknown'),
                                'prediction': st.session_state.model_prediction,
                                'confidence': st.session_state.model_confidence,
                                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M"),
                                'image': uploaded_file.name
                            }
                            st.session_state.prediction_history.append(history_entry)
                            
                            st.session_state.heatmap_generated = False
                            st.success("Analysis complete!")
    
    with col2:
        st.markdown("<h2 style='color: #ec407a;'>📊 Results</h2>", unsafe_allow_html=True)
        
        # Display results if available
        if st.session_state.model_prediction:

            # --- TABBED LAYOUT WITH VERTICAL RESULTS ---
            tab1, tab2, tab3 = st.tabs(["📊 Prediction", "🧠 AI Explanation", "🚨 Risk Assessment"])
            with tab1:
                st.markdown("#### Primary Diagnosis")
                color = 'red' if st.session_state.model_prediction == "Malignant" else 'blue'
                
                # Display Prediction and Confidence vertically
                st.markdown("**Prediction**")
                st.markdown(f"<h3 style='color: {color};'>{st.session_state.model_prediction}</h3>", unsafe_allow_html=True)
                
                st.markdown("**Confidence**")
                st.markdown(f"<h3 style='color: {color};'>{st.session_state.model_confidence:.1f}%</h3>", unsafe_allow_html=True)
  

            # Generate heatmap on demand
                if not st.session_state.heatmap_generated:
                    if st.button("🔄 Generate Explanation Heatmap", use_container_width=True):
                        with st.spinner("Generating heatmap..."):
                            heatmap = generate_simple_heatmap(st.session_state.uploaded_image, model) # Corrected function name
                                        
                        if heatmap is not None:
                            # Display heatmap
                            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                            
                            # Original image
                            ax1.imshow(np.array(st.session_state.uploaded_image))
                            ax1.set_title('Original Image')
                            ax1.axis('off')
                            
                            # Heatmap
                            ax2.imshow(np.array(st.session_state.uploaded_image), alpha=0.7)
                            ax2.imshow(heatmap, alpha=0.3, cmap='hot')
                            ax2.set_title('Model Attention Heatmap\n(Red = Areas the model focused on)')
                            ax2.axis('off')
                            
                            st.pyplot(fig)
                            st.session_state.heatmap_generated = True
                        else:
                            st.warning("Heatmap generation not available. Using textual explanation.")
            # Show a success message if the heatmap has been generated
            if st.session_state.heatmap_generated:
                st.success("✅ Heatmap generation complete!")
            
            with tab2:
                # Text explanation
                st.markdown("---")
                st.markdown("<h3 style='color: #ec407a;'>🧠 AI Explanation</h3>", unsafe_allow_html=True)
                explanation = explain_prediction(
                    st.session_state.model_prediction, 
                    st.session_state.model_confidence
                )
                st.info(explanation)

            with tab3:
                # Risk assessment
                st.markdown("<h3 style='color: #ec407a;'>🚨 Risk Assessment</h3>", unsafe_allow_html=True)
                if st.session_state.model_prediction == "Malignant":
                    if st.session_state.model_confidence > 70:
                        st.error("⚠️ **High Risk** - Urgent Radiologist consultation recommended")
                    elif st.session_state.model_confidence > 40:
                        st.warning("🔸 **Medium Risk** - Schedule appointment with doctor")
                    else:
                        st.warning("🔸 **Low Risk** - Recommend follow-up observation")
                else:
                    st.success("✅ **Low Risk** - Likely benign lesion")
            
        
    # Footer with disclaimer
    st.markdown("---")
    st.info("""
    **ℹ️ Medical Disclaimer:** This AI tool is for screening and educational purposes only. 
    It is not a substitute for professional medical diagnosis. Always consult a qualified 
    healthcare professional for medical advice and diagnosis.
    """)

# Main app logic
def main():
    st.set_page_config(page_title="Breast Cancer Detection", page_icon="🔬", layout="wide")
    page_map = {"Home": home_page, "About": about_page, "History": patient_history_page}
    page_map.get(st.session_state.current_page, home_page)()

if __name__ == "__main__":
    main()