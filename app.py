import streamlit as st
import torch
import librosa
import numpy as np
import soundfile as sf
import tempfile
import joblib
import os
from model import CNNLSTM_AgeGender

# Page configuration
st.set_page_config(
    page_title="Voice Analysis Pro",
    page_icon="🎙️",
    layout="centered"
)

# Apply custom CSS for professional look
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stApp {
        max-width: 900px;
        margin: 0 auto;
    }
    h1 {
        color: #1E3A8A;
    }
    .stButton>button {
        background-color: #1E3A8A;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
    .result-card {
        background-color: #F3F4F6;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNLSTM_AgeGender().to(device)
    model.load_state_dict(torch.load("model_weights.pth", map_location=device))
    model.eval()
    scaler = joblib.load("scaler.pkl")
    return model, scaler, device

model, scaler, device = load_model()

# Feature extraction function
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=38)
    mfccs_mean = np.mean(mfccs, axis=1)
    mfccs_scaled = scaler.transform([mfccs_mean])  # Return as 1D array
    return mfccs_scaled[0]

# Prediction function
def predict(features):
    model.eval()
    with torch.no_grad():
        features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).unsqueeze(1).to(device)
        pred_gender, pred_age = model(features_tensor)
        predicted_gender = "Male" if pred_gender.item() > 0.5 else "Female"
        predicted_age = pred_age.item()
        return predicted_gender, predicted_age

# UI Components
st.title("Voice Analysis Pro")
st.markdown("#### Advanced Gender & Age Analysis from Audio")

st.markdown("""
This professional tool analyzes voice recordings to determine the speaker's gender and approximate age
using advanced deep learning techniques. Upload a clear audio recording for the most accurate results.
""")

# File uploader with better styling
with st.container():
    st.markdown("### Upload Audio")
    st.markdown("Please upload a WAV file containing a clear voice recording.")
    uploaded_file = st.file_uploader("", type=["wav"], label_visibility="collapsed")

# Processing section
if uploaded_file is not None:
    st.markdown("### Audio Preview")
    
    # Create columns for better layout
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Save and display the audio
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name
        
        st.audio(uploaded_file, format="audio/wav")
        
        # File info
        audio_data, sample_rate = librosa.load(tmp_path, sr=None)
        duration = librosa.get_duration(y=audio_data, sr=sample_rate)
        
        st.markdown(f"""
        <div style='font-size: 0.9rem; color: #666;'>
        File: {uploaded_file.name}<br>
        Duration: {duration:.2f} seconds<br>
        Sample Rate: {sample_rate} Hz
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        analyze_button = st.button("Analyze", type="primary", use_container_width=True)
    
    # Show analysis results
    if analyze_button:
        with st.spinner("Analyzing voice characteristics..."):
            try:
                features = extract_features(tmp_path)
                if features.shape[0] != 38:
                    st.error("Feature extraction failed. Please ensure the audio contains clear speech.")
                else:
                    gender, age = predict(features)
                    
                    # Display results in a nice card
                    st.markdown("<div class='result-card'>", unsafe_allow_html=True)
                    st.markdown("### Analysis Results")
                    
                    # Two columns for gender and age
                    res_col1, res_col2 = st.columns(2)
                    
                    with res_col1:
                        st.metric("Predicted Gender", gender)
                    
                    with res_col2:
                        st.metric("Estimated Age", f"{age:.1f} years")
                    
                    st.markdown("</div>", unsafe_allow_html=True)
                    
                    # Confidence note
                    st.markdown("""
                    <div style='font-size: 0.85rem; color: #666; margin-top: 1rem;'>
                    <i>Note: Results are based on acoustic analysis and may vary based on audio quality, 
                    background noise, and individual voice characteristics.</i>
                    </div>
                    """, unsafe_allow_html=True)
                    
            except Exception as e:
                st.error(f"Error processing audio: {str(e)}")
                st.markdown("""
                <div style='font-size: 0.85rem; color: #666;'>
                Troubleshooting tips:
                <ul>
                    <li>Ensure your audio file contains clear speech</li>
                    <li>Reduce background noise</li>
                    <li>Try a different recording if the issue persists</li>
                </ul>
                </div>
                """, unsafe_allow_html=True)
            
            # Clean up the temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

# Add footer
st.markdown("""
<div style='margin-top: 4rem; padding-top: 1rem; border-top: 1px solid #eee; text-align: center; color: #666; font-size: 0.8rem;'>
Voice Analysis Pro • Advanced Audio Processing System
</div>
""", unsafe_allow_html=True)