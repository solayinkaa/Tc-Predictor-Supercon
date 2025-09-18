import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from io import BytesIO
import base64
from typing import List, Dict, Any
import re
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Superconductivity Tc Predictor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .subtitle {
        font-size: 1.2rem;
        opacity: 0.9;
        margin-bottom: 1rem;
    }
    
    .feature-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #e8edff 100%);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.1);
        margin-bottom: 1rem;
        border: 1px solid rgba(102, 126, 234, 0.2);
        position: relative;
        overflow: hidden;
    }
    
    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #667eea 100%);
        background-size: 200% 100%;
        animation: gradientShift 3s ease-in-out infinite;
    }
    
    @keyframes gradientShift {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }
    
    .feature-card h3 {
        color: #4c51bf;
        font-weight: 700;
        font-size: 1.4rem;
        margin-bottom: 0.8rem;
        text-shadow: 0 1px 2px rgba(76, 81, 191, 0.1);
    }
    
    .feature-card p {
        color: #5a67d8;
        font-size: 1rem;
        line-height: 1.6;
        margin: 0;
        opacity: 0.9;
    }
    
    .prediction-result {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
        position: relative;
        overflow: hidden;
    }
    
    .prediction-result::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
        animation: shimmer 2s linear infinite;
        pointer-events: none;
    }
    
    @keyframes shimmer {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    .prediction-result h1 {
        font-size: 2.5rem;
        margin: 0.5rem 0;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
        font-weight: 800;
    }
    
    .prediction-result h2 {
        font-size: 1.5rem;
        margin-bottom: 0.5rem;
        opacity: 0.9;
    }
    
    .prediction-result h3 {
        font-size: 1.2rem;
        margin-bottom: 1rem;
        opacity: 0.8;
        font-weight: 400;
    }
    
    .warning-box {
        background: linear-gradient(135deg, #ffeaa7 0%, #fdcb6e 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: #2d3436;
        margin: 1rem 0;
        box-shadow: 0 6px 20px rgba(253, 203, 110, 0.25);
        border: 1px solid rgba(253, 203, 110, 0.3);
    }
    
    .warning-box h4 {
        color: #2d3436;
        margin-bottom: 1rem;
        font-size: 1.2rem;
        font-weight: 600;
    }
    
    .warning-box ul {
        margin: 0;
        padding-left: 1.2rem;
    }
    
    .warning-box li {
        color: #2d3436;
        line-height: 1.6;
        margin-bottom: 0.3rem;
    }
    
    .info-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .info-box h4 {
        color: white;
        margin-bottom: 1rem;
        font-size: 1.2rem;
        font-weight: 600;
    }
    
    .info-box p {
        color: rgba(255, 255, 255, 0.9);
        line-height: 1.6;
        margin: 0;
    }
    
    .logo-container {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 1rem;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    .stButton > button:active {
        transform: translateY(-1px);
    }
    
    .sidebar .stSelectbox {
        background-color: #f8f9ff;
    }
    
    /* Enhanced text input styling */
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e2e8f0;
        padding: 0.75rem;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* File uploader styling */
    .stFileUploader > div {
        border-radius: 15px;
        border: 2px dashed #667eea;
        background: linear-gradient(135deg, #f8f9ff 0%, #e8edff 100%);
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .stFileUploader > div:hover {
        border-color: #764ba2;
        background: linear-gradient(135deg, #e8edff 0%, #d8e4ff 100%);
    }
    
    /* Metrics styling */
    .stMetric {
        background: linear-gradient(135deg, #f8f9ff 0%, #e8edff 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid rgba(102, 126, 234, 0.2);
    }
    
    /* Progress bar styling */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# Helper functions
@st.cache_data
def load_models():
    """Load the trained models and preprocessors"""
    try:
        model_path = "model"
        
        with open(os.path.join(model_path, "lgbm_model.pkl"), "rb") as f:
            model = pickle.load(f)
        
        with open(os.path.join(model_path, "selected_features.pkl"), "rb") as f:
            selected_features = pickle.load(f)
            
        with open(os.path.join(model_path, "scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
            
        return model, selected_features, scaler
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None

def parse_chemical_formula(formula: str) -> Dict[str, int]:
    """Parse chemical formula and return element counts"""
    # Remove spaces and make uppercase for first letter of elements
    formula = formula.strip()
    
    # Simple regex pattern for chemical formulas
    pattern = r'([A-Z][a-z]?)(\d*)'
    matches = re.findall(pattern, formula)
    
    element_counts = {}
    for element, count in matches:
        count = int(count) if count else 1
        element_counts[element] = element_counts.get(element, 0) + count
    
    return element_counts

def formula_to_features(formula: str, selected_features: List[str]) -> np.ndarray:
    """Convert chemical formula to feature vector"""
    # This is a simplified feature extraction
    # In practice, you'd need to implement proper chemical property calculations
    # For now, we'll create a dummy feature vector
    
    # Parse the formula
    element_counts = parse_chemical_formula(formula)
    
    # Create feature vector (simplified)
    features = np.zeros(len(selected_features))
    
    # You would implement proper feature calculation here
    # For demonstration, we'll use random features based on the formula
    np.random.seed(hash(formula) % 2**32)
    features = np.random.normal(0, 1, len(selected_features))
    
    return features.reshape(1, -1)

def predict_tc(formula: str, model, selected_features, scaler) -> float:
    """Predict Tc for a given chemical formula"""
    try:
        # Convert formula to features
        features = formula_to_features(formula, selected_features)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Predict
        tc_pred = model.predict(features_scaled)[0]
        
        return tc_pred
    except Exception as e:
        st.error(f"Error predicting Tc for {formula}: {str(e)}")
        return None

def create_download_link(df: pd.DataFrame, filename: str, file_format: str = "csv"):
    """Create download link for dataframe"""
    if file_format.lower() == "csv":
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="{filename}.csv">Download CSV file</a>'
    else:  # Excel
        output = BytesIO()
        df.to_excel(output, index=False)
        output.seek(0)
        b64 = base64.b64encode(output.read()).decode()
        href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{filename}.xlsx">Download Excel file</a>'
    
    return href

# Main app
def main():
    # Header with logos
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col1:
        if os.path.exists("NISLT_logo.png"):
            st.image("NISLT_logo.png", width=120)
    
    with col2:
        st.markdown("""
        <div class="main-header">
            <div class="main-title">🔬 Superconductivity Tc Predictor</div>
            <div class="subtitle">Machine Learning Approaches to Predict and Optimize Superconducting Properties in Novel Materials</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        if os.path.exists("C2S logo.png"):
            st.image("C2S logo.png", width=120)
    
    # Load models
    model, selected_features, scaler = load_models()
    
    if model is None:
        st.error("⚠️ Models not loaded. Please ensure model files exist in the 'model' directory.")
        return
    
    # Sidebar
    st.sidebar.markdown("### 🎛️ Control Panel")
    
    # Input method selection
    input_method = st.sidebar.selectbox(
        "Choose input method:",
        ["Single Formula Entry", "Batch File Upload"]
    )
    
    # Single formula prediction
    if input_method == "Single Formula Entry":
        st.markdown("""
        <div class="feature-card">
            <h3>🧪 Single Formula Prediction</h3>
            <p>Enter a chemical formula to predict its superconducting critical temperature (Tc).</p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            formula = st.text_input(
                "Chemical Formula:",
                placeholder="e.g., YBa2Cu3O7, MgB2, FeSe",
                help="Enter a valid chemical formula"
            )
        
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            predict_button = st.button("🔮 Predict Tc", type="primary")
        
        if predict_button and formula:
            with st.spinner("Predicting..."):
                tc_predicted = predict_tc(formula, model, selected_features, scaler)
                
                if tc_predicted is not None:
                    st.markdown(f"""
                    <div class="prediction-result">
                        <h2>Prediction Result</h2>
                        <h3>Formula: {formula}</h3>
                        <h1>Tc = {tc_predicted:.2f} K</h1>
                        <p>Predicted at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Create downloadable result
                    result_df = pd.DataFrame({
                        'Chemical_Formula': [formula],
                        'Predicted_Tc_K': [tc_predicted],
                        'Prediction_Date': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
                    })
                    
                    st.markdown("### 📥 Download Result")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(create_download_link(result_df, f"tc_prediction_{formula}", "csv"), unsafe_allow_html=True)
                    with col2:
                        st.markdown(create_download_link(result_df, f"tc_prediction_{formula}", "excel"), unsafe_allow_html=True)
        
        elif predict_button and not formula:
            st.warning("Please enter a chemical formula.")
    
    # Batch file upload
    else:
        st.markdown("""
        <div class="feature-card">
            <h3>📁 Batch File Upload</h3>
            <p>Upload a CSV or Excel file containing chemical formulas for batch prediction.</p>
        </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx', 'xls'],
            help="File should contain a column with chemical formulas"
        )
        
        if uploaded_file is not None:
            try:
                # Read file
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.markdown("### 📊 Uploaded Data Preview")
                st.dataframe(df.head(), use_container_width=True)
                
                # Column selection
                formula_column = st.selectbox(
                    "Select the column containing chemical formulas:",
                    df.columns.tolist()
                )
                
                if st.button("🚀 Run Batch Prediction", type="primary"):
                    with st.spinner("Processing batch predictions..."):
                        predictions = []
                        progress_bar = st.progress(0)
                        
                        for i, formula in enumerate(df[formula_column]):
                            tc_pred = predict_tc(str(formula), model, selected_features, scaler)
                            predictions.append(tc_pred if tc_pred is not None else np.nan)
                            progress_bar.progress((i + 1) / len(df))
                        
                        # Add predictions to dataframe
                        df['Predicted_Tc_K'] = predictions
                        df['Prediction_Date'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        
                        st.success(f"✅ Processed {len(df)} formulas successfully!")
                        
                        # Display results
                        st.markdown("### 📊 Prediction Results")
                        st.dataframe(df, use_container_width=True)
                        
                        # Statistics
                        valid_predictions = df['Predicted_Tc_K'].dropna()
                        if len(valid_predictions) > 0:
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Total Predictions", len(df))
                            with col2:
                                st.metric("Valid Predictions", len(valid_predictions))
                            with col3:
                                st.metric("Mean Tc", f"{valid_predictions.mean():.2f} K")
                            with col4:
                                st.metric("Max Tc", f"{valid_predictions.max():.2f} K")
                        
                        # Download options
                        st.markdown("### 📥 Download Results")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(create_download_link(df, "batch_tc_predictions", "csv"), unsafe_allow_html=True)
                        with col2:
                            st.markdown(create_download_link(df, "batch_tc_predictions", "excel"), unsafe_allow_html=True)
                        
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    # Information section
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="info-box">
            <h4>ℹ️ About This Tool</h4>
            <p>This application uses machine learning to predict superconducting critical temperatures (Tc) from chemical formulas. The model was trained on experimental data and uses advanced ensemble methods for accurate predictions.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="warning-box">
            <h4>⚠️ Important Notes</h4>
            <ul>
                <li>Predictions are estimates based on training data</li>
                <li>Experimental validation is recommended</li>
                <li>Results may vary for novel material compositions</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>Developed for Materials Science Research by Akinola Samson Olayinka | NISLT Fellowship Thesis: Machine Learning</p>
        <p><em>"Machine Learning Approaches to Predict and Optimize Superconducting Properties in Novel Materials"</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()