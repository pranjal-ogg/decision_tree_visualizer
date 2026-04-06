import streamlit as st

# Set page config FIRST before any local imports
st.set_page_config(page_title="Decision Tree Visualizer", layout="wide", initial_sidebar_state="expanded")

from src.data import load_data
from src.components import (
    render_data_splits, 
    render_impurity, 
    render_best_split, 
    render_tree_growth, 
    render_prediction_path, 
    render_overfitting, 
    render_pruning
)

def main():
    st.sidebar.title("🌳 Settings Board")
    
    # Store settings in session state
    if "n_samples" not in st.session_state:
        st.session_state.n_samples = 200
        st.session_state.noise_level = 0.05
        st.session_state.max_depth = 3
        st.session_state.min_samples_split = 2
        st.session_state.enable_pruning = False

    st.sidebar.header("1. Dataset Controls")
    st.session_state.n_samples = st.sidebar.slider("Number of samples", 50, 500, st.session_state.n_samples, 50)
    st.session_state.noise_level = st.sidebar.slider("Noise Level", 0.0, 0.5, st.session_state.noise_level, 0.05)
    
    st.sidebar.header("2. Model Parameters")
    st.session_state.max_depth = st.sidebar.slider("Max Depth", 1, 10, st.session_state.max_depth)
    st.session_state.min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, st.session_state.min_samples_split)
    st.session_state.enable_pruning = st.sidebar.toggle("Enable Pruning Demo", st.session_state.enable_pruning)
    
    # Navigation
    st.sidebar.markdown("---")
    view = st.sidebar.radio("📚 Education Modules:", [
        "1. Data & Splits",
        "2. Impurity",
        "3. Best Split",
        "4. Tree Growth",
        "5. Prediction Path",
        "6. Overfitting",
        "7. Noise & Pruning"
    ])
    
    st.title("🌳 Decision Tree Visualizer")
    st.markdown("Understand how decision trees work step-by-step through interactive visual modules.")
    
    # Load dataset
    X, y = load_data(st.session_state.n_samples, st.session_state.noise_level)
    
    st.markdown("---")
    # Route logic
    if "1" in view: render_data_splits(X, y)
    elif "2" in view: render_impurity(X, y)
    elif "3" in view: render_best_split(X, y)
    elif "4" in view: render_tree_growth(X, y, st.session_state.max_depth, st.session_state.min_samples_split)
    elif "5" in view: render_prediction_path(X, y, st.session_state.max_depth, st.session_state.min_samples_split)
    elif "6" in view: render_overfitting(X, y)
    elif "7" in view: render_pruning(X, y, st.session_state.max_depth, st.session_state.min_samples_split, st.session_state.enable_pruning)

if __name__ == "__main__":
    main()
