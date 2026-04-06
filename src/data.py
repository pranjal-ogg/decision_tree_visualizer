import streamlit as st
from sklearn.datasets import make_classification

@st.cache_data
def load_data(n_samples, noise):
    """Generates synthetic 2D classification dataset."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        flip_y=noise,
        class_sep=1.5,
        random_state=42
    )
    return X, y
