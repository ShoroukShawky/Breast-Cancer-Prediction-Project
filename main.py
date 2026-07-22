import streamlit as st 
from my_module import models
print("Loaded models.py from:", models.__file__, flush=True)

from my_module.models import predict 
st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🩺"
)

st.header(":blue[Welcome to my application Breast Cancer Prediction project]")
st.write("This is a simple web application built using Streamlit to demonstrate Breast Cancer prediction.")
st.write("The dataset contains measurements of breast tumors used to classify them as benign or malignant.")
st.caption("This app predicts whether the tumor is benign or malignant.")

from sklearn.datasets import load_breast_cancer
import pandas as pd 


bcn = load_breast_cancer()
df = pd.DataFrame(bcn.data, columns=bcn.feature_names)

if st.button("Show Breast Cancer Dataset"):
    st.write("Here is the Breast Cancer dataset:") 
    st.write(df) 


if st.button("Show Breast Cancer Dataset Summary"):
    st.write("Here is the summary of the Breast Cancer dataset:") 
    st.write(df.describe())




st.header("Breast Cancer Dataset Visualization") 
tab1, tab2, tab3 = st.tabs(["Line Chart", "Scatter Chart", "Bar Chart"])

with tab1:
  st.line_chart(df, x="mean radius", y="mean texture", use_container_width=True)
with tab2:
    st.scatter_chart(df, x="mean radius", y="mean texture", use_container_width=True)
with tab3:
    st.bar_chart(df, x="mean radius", y="mean texture", use_container_width=True)



st.header("🩺 Breast Cancer Prediction")

tab1, tab2, tab3 = st.tabs(["Mean Features", "Error Features", "Worst Features"])


mean_features = [
    ("Mean Radius", 0.0, 30.0, 10.0, 0.1),
    ("Mean Texture", 0.0, 40.0, 15.0, 0.1),
    ("Mean Perimeter", 0.0, 200.0, 80.0, 0.1),
    ("Mean Area", 0.0, 3000.0, 500.0, 1.0),
    ("Mean Smoothness", 0.0, 1.0, 0.10, 0.001),
    ("Mean Compactness", 0.0, 1.0, 0.10, 0.001),
    ("Mean Concavity", 0.0, 1.0, 0.10, 0.001),
    ("Mean Concave Points", 0.0, 1.0, 0.05, 0.001),
    ("Mean Symmetry", 0.0, 1.0, 0.20, 0.001),
    ("Mean Fractal Dimension", 0.0, 1.0, 0.06, 0.001),
]

with tab1:
    mean_vals = [
        st.slider(name, min_v, max_v, default, step=step, key=name)
        for name, min_v, max_v, default, step in mean_features
    ]

error_features = [
    ("Radius Error", 0.0, 5.0, 0.5, 0.01),
    ("Texture Error", 0.0, 5.0, 1.0, 0.01),
    ("Perimeter Error", 0.0, 50.0, 2.0, 0.1),
    ("Area Error", 0.0, 600.0, 20.0, 1.0),
    ("Smoothness Error", 0.0, 0.1, 0.01, 0.001),
    ("Compactness Error", 0.0, 0.2, 0.02, 0.001),
    ("Concavity Error", 0.0, 0.2, 0.02, 0.001),
    ("Concave Points Error", 0.0, 0.1, 0.01, 0.001),
    ("Symmetry Error", 0.0, 0.1, 0.02, 0.001),
    ("Fractal Dimension Error", 0.0, 0.1, 0.003, 0.0001),
]

with tab2:
    error_vals = [
        st.slider(name, min_v, max_v, default, step=step, key=name)
        for name, min_v, max_v, default, step in error_features
    ]

worst_features = [
    ("Worst Radius", 0.0, 40.0, 15.0, 0.1),
    ("Worst Texture", 0.0, 50.0, 25.0, 0.1),
    ("Worst Perimeter", 0.0, 300.0, 100.0, 0.1),
    ("Worst Area", 0.0, 5000.0, 700.0, 1.0),
    ("Worst Smoothness", 0.0, 1.0, 0.15, 0.001),
    ("Worst Compactness", 0.0, 2.0, 0.20, 0.001),
    ("Worst Concavity", 0.0, 2.0, 0.20, 0.001),
    ("Worst Concave Points", 0.0, 1.0, 0.10, 0.001),
    ("Worst Symmetry", 0.0, 1.0, 0.30, 0.001),
    ("Worst Fractal Dimension", 0.0, 1.0, 0.08, 0.001),
]

with tab3:
    worst_vals = [
        st.slider(name, min_v, max_v, default, step=step, key=name)
        for name, min_v, max_v, default, step in worst_features
    ]

if st.button("Predict", use_container_width=True):
    features = mean_vals + error_vals + worst_vals
    clean_features = [float(f) for f in features]
    result = predict(clean_features)

    if result.lower() == "benign":
        st.success(f"Prediction: {result}")
    else:
        st.error(f"Prediction: {result}")

   
