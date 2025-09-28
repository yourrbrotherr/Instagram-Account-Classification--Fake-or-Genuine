

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load the trained model and scaler
with open("rf_instagram_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


st.title("Instagram Account Classification")
st.subheader("Predict whether an Instagram account is Fake or Genuine")


st.sidebar.title("Input Options")
input_option = st.sidebar.radio("Select input type:", ["Manual Input", "Upload CSV"])

# Function to preprocess input data
def preprocess_input(df):
    return scaler.transform(df)


if input_option == "Manual Input":
    st.header("Enter account details:")

    profile_pic = st.number_input("Profile Pic (1=Yes, 0=No)", min_value=0, max_value=1, value=1)
    nums_length_username = st.number_input("Username Length", min_value=1, value=8)
    fullname_words = st.number_input("Fullname Words", min_value=1, value=2)
    nums_length_fullname = st.number_input("Fullname Character Count", min_value=1, value=10)
    name_equals_username = st.number_input("Name==Username (1=Yes, 0=No)", min_value=0, max_value=1, value=0)
    description_length = st.number_input("Bio/Description Length", min_value=0, value=50)
    external_url = st.number_input("External URL (1=Yes, 0=No)", min_value=0, max_value=1, value=0)
    private = st.number_input("Private Account (1=Yes, 0=No)", min_value=0, max_value=1, value=0)
    posts = st.number_input("Number of Posts", min_value=0, value=10)
    followers = st.number_input("Number of Followers", min_value=0, value=100)
    follows = st.number_input("Number of Accounts Followed", min_value=0, value=50)

    input_df = pd.DataFrame({
        'profile pic':[profile_pic],
        'nums/length username':[nums_length_username],
        'fullname words':[fullname_words],
        'nums/length fullname':[nums_length_fullname],
        'name==username':[name_equals_username],
        'description length':[description_length],
        'external URL':[external_url],
        'private':[private],
        '#posts':[posts],
        '#followers':[followers],
        '#follows':[follows]
    })

    if st.button("Predict"):
        X_scaled = preprocess_input(input_df)
        pred = model.predict(X_scaled)[0]
        st.success("Prediction: **Fake Account**" if pred==1 else "**Genuine Account**")


if input_option == "Upload CSV":
    st.header("Upload CSV file with account features")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Uploaded Data:")
        st.dataframe(df.head())

        if st.button("Predict for Uploaded CSV"):
            X_scaled = preprocess_input(df)
            preds = model.predict(X_scaled)
            df['prediction'] = np.where(preds==1, "Fake", "Genuine")
            st.write("Predictions:")
            st.dataframe(df)
            st.success("Prediction Completed!")

