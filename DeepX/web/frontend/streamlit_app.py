import streamlit as st
import requests
import json

# Backend API URL
API_URL = "http://localhost:8000"  # Adjust if deployed

st.title("DeepX - Aspect-Based Sentiment Analysis")
st.markdown("Analyze sentiments for different aspects in Arabic/English reviews.")

# Input fields
review_text = st.text_area("Enter Review Text", height=100)
business_category = st.selectbox("Business Category", ["مطعم", "كافيه", "صيدلية", "Other"])  # Default categories

if st.button("Analyze Sentiment"):
    if review_text.strip():
        # Prepare payload
        payload = {
            "review_text": review_text,
            "business_category": business_category
        }
        
        try:
            # Call API
            response = requests.post(f"{API_URL}/predict", json=payload)
            if response.status_code == 200:
                result = response.json()
                st.success("Analysis Complete!")
                
                # Display results
                st.subheader("Aspect Sentiments:")
                aspects = result.get("aspects", {})
                for aspect, sentiment in aspects.items():
                    color = {"positive": "green", "negative": "red", "neutral": "gray"}.get(sentiment, "black")
                    st.markdown(f"**{aspect.capitalize()}:** <span style='color:{color}'>{sentiment}</span>", unsafe_allow_html=True)
            else:
                st.error("Error in analysis. Please try again.")
        except requests.exceptions.RequestException as e:
            st.error(f"Failed to connect to API: {e}")
    else:
        st.warning("Please enter review text.")

# Display supported aspects
st.subheader("Supported Aspects")
try:
    response = requests.get(f"{API_URL}/aspects")
    if response.status_code == 200:
        aspects = response.json().get("aspects", [])
        st.write(", ".join(aspects))
except:
    st.write("food, service, ambiance, price, delivery")