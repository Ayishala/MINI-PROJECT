import streamlit as st
import joblib

model = joblib.load('sentiment_model')

st.title('Sentiment Analysis')
ip = st.text_input('Enter text:')
if st.button('Predict'):
    op = model.predict([ip])
    result = op[0]
    if result == 'positive':
        st.success(f'Sentiment: {result.upper()}')
    else:
        st.error(f'Sentiment: {result.upper()}')
