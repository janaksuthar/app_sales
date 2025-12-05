import streamlit as st
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('decision_tree_model.joblib')

st.title('Sales Prediction App')
st.write('Enter the details below to predict if sales are high or low.')

# Input fields for features
CompPrice = st.number_input('CompPrice', min_value=0, max_value=200, value=130)
Income = st.number_input('Income', min_value=0, max_value=120, value=70)
Advertising = st.number_input('Advertising', min_value=0, max_value=30, value=10)
Population = st.number_input('Population', min_value=0, max_value=500, value=300)
Price = st.number_input('Price', min_value=0, max_value=200, value=100)
ShelveLoc = st.selectbox('ShelveLoc', options=['Bad', 'Good', 'Medium'])
Age = st.number_input('Age', min_value=25, max_value=80, value=50)
Education = st.number_input('Education', min_value=10, max_value=20, value=12)
Urban = st.selectbox('Urban', options=['Yes', 'No'])
US = st.selectbox('US', options=['Yes', 'No'])

# Encode categorical features
def encode_categorical(value, mapping):
    return mapping[value]

shelveloc_mapping = {'Bad': 0, 'Good': 1, 'Medium': 2}
urban_mapping = {'Yes': 1, 'No': 0}
us_mapping = {'Yes': 1, 'No': 0}

ShelveLoc_encoded = encode_categorical(ShelveLoc, shelveloc_mapping)
Urban_encoded = encode_categorical(Urban, urban_mapping)
US_encoded = encode_categorical(US, us_mapping)

# Create a DataFrame for prediction
input_data = pd.DataFrame([[CompPrice, Income, Advertising, Population, Price, ShelveLoc_encoded, Age, Education, Urban_encoded, US_encoded]],
                          columns=['CompPrice', 'Income', 'Advertising', 'Population', 'Price', 'ShelveLoc', 'Age', 'Education', 'Urban', 'US'])

if st.button('Predict'):
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    st.subheader('Prediction Result:')
    if prediction[0] == 1:
        st.success('Sales are predicted to be High!')
    else:
        st.error('Sales are predicted to be Low!')
    
    st.write(f"Probability of Low Sales: {prediction_proba[0][0]:.2f}")
    st.write(f"Probability of High Sales: {prediction_proba[0][1]:.2f}")

st.markdown("""
--- 
### Feature Information:
- **CompPrice**: Price charged by competitor at each location
- **Income**: Community income level
- **Advertising**: Local advertising budget for company at each location
- **Population**: Population size in region (in thousands)
- **Price**: Price company charges for car seats at each location
- **ShelveLoc**: Quality of shelving location for car seats
- **Age**: Age level of each community
- **Education**: Education level at each community
- **Urban**: Whether the store is in an urban or rural location
- **US**: Whether the store is in the US or not
""")
