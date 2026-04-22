import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# -----------------------------------------
# 1. Page Configuration & Title
# -----------------------------------------
st.set_page_config(page_title="Video Game Sales Predictor", layout="wide")
st.title("🎮 Video Game Global Sales Predictor")
st.write("""
This application uses a Machine Learning model (Random Forest) trained on historical video game sales data to predict the potential **Global Sales** (in millions) of a new game.
""")

# -----------------------------------------
# 2. Data Loading and Preprocessing Cache
# -----------------------------------------
@st.cache_data
def load_and_prepare_data():
    # Load dataset
    df = pd.read_csv('vgsales.csv')
    
    # Drop irrelevant columns (Rank, Name) and regional sales (Data Leakage)
    # We want to predict Global_Sales without knowing NA, EU, JP sales beforehand
    df = df.drop(columns=['Rank', 'Name', 'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales'])
    
    # Handle missing values
    df = df.dropna(subset=['Year', 'Publisher'])
    
    # Initialize Label Encoders
    le_platform = LabelEncoder()
    le_genre = LabelEncoder()
    le_publisher = LabelEncoder()
    
    # Fit and transform categorical data
    df['Platform_Encoded'] = le_platform.fit_transform(df['Platform'])
    df['Genre_Encoded'] = le_genre.fit_transform(df['Genre'])
    df['Publisher_Encoded'] = le_publisher.fit_transform(df['Publisher'])
    
    return df, le_platform, le_genre, le_publisher

df, le_platform, le_genre, le_publisher = load_and_prepare_data()

# -----------------------------------------
# 3. Model Training
# -----------------------------------------
@st.cache_resource
def train_model(data):
    features = ['Platform_Encoded', 'Year', 'Genre_Encoded', 'Publisher_Encoded']
    target = 'Global_Sales'
    
    X = data[features]
    y = data[target]
    
    # Train a Random Forest Regressor
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X, y)
    
    return model

model = train_model(df)

# -----------------------------------------
# 4. User Interface (Sidebar Inputs)
# -----------------------------------------
st.sidebar.header("Game Details Input")

# Create dropdowns and sliders using the original categorical classes
selected_platform = st.sidebar.selectbox("Platform", sorted(le_platform.classes_))
selected_genre = st.sidebar.selectbox("Genre", sorted(le_genre.classes_))

# Publishers are too many (500+), limit to Top 50 by game count to keep UI clean
top_publishers = df['Publisher'].value_counts().head(50).index.tolist()
selected_publisher = st.sidebar.selectbox("Publisher (Top 50)", sorted(top_publishers))

selected_year = st.sidebar.slider("Release Year", 
                                  min_value=int(df['Year'].min()), 
                                  max_value=2030, 
                                  value=2024, 
                                  step=1)

# -----------------------------------------
# 5. Prediction Logic
# -----------------------------------------
if st.sidebar.button("Predict Sales"):
    # Encode user inputs using the fitted label encoders
    try:
        platform_encoded = le_platform.transform([selected_platform])[0]
        genre_encoded = le_genre.transform([selected_genre])[0]
        publisher_encoded = le_publisher.transform([selected_publisher])[0]
        
        # Create input array for prediction
        input_data = np.array([[platform_encoded, selected_year, genre_encoded, publisher_encoded]])
        
        # Make Prediction
        prediction = model.predict(input_data)[0]
        
        st.success(f"### Predicted Global Sales: {prediction:.2f} Million Copies")
        
        # Show comparison against average
        avg_sales = df['Global_Sales'].mean()
        if prediction > avg_sales:
            st.info(f"📈 This game is predicted to perform **above average** (Average global sales: {avg_sales:.2f}M).")
        else:
            st.warning(f"📉 This game is predicted to perform **below average** (Average global sales: {avg_sales:.2f}M).")
            
    except Exception as e:
        st.error(f"Error making prediction: {e}")

# -----------------------------------------
# 6. Data Exploration Section
# -----------------------------------------
st.markdown("---")
st.subheader("Explore the Historical Dataset")
if st.checkbox("Show Raw Data"):
    st.dataframe(df[['Platform', 'Year', 'Genre', 'Publisher', 'Global_Sales']].head(50))

    # streamlit run vgsales.py