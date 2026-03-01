import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Page settings
st.set_page_config(page_title="Sales Forecasting System", layout="centered")

# Title
st.title("📊 Sales Forecasting System Using Machine Learning")
st.write("""
This system predicts future sales based on historical data.
It analyzes past trends, seasonal patterns, and demand changes to
support business decision-making.
""")

# Step 1: Upload dataset
st.header("📁 Upload Historical Sales Data (CSV)")
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:

    # Load data
    data = pd.read_csv(uploaded_file)

    st.subheader("🔍 Dataset Preview")
    st.dataframe(data.head())

    # Check required columns
    if "Month" not in data.columns or "Sales" not in data.columns:
        st.error("CSV must contain 'Month' and 'Sales' columns.")
    else:
        # Step 2: Prepare data
        X = data[["Month"]]
        y = data["Sales"]

        # Step 3: Train ML Model
        model = LinearRegression()
        model.fit(X, y)

        # Step 4: Forecasting
        st.header("🔮 Sales Prediction")

        future_month = st.number_input(
            "Enter future month to predict sales",
            min_value=int(data["Month"].max()) + 1,
            step=1
        )

        predicted_sales = model.predict([[future_month]])[0]

        st.success(f"📈 Predicted Sales for Month {future_month}: {predicted_sales:.2f}")

        # Step 5: Trend Analysis
        st.header("📉 Trend Analysis")
        trend = model.coef_[0]

        if trend < 0:
            st.error("⚠ Sales Trend: Declining")

            st.subheader("🚨 Low Performance Alert")
            st.write("Sales are trending downward based on historical analysis.")

            st.subheader("💡 Optimization Strategies")
            st.markdown("""
            - Improve marketing and promotions  
            - Adjust pricing strategy  
            - Analyze customer demand  
            - Enhance product quality  
            """)
        else:
            st.success("✅ Sales Trend: Growing")

            st.subheader("📊 Growth Forecast Report")
            st.write("Sales are expected to grow in upcoming periods.")

            st.subheader("🎉 Positive Growth Message")
            st.write("Maintain current business strategies for continued growth.")

        # Step 6: Visualization
        st.header("📈 Sales Forecast Visualization")

        future_range = np.arange(1, future_month + 1).reshape(-1, 1)
        predictions = model.predict(future_range)

        plt.figure(figsize=(8, 5))
        sns.scatterplot(x=data["Month"], y=data["Sales"], label="Actual Sales")
        plt.plot(future_range, predictions, color="red", label="Forecast Trend")
        plt.xlabel("Month")
        plt.ylabel("Sales")
        plt.legend()
        st.pyplot(plt)

        # Final output
        st.header("✅ Final Results")
        st.write("Sales forecasting and analysis completed successfully.")

else:
    st.info("👆 Please upload a CSV file to start forecasting.")