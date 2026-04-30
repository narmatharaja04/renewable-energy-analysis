import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.statespace.sarimax import SARIMAX

# -------------------------------
# CSS STYLING
# -------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef2f3, #dfe9f3);
}
h1 {
    text-align: center;
    color: #0b3c5d;
}
[data-testid="metric-container"] {
    background: white;
    border-radius: 12px;
    padding: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b3c5d, #1f6f8b);
}
section[data-testid="stSidebar"] * {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Renewable Energy Dashboard", layout="wide")

st.markdown("<h1>🌱 Renewable Energy Dashboard – India</h1>", unsafe_allow_html=True)

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_excel("project dataset.xlsx")
df['Date'] = pd.to_datetime(df['Date'])

# -------------------------------
# SIDEBAR FILTERS (DROPDOWN)
# -------------------------------
st.sidebar.header("🔍 Filters")

# ✅ State dropdown
states = sorted(df['State'].dropna().unique())
selected_state = st.sidebar.selectbox(
    "Select State",
    options=["All"] + states
)

# ✅ Energy source dropdown
sources = sorted(df['Variable'].dropna().unique())
selected_source = st.sidebar.selectbox(
    "Select Energy Source",
    options=["All"] + sources
)# -------------------------------
# STATE COMPARISON
# -------------------------------
st.sidebar.subheader("⚖️ Compare Two States")

states = sorted(df['State'].dropna().unique())

state_1 = st.sidebar.selectbox("Select State 1", states, key="s1")
state_2 = st.sidebar.selectbox("Select State 2", states, key="s2")
# -------------------------------
# APPLY FILTERS
# -------------------------------
filtered_df = df.copy()

# Apply state filter
if selected_state != "All":
    filtered_df = filtered_df[filtered_df['State'] == selected_state]

# Apply source filter
if selected_source != "All":
    filtered_df = filtered_df[filtered_df['Variable'] == selected_source]
    # -------------------------------
# PREPARE COMPARISON DATA
# -------------------------------
compare_states_df = df[df['State'].isin([state_1, state_2])].copy()

compare_states_df['Date'] = pd.to_datetime(compare_states_df['Date'])

compare_group = (
    compare_states_df
    .groupby(['Date', 'State'])['Value']
    .sum()
    .reset_index()
)
# -------------------------------
# ELECTRICITY DATA
# -------------------------------
electricity_df = filtered_df[
    (filtered_df['Category'] == 'Electricity generation') &
    (filtered_df['Subcategory'] == 'Fuel')
].copy()

monthly_df = (
    electricity_df.groupby('Date')['Value']
    .sum()
    .reset_index()
    .sort_values('Date')
)

monthly_df = monthly_df.rename(columns={'Date': 'ds', 'Value': 'y'})

# -------------------------------
# PROPHET (FULL DATA)
# -------------------------------
model = Prophet(yearly_seasonality=True)
model.fit(monthly_df)

future = model.make_future_dataframe(periods=12, freq='ME')
forecast = model.predict(future)

y_true = monthly_df['y']
y_pred = forecast.loc[:len(y_true)-1, 'yhat']

prophet_mae = mean_absolute_error(y_true, y_pred)
prophet_r2 = r2_score(y_true, y_pred)
prophet_mse = mean_squared_error(y_true, y_pred)

# -------------------------------
# MODEL COMPARISON
# -------------------------------
comparison_df = monthly_df.rename(columns={'ds': 'Date', 'y': 'Value'})

train_size = int(len(comparison_df)*0.8)
train = comparison_df[:train_size]
test = comparison_df[train_size:]

# Linear Regression
train['t'] = np.arange(len(train))
test['t'] = np.arange(len(train), len(train)+len(test))

lr = LinearRegression()
lr.fit(train[['t']], train['Value'])
lr_pred = lr.predict(test[['t']])

lr_mae = mean_absolute_error(test['Value'], lr_pred)
lr_r2 = r2_score(test['Value'], lr_pred)
lr_mse = mean_squared_error(test['Value'], lr_pred)

# SARIMA
sarima = SARIMAX(train.set_index('Date')['Value'],
                 order=(1,1,1),
                 seasonal_order=(1,1,1,12))
sarima_fit = sarima.fit()

sarima_pred = sarima_fit.predict(
    start=len(train),
    end=len(train)+len(test)-1
)

sarima_mae = mean_absolute_error(test['Value'], sarima_pred)
sarima_r2 = r2_score(test['Value'], sarima_pred)
sarima_mse = mean_squared_error(test['Value'], sarima_pred)

# Results table
results = pd.DataFrame({
    "Algorithm": ["Linear Regression", "SARIMA", "Prophet"],
    "MAE": [lr_mae, sarima_mae, prophet_mae],
    "MSE": [lr_mse, sarima_mse, prophet_mse],
    "R2 Score": [lr_r2, sarima_r2, prophet_r2]
})

st.subheader("📊 Model Comparison")
st.dataframe(results)

# -------------------------------
# CHARTS
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    fig1 = px.line(monthly_df, x='ds', y='y', title="Historical Trend")
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    fig2 = px.line(forecast, x='ds', y='yhat', title="Forecast")
    st.plotly_chart(fig2, use_container_width=True)

# -------------------------------
# DONUT CHART
# -------------------------------
st.subheader("🍩 State-wise Adoption")

fuel_df = filtered_df[filtered_df['Subcategory'].str.lower() == 'fuel']

state_agg = fuel_df.groupby('State')['Value'].sum().reset_index()

fig_donut = px.pie(state_agg, names='State', values='Value', hole=0.4)
st.plotly_chart(fig_donut, use_container_width=True)

# -------------------------------
# BAR CHART
# -------------------------------
st.subheader("📍 State-wise Bar Chart")

fig_bar = px.bar(state_agg, x='State', y='Value')
st.plotly_chart(fig_bar, use_container_width=True)
# -------------------------------
# LINE COMPARISON
# -------------------------------
st.subheader("📈 State Comparison Trend")

fig_compare_line = px.line(
    compare_group,
    x='Date',
    y='Value',
    color='State',
    title=f"{state_1} vs {state_2} Trend Comparison"
)

st.plotly_chart(fig_compare_line, use_container_width=True)
# -------------------------------
# TOTAL COMPARISON
# -------------------------------
st.subheader("📊 Total Comparison")

total_compare = (
    compare_states_df
    .groupby('State')['Value']
    .sum()
    .reset_index()
)

fig_compare_bar = px.bar(
    total_compare,
    x='State',
    y='Value',
    color='State',
    title="Total Renewable Adoption Comparison"
)

st.plotly_chart(fig_compare_bar, use_container_width=True)
# -------------------------------
# DIFFERENCE PERCENTAGE
# -------------------------------
st.subheader("📊 Difference Percentage")

# Total values
total_values = (
    compare_states_df
    .groupby('State')['Value']
    .sum()
)

val1 = total_values.get(state_1, 0)
val2 = total_values.get(state_2, 0)

# Avoid division by zero
if val2 != 0:
    diff_percent = ((val1 - val2) / val2) * 100
else:
    diff_percent = 0

# Display
colA, colB = st.columns(2)

with colA:
    st.metric(f"{state_1} Total", f"{val1:,.0f}")

with colB:
    st.metric(f"{state_2} Total", f"{val2:,.0f}")

# Highlight result
if diff_percent > 0:
    st.success(f"📈 {state_1} is {diff_percent:.2f}% higher than {state_2}")
elif diff_percent < 0:
    st.error(f"📉 {state_1} is {abs(diff_percent):.2f}% lower than {state_2}")
else:
    st.info("Both states have equal values")
# -------------------------------
# CAPACITY vs ELECTRICITY GRAPH
# -------------------------------
st.subheader("⚡ Capacity vs Electricity Generation")

# Capacity data
capacity_df = filtered_df[
    filtered_df['Category'] == 'Capacity'
].copy()

capacity_df['Date'] = pd.to_datetime(capacity_df['Date'])

cap_group = (
    capacity_df.groupby('Date')['Value']
    .sum()
    .reset_index()
)
cap_group['Type'] = 'Capacity'

# Electricity data
elec_group = (
    electricity_df.groupby('Date')['Value']
    .sum()
    .reset_index()
)
elec_group['Type'] = 'Electricity Generation'

# Combine both
compare_df = pd.concat([cap_group, elec_group], ignore_index=True)

# Plot
fig_compare = px.line(
    compare_df,
    x='Date',
    y='Value',
    color='Type',
    title="Installed Capacity vs Electricity Generation Over Time"
)

st.plotly_chart(fig_compare, use_container_width=True)

# -------------------------------
# PERFORMANCE
# -------------------------------
st.subheader("🏆 Model Performance")

col3, col4, col5 = st.columns(3)

with col3:
    st.metric("MAE", f"{prophet_mae:.2f}")

with col4:
    st.metric("MSE", f"{prophet_mse:.2f}")

with col5:
    st.metric("R²", f"{prophet_r2:.3f}")

st.success(f"Model explains {prophet_r2*100:.1f}% of variance in data")
