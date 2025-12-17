import streamlit as st
from datetime import date
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import plotly.graph_objs as go

START = "2015-01-01"
TODAY = date.today().strftime("%Y-%m-%d")

st.title('Stock Forecast App with LSTM')

stocks = ('GOOG', 'AAPL', 'MSFT', 'GME')
selected_stock = st.selectbox('Select dataset for prediction', stocks)

n_years = st.slider('Years of prediction:', 1, 4)
future_days = n_years * 365

@st.cache
def load_data(ticker):
    data = yf.download(ticker, START, TODAY)
    data.reset_index(inplace=True)
    return data

data_load_state = st.text('Loading data...')
data = load_data(selected_stock)
data_load_state.text('Loading data... done!')

st.subheader('Raw data')
st.write(data.tail())

# Plot raw data
def plot_raw_data():
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Open'], name="stock_open"))
    fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name="stock_close"))
    fig.layout.update(title_text='Time Series data with Rangeslider', xaxis_rangeslider_visible=True)
    st.plotly_chart(fig)

plot_raw_data()

# Data preprocessing for LSTM
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data[['Close']])

train_data_len = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_data_len]
test_data = scaled_data[train_data_len - 60:]

# Creating training datasets
x_train, y_train = [], []
for i in range(60, len(train_data)):
    x_train.append(train_data[i-60:i, 0])
    y_train.append(train_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

# Building the LSTM model
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(Dropout(0.2))
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(units=25))
model.add(Dense(units=1))

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
model.fit(x_train, y_train, batch_size=1, epochs=5)

# Preparing test data
x_test = []
y_test = scaled_data[train_data_len:, :]
for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i, 0])

x_test = np.array(x_test)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

# Making predictions for the test set
predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)

# Plotting the results
train = data[:train_data_len]
valid = data[train_data_len:].copy()  # Copy the slice to avoid the warning
valid['Predictions'] = predictions

st.subheader('Prediction vs Real Stock Price')
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=train['Date'], y=train['Close'], mode='lines', name='Train Data'))
fig2.add_trace(go.Scatter(x=valid['Date'], y=valid['Close'], mode='lines', name='Real Price'))
fig2.add_trace(go.Scatter(x=valid['Date'], y=valid['Predictions'], mode='lines', name='Predicted Price'))
fig2.layout.update(title_text=f'{selected_stock} Stock Price Prediction', xaxis_rangeslider_visible=True)
st.plotly_chart(fig2)

st.write(valid.tail())
# Forecasting future values using the last 60 days of test data
forecast_input = test_data[-60:].reshape(1, 60, 1)

# Predicting future days
future_predictions = []
for i in range(future_days):
    next_pred = model.predict(forecast_input)
    future_predictions.append(next_pred[0, 0])
    
    # Update forecast input with the new predicted value for the next iteration
    forecast_input = np.append(forecast_input[:, 1:, :], np.reshape(next_pred, (1, 1, 1)), axis=1)

# Rescale future predictions to the original scale
future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

# Creating a dataframe for future predictions
last_date = data['Date'].values[-1]
future_dates = pd.date_range(last_date, periods=future_days + 1).tolist()[1:]

future_df = pd.DataFrame({'Date': future_dates, 'Predicted Price': future_predictions.flatten()})

st.subheader(f'Forecast for {n_years} years')
fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=valid['Date'], y=valid['Close'], mode='lines', name='Real Price'))
fig3.add_trace(go.Scatter(x=valid['Date'], y=valid['Predictions'], mode='lines', name='Predicted Price'))
fig3.add_trace(go.Scatter(x=future_df['Date'], y=future_df['Predicted Price'], mode='lines', name='Future Prediction'))
fig3.layout.update(title_text=f'{selected_stock} Future Stock Price Prediction', xaxis_rangeslider_visible=True)
st.plotly_chart(fig3)

st.write(future_df.tail())