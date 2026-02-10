import pandas as pd
import numpy as np
import datetime
# Removed yfinance as yf
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from GoogleNews import GoogleNews
import dateparser
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import os # Import os for environment variable

# Define paths for the model and scaler
MODEL_PATH = "models/cnn_lstm_model.h5"
SCALER_PATH = "models/scaler.pkl"
HISTORICAL_DATA_PATH = "models/historical_data.csv" # New path for static historical data

# Re-define LOOK_BACK and features, must be consistent with training
LOOK_BACK = 10
features = [
    'Open', 'Volume', 'Daily Return', 'Price Difference',
    'avg_news_sentiment', 'avg_tweet_sentiment',
    'Close_lag1', 'Volume_lag1', 'Close_MA5', 'Volume_MA5',
    'Daily_Return_MA5', 'Price_Difference_MA5', 'News_Sentiment_MA5', 'Tweet_Sentiment_MA5'
]

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

def get_vader_sentiment_score(text):
    if pd.isna(text) or not isinstance(text, str):
        return 0.0
    return analyzer.polarity_scores(text)['compound']

def predict_stock_price(ticker, prediction_date, open_price):
    if not isinstance(prediction_date, datetime.date):
        print("Error: prediction_date must be a datetime.date object.")
        return None

    # Load the saved model and scaler within the function's scope using relative paths
    try:
        cnn_lstm_model = load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model or scaler: {e}")

    # 1. Load historical data from a pre-saved CSV up to the day BEFORE prediction_date
    end_data_fetch_date = prediction_date - datetime.timedelta(days=1)
    start_data_fetch_date = end_data_fetch_date - datetime.timedelta(days=LOOK_BACK + 30) # Fetch enough data for look-back and MAs

    try:
        all_historical_data = pd.read_csv(HISTORICAL_DATA_PATH)
        all_historical_data['Date'] = pd.to_datetime(all_historical_data['Date']).dt.date # Ensure 'Date' column is datetime.date
        
        # Filter for the specific ticker and date range
        historical_data = all_historical_data[
            (all_historical_data['company'] == ticker) &
            (all_historical_data['Date'] >= start_data_fetch_date) &
            (all_historical_data['Date'] <= end_data_fetch_date)
        ].copy() # .copy() to avoid SettingWithCopyWarning

        if historical_data.empty:
            raise HTTPException(status_code=404, detail=f"No historical data found for {ticker} in the specified range from pre-loaded data.")

        historical_data = historical_data.sort_values(by='Date').reset_index(drop=True)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load or process historical data from '{HISTORICAL_DATA_PATH}': {e}")

    # 2. Fetch Google News sentiment for the relevant period
    # Fetch news for the prediction_date and a few days before for rolling sentiment
    news_fetch_start = historical_data['Date'].max() - datetime.timedelta(days=7) # Look back a week from last historical date
    news_fetch_end = prediction_date

    try:
        googlenews_instance = GoogleNews(lang='en', start=news_fetch_start.strftime('%Y-%m-%d'), end=news_fetch_end.strftime('%Y-%m-%d'))
        googlenews_instance.search(ticker)
        news_results = googlenews_instance.results()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch news from Google News: {e}")

    all_news_headlines_pred = []
    for item in news_results:
        all_news_headlines_pred.append({
            'company': ticker,
            'date': item['date'],
            'title': item['title'],
            'link': item['link']
        })

    news_df_pred = pd.DataFrame(all_news_headlines_pred)
    if not news_df_pred.empty:
        news_df_pred['sentiment_score'] = news_df_pred['title'].apply(get_vader_sentiment_score)
        news_df_pred['date'] = news_df_pred['date'].apply(lambda x: dateparser.parse(x) if pd.notna(x) else x)
        news_df_pred.dropna(subset=['date'], inplace=True)
        news_df_pred['date'] = news_df_pred['date'].dt.date
        daily_news_sentiment_pred = news_df_pred.groupby(['company', 'date'])['sentiment_score'].mean().reset_index()
        daily_news_sentiment_pred.rename(columns={'sentiment_score': 'avg_news_sentiment'}, inplace=True)
    else:
        daily_news_sentiment_pred = pd.DataFrame(columns=['company', 'date', 'avg_news_sentiment'])

    # 3. Prepare the new data point for prediction_date
    last_known_data = historical_data.iloc[-1]
    new_data_point = {
        'Date': prediction_date, # Use 'Date' to match historical_data column name
        'company': ticker,
        'Open': open_price,
        'High': open_price, # Use open_price as placeholder for High/Low for prediction day
        'Low': open_price,  # This will be refined when predicting 'Close'
        'Close': open_price, # This is the value we are trying to predict, but needed for feature generation
        'Volume': last_known_data['Volume'], # Use last known volume
    }
    new_data_point_df = pd.DataFrame([new_data_point])

    # Concatenate historical data with the new data point
    full_data = pd.concat([historical_data, new_data_point_df], ignore_index=True)

    # Merge news sentiment into the full_data
    full_data = pd.merge(full_data, daily_news_sentiment_pred, left_on=['company', 'Date'], right_on=['company', 'date'], how='left')
    full_data['avg_news_sentiment'] = full_data['avg_news_sentiment'].ffill().fillna(0)
    full_data.drop(columns=['date'], inplace=True) # Drop duplicate date column from merge
    full_data.rename(columns={'Date': 'date'}, inplace=True) # Rename 'Date' back to 'date' for consistency with features list

    # 4. Feature Engineering on the full_data (including the new data point)
    if 'Close' not in full_data.columns or 'Open' not in full_data.columns or 'Volume' not in full_data.columns:
        raise HTTPException(status_code=500, detail=f"Internal error: 'Close', 'Open', or 'Volume' column not found for {ticker} after merge. Columns: {full_data.columns.tolist()}")

    full_data['Daily Return'] = full_data['Close'].pct_change() * 100
    full_data['Price Difference'] = full_data['Close'] - full_data['Open']
    full_data['Close_lag1'] = full_data['Close'].shift(1)
    full_data['Volume_lag1'] = full_data['Volume'].shift(1)
    full_data['Close_MA5'] = full_data['Close'].rolling(window=5).mean()
    full_data['Volume_MA5'] = full_data['Volume'].rolling(window=5).mean()
    full_data['Daily_Return_MA5'] = full_data['Daily Return'].rolling(window=5).mean()
    full_data['Price_Difference_MA5'] = full_data['Price Difference'].rolling(window=5).mean()
    full_data['News_Sentiment_MA5'] = full_data['avg_news_sentiment'].rolling(window=5).mean()
    full_data['avg_tweet_sentiment'] = 0.0 # Placeholder, as live tweets are not fetched
    full_data['Tweet_Sentiment_MA5'] = 0.0 # Placeholder, as live tweets are not fetched

    # Drop rows with NaN values that result from rolling windows or lags
    full_data.dropna(inplace=True)

    if full_data.empty or len(full_data) < LOOK_BACK:
        raise HTTPException(status_code=400, detail=f"Not enough processed data for {LOOK_BACK} look-back window for {ticker} up to {prediction_date}.")

    # Extract the latest LOOK_BACK sequence for prediction
    latest_sequence_data = full_data[features].tail(LOOK_BACK)

    if latest_sequence_data.shape[0] != LOOK_BACK:
        raise HTTPException(status_code=500, detail=f"Error: Insufficient data to form a {LOOK_BACK}-step sequence for prediction. Need {LOOK_BACK} rows, got {latest_sequence_data.shape[0]}")

    # 5. Scale the features using the loaded scaler
    X_predict_reshaped = latest_sequence_data.values.reshape(-1, len(features))
    X_predict_scaled = scaler.transform(X_predict_reshaped)
    X_predict_cnn = X_predict_scaled.reshape(1, LOOK_BACK, len(features))

    # 6. Make prediction
    predicted_price = cnn_lstm_model.predict(X_predict_cnn)[0][0]

    return predicted_price


# Create a FastAPI application instance
app = FastAPI()

# Define a Pydantic RequestModel for incoming requests
class RequestModel(BaseModel):
    ticker: str
    prediction_date: str # Expecting 'YYYY-MM-DD'
    open_price: float

# Define the prediction endpoint
@app.post("/predict_stock_price")
async def predict_stock(request_data: RequestModel):
    try:
        prediction_date = datetime.datetime.strptime(request_data.prediction_date, '%Y-%m-%d').date()
        ticker = request_data.ticker.upper()
        open_price = request_data.open_price

        predicted_price_value = predict_stock_price(ticker, prediction_date, open_price)

        if predicted_price_value is None:
            raise HTTPException(status_code=500, detail="Prediction failed due to an unknown error.")

        return {"ticker": ticker, "prediction_date": request_data.prediction_date, "predicted_close_price": float(predicted_price_value)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid date format or open price: {e}. Please use YYYY-MM-DD for date and a number for open price.")
    except HTTPException as e:
        raise e # Re-raise HTTPExceptions generated by the predict_stock_price function
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

# Standard boilerplate to run the FastAPI app
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))