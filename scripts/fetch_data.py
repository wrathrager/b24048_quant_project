import yfinance as yf

nifty = yf.download("^NSEI", start="2010-01-01", end="2025-01-01")
nifty.to_csv("data/raw/nifty50.csv")
btc = yf.download("BTC-USD", start="2015-01-01", end="2025-01-01")
btc.to_csv("data/raw/btc.csv")
import pandas as pd

url = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/Datasets/yield.csv"
yc = pd.read_csv(url)
yc.to_csv("data/raw/yield_curve.csv", index=False)