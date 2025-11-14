# 1.Introduction and setup

Short text: what the notebook does (single-stock predictive model with CAPM, FF3, behavioral + regime, OOS test, diagnostics).

## 1.1 Libraries and project configuration


```python
# Load libraries and set global options :

import io  # for handling text files coming from the website queries
import re  # to search and extract patterns in text
# (we use re to find only the lines that look like “202501” in the Ken French file)
import zipfile  # for extracting zip files (Ken French data comes as zip)
from urllib.parse import quote_plus  # for URL encoding (used to encode Stooq URL query)
import matplotlib.pyplot as plt  # for plotting charts and graphs

# Core libraries for data and numerical computing
import numpy as np  # for numerical calculations and linear algebra
import pandas as pd  # for data manipulation and analysis
import requests  # HTTP library to fetch data from web (Stooq API, FRED API, Ken French website)

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# statsmodels is preferred for OLS (p-values, robust covariance, confidence intervals). If missing, we use automatically NumPy
try:
    import statsmodels.api as sm  # for OLS regression and statistical tests
    import statsmodels.formula.api as smf  # (imported for completeness, not used directly)

    HAS_STATSMODELS = True
except Exception as e:
    print("statsmodels not available -> will use NumPy for regression")
    HAS_STATSMODELS = False

from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import acorr_ljungbox, het_white
from statsmodels.graphics.gofplots import qqplot
```

## 1.2 Global Parameters: Ticker and Date Range


```python
# Define ticker, sample period.
        # Note: END date is capped by the end of the current month, to avoid requesting future data (not available)

TICKER = "AAPL"

START = "2016-01-01"
END_FIXED = "2025-12-31"


# We cap END at the current month-end
TODAY = pd.Timestamp.today().to_period('M').to_timestamp('M')
END = min(pd.to_datetime(END_FIXED), TODAY)
```

# 2. Data Download Functions
all functions that talk to Stooq, FRED, Ken French and the date filter / alignment

## 2.1 HTTP Download Helper

Function created to download data with retries and timeouts (used by all fetchers)


```python
# Timeout configuration for all data sources
# (takes into account that french library is slower to respond)
TIMEOUTS = {"stooq": 30, "fred": 30, "ken_french": 60, }

# Retry when a website issue arise
#   -> it prevents the entire data collection from failing
_RETRY = Retry( total=3,  # max 3 retry
    backoff_factor=0.5,  # time to wait between retries
    status_forcelist=(429, 500, 502, 503, 504),
    # Retry if the request returns one of these "http status code"s:
        # 429 = Too many requests
        # 500 = Internal Server Error
        # 502 = Bad Gateway
        # 503 = Service Unavailable
        # 504 = Gateway Timeout
    allowed_methods=frozenset(["GET"]),  # Only retry get requests
    raise_on_status=False,
)

# Create a session that is able to support _RETRY
_SESSION = requests.Session()
_SESSION.mount("http://", HTTPAdapter(max_retries=_RETRY))  #http
_SESSION.mount("https://", HTTPAdapter(max_retries=_RETRY))  #https


# Create a function to standardize website requests with
#   - automatic retries
#   - and timeout based on the data source

def http_get(url: str, timeout_key: str) -> requests.Response:
    """
    Args:
        url to fetch
        timeout_key: Key to lookup the appropriate timeout in "TIMEOUTS"

    Returns:
        resp: requested website object

    Raises:
        RuntimeError: if request failure + display what went wrong
    """

    # Look in TIMEOUTS the timeout axciciated with this endpoint, 30s if not found
    timeout = TIMEOUTS.get(timeout_key, 30)

    try:
        # Make the GET request using the configured session
        resp = _SESSION.get(url, timeout=timeout)
        resp.raise_for_status()

        return resp

    except requests.exceptions.Timeout as e:  # longer than timeout
        raise RuntimeError(f"Timeout when fetching {url} (>{timeout}s)") from e

    except requests.exceptions.HTTPError as e:  # error status code
        # Extract the status code and put in the error message
        code = getattr(e.response, "status_code", "unknown")
        raise RuntimeError(f"HTTP {code} when fetching {url}") from e

    except requests.exceptions.RequestException as e:  # other errors
        raise RuntimeError(f"Network error when fetching {url}: {e}") from e
```

## 2.2 Stock Prices from Stooq
Ticker translator and stock price fetcher from Stooq (daily → monthly last trading day)


```python
# ----------------------
# TICKER TRANSLATOR: Converts user tickers to Stooq format.
# ----------------------
def _stooq_symbol(ticker: str) -> str:
    """
    Args:ticker: User input TICKER
    Returns: Stooq-formatted ticker symbol
    """
    t = ticker.strip()  # Remove spaces from the input

    # Special cases: we create a dictionary of symbols linked with Stooq versions
    index_overrides = {"^GSPC": "^spx", "^VIX": "^vix"}

    # Check if the ticker is one of the special list :  index_overrides (upper case to match it)
    if t.upper() in index_overrides:
        return index_overrides[t.upper()]

    # If ticker already has a country suffix (.us, .de) or is an index (^),
    # just convert to lowercase and return it
    if "." in t or t.startswith("^"):
        return t.lower()

    # Default case: Regular stock ticker
    # Add .us suffix for US stocks and convert to lowercase
    return f"{t.lower()}.us"
```


```python

# ----------------------
# STOCK PRICE FETCHER: Downloads historical stock prices from Stooq.
# ----------------------
def _fetch_stooq(ticker):
    """
    Stooq provides stock price data. This function:
    1. Builds the download URL
    2. Downloads the CSV file
    3. Validates that we got real data (not an error page)
    4. Converts daily prices to monthly (last trading day)
    5. Filters to requested date range

    Args: ticker: Stock ticker symbol
    Returns:DataFrame with monthly closing prices
    """
    # Step 1: Convert ticker to Stooq format
    symbol = _stooq_symbol(ticker)

    # Step 2: Build the URL
    #       quote_plus() converts special characters for URLs (e.g., spaces become %20)
    #       &i=m for monthly data
    url = f"https://stooq.com/q/d/l/?s={quote_plus(symbol)}&i=m"
    print(f"[Stooq] Fetching {ticker} as {symbol} ...")

    try:
        # Step 3: Download the data
        #       we use our http_get function so the request will retry and timeout automatically
        resp = http_get(url, "stooq")

        # Step 4: Check if we got CSV or an error page
        #   Stooq returns HTML error pages when a ticker doesn't exist
        #   CSV files never start with "<", HTML files do
        text = resp.text
        if text.lstrip().startswith("<"):
            raise ValueError(f"Stooq returned HTML for {ticker} ({symbol})")

        # Step 5: Parse the CSV text into panda DataFrame
        #   io.StringIO() wraps the text so pandas can read it like a file
        df = pd.read_csv(io.StringIO(text))

        # Step 6: Validate the dataset downloaded
        required_cols = {"Date", "Open", "High", "Low", "Close"}

        #   we clean every column c in the CSV .strip() -> remove spaces .title() -> capitalize first letter
        got = {c.strip().title() for c in df.columns}

        if not required_cols.issubset(got):  # Are all required columns inside the CSV? no, error
            raise ValueError(f"Stooq CSV missing expected columns. We got {got}")

        # Step 7: Clean up column names - make them all lowercase for consistency
        df.columns = [c.strip().lower() for c in df.columns]

        # Step 8: Convert date strings to proper datetime objects
        # errors="coerce" means "if you can't parse a date, set it to NaN"
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        # Drop any rows where date parsing failed, then sort by date
        df = df.dropna(subset=["date"]).sort_values("date")

        # Step 9: CONVERT DAILY TO MONTHLY
        # We want the last trading day of each month
        # .to_period("M") groups by month, .to_timestamp("M") converts back to month-end dates
        df["Date"] = df["date"].dt.to_period("M").dt.to_timestamp("M")

        # Group by month and take the last row (last trading day)
        # We only keep the Close price column (that's all we need)
        monthly = df.groupby("Date").last().rename(columns={"close": "Close"})[["Close"]]

        # Add a column with the original ticker for reference
        monthly["Ticker"] = ticker.upper()

        # Step 10: Filter to requested date range and return
        return _apply_date_filter(monthly)

    except Exception as e:
        # If anything goes wrong, wrap the error with context
        # This tells us exactly which ticker and source failed
        raise ValueError(f"[Stooq] Failed to fetch/parse {ticker} ({symbol}): {e}") from e
```

## 2.3 Economic Indicators from FRED
Fetch and clean monthly economic data from FRED


```python

# ECONOMIC DATA FETCHER: Downloads economic indicators from FRED.
def _fetch_fred(series_id):
    """
    Args:series_id: FRED series ID (ex: "UMCSENT" for consumer sentiment)
    Returns:panda Series with monthly economic data
    """
    # Step 1: Build the URL
    #       FRED provides a simple CSV download API
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

    # Print progress message
    print(f"[FRED] Fetching {series_id} data...")

    try:
        # Step 2: Download the data with our custom request function (retries & timeouts) + convert into text
        resp = http_get(url, "fred")
        text = resp.text

        # Step 3: Check if we got data or an error page
        #       error if it starts with "<" (FRED returns HTML error pages that starts with <) or empty
        if text.strip() == "" or text.lstrip().startswith("<"):
            raise ValueError(f"FRED returned empty/HTML for {series_id}")

        # Step 4: Parse the CSV
        df = pd.read_csv(io.StringIO(text))

        # Step 5: Handle different column name formats
        #       Some FRED series use "observation_date" -> Standardize to "DATE"
        if "observation_date" in df.columns:
            df = df.rename(columns={"observation_date": "DATE"})

        # Step 6: Check if expected columns exist
        if "DATE" not in df.columns or series_id not in df.columns:
            raise ValueError(f"FRED CSV missing DATE or {series_id} column")

        # Step 7: Convert dates and values types and replace errors & missing values by NaT/NaN (coerce)
        #        FRED uses "." for missing values

        #       date strings -> datetime objects (timestamp)
        df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
        #        strings -> floats
        df[series_id] = pd.to_numeric(df[series_id].replace(".", np.nan), errors="coerce")

        # Step 8: Convert to monthly frequency
        #        Extract only the series we want, and index it with DATE
        series = df.set_index("DATE")[series_id]

        #       Convert to month-end timestamps
        series.index = series.index.to_period("M").to_timestamp("M")

        #       If multiple observations in the same month -> keep the last one
        series = series.groupby(series.index).last()

        # Step 9: handle missing months
        series = series.asfreq("ME")  # month-end index with every month even if no data at that time
        series = series.ffill()  # Forward-fill: we use last known value to fill data missing in month
        series.name = series_id

        # Step 10: Filter to date and return
        return _apply_date_filter(series)

    except Exception as e:
        raise ValueError(f"[FRED] Failed to fetch {series_id}: {e}") from e


```

## 2.4 Fama–French factors from Ken French website
- Download and parse FamaFrench 3 factors + Momentum
    - ZIP -> CSV,
    - YYYYMM -> month-end,
    - % -> decimals


```python

# FAMA-FRENCH 3-FACTOR FETCHER: Downloads factor data

def _fetch_ff3():
    """
    This fetches the Fama-French model data:
    - Mkt-RF: Market return minus risk-free rate
    - SMB: Small minus Big (size effect)
    - HML: High minus Low book-to-market (value effect)
    - RF: Risk-free rate

    Returns:
        DataFrame with monthly factor returns as decimals (not percentages)
    """
    # Step 1: URL for the ZIP file on Ken French's website
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"

    print("[FF3] Fetching data...")

    try:
        # Step 2: Download the Fama–French dataset (ZIP file) with custom request function (retries & timeouts)
        resp = http_get(url, "ken_french")

        # Step 3: Extract the CSV from the ZIP
        #       wrap it in BytesIO (ZIP are binary)
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            # Get the first (and usually only) file in the ZIP
            fname = zf.namelist()[0]
            # Read the file inside the ZIP + decode to covert bytes to string using UTF-8
            text = zf.read(fname).decode("utf-8", errors="ignore")

        # Step 4: parse the file format
        #   Ken French files follow this pattern: data rows start with 6 digits (= dates like 202301)
        #   we create a list of lines -> we keep only those start with optional spaces ^\s* and exactly 6 digits \d{6}
        data_lines = [ln for ln in text.splitlines() if re.match(r"^\s*\d{6}", ln)]

        # after this, we should obtain a list of data rows, if not : error
        if not data_lines:
            raise ValueError("No YYYYMM rows found in FF3 file (format changed?)")

        # Step 5: Build a CSV
        #   create the first row with factors (headers) + add 1 new line \n
        #   add the data_lines rows from the new line
        csv_data = "Date,Mkt-RF,SMB,HML,RF\n" + "\n".join(data_lines)

        # Parse into a dataframe
        ff_df = pd.read_csv(io.StringIO(csv_data))

        # Step 6: Convert YYYYMM
        #   format="%Y%m" = YYYYMM format
        ff_df["Date"] = pd.to_datetime(ff_df["Date"].astype(str), format="%Y%m")

        #   index ff_df to ["Date"] converted to period then ME
        ff_df.index = ff_df["Date"].dt.to_period("M").dt.to_timestamp("M")

        # Drop the Date column
        ff_df = ff_df.drop(columns=["Date"])

        # Step 7: Convert returns to decimals (file uses percentage)
        for col in ff_df.columns:
            ff_df[col] = pd.to_numeric(ff_df[col], errors="coerce") / 100.0

        # Step 8: Filter to date and return
        return _apply_date_filter(ff_df)

    except Exception as e:
        raise ValueError(f"[FF3] failed to fetch factors: {e}") from e

```


```python


#   MOMENTUM FACTOR FETCHER: Downloads the Fama-French momentum factor.

def _fetch_ff_mom():
    """
    Returns: DataFrame with monthly momentum factor returns (as decimals)
    """
    # Step 1: URL for the momentum ZIP file
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"

    print("[MOM] Fetching Fama-French Momentum factor...")

    try:
        # Steps 2-8: Same process as _fetch_ff3()
        # Download ZIP, extract CSV, parse, convert
        resp = http_get(url, "ken_french")

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            fname = zf.namelist()[0]
            text = zf.read(fname).decode("utf-8", errors="ignore")

        # Filter to only YYYYMM rows
        data_lines = [ln for ln in text.splitlines() if re.match(r"^\s*\d{6}", ln)]
        if not data_lines:
            raise ValueError("No YYYYMM rows found in FF MOM file (format changed?)")

        # Build CSV with header
        csv_data = "Date,MOM\n" + "\n".join(data_lines)

        df = pd.read_csv(io.StringIO(csv_data))
        df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m")
        df.index = df["Date"].dt.to_period("M").dt.to_timestamp("M")
        df = df.drop(columns=["Date"])

        # Convert percentage to decimal
        df["MOM"] = pd.to_numeric(df["MOM"], errors="coerce") / 100.0

        return _apply_date_filter(df)

    except Exception as e:
        raise ValueError(f"[KenFrench MOM] Failed to fetch/parse momentum: {e}") from e


```

## 2.5 Apply date filter + No look ahead alignment
- Helper to filter by date range
- and align data series to a specific calendar without look-ahead bias



```python
#   DATE FILTER: Keeps only rows within the specified date range.

def _apply_date_filter(data):
    """
    helper function used by all fetcher functiuns

    Args:
        data: DataFrame or Series with a DatetimeIndex
        START (user input)
        End (user input)

    Returns:
        Filtered data
    """
    start_dt = pd.to_datetime(START).to_period('M').to_timestamp('M')
    end_dt = pd.to_datetime(END).to_period('M').to_timestamp('M')
    # keep rows where index is between start_dt and end_dt
    return data.loc[(data.index >= start_dt) & (data.index <= end_dt)]
```


```python
#    ALIGN FUNCTION: Aligns data datetime
#       We need each data point to be aligned with stock returns month end date
#       but we have irregular source data (sentiment published quarterly)
#       no use src.reindex(cal).ffill() -> look ahead bc Fills into the future

def align_monthly_no_lookahead(src: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    # Sort source series by date to ensure correct time order
    src = src.sort_index()

    # Reindex on the union of calendar dates and source dates,
    # then forward-fill to carry last known value over gaps
    tmp = src.reindex(cal.union(src.index)).ffill()

    # Keep only the calendar dates (monthly stock return dates)
    out = tmp.reindex(cal)

    # For dates strictly after the last real source observation,
    # remove forward-filled values (no future information allowed)
    out[cal > src.index.max()] = np.nan

    # Return series aligned to calendar with no look-ahead bias
    return out
```

## 2.6 Router function
- given : (source, series_id, start, end)
- it will call the fetcher associated (Stooq, FRED, FF3, MOM)


```python
# ----------------------
# ROUTER FUNCTION: Directs data requests to the appropriate specialized fetcher.
# ----------------------
def fetch_monthly_data(source, series_id, start=None, end=None):
    """
    This is like a receptionist that routes your call to the right department.
    You tell it WHAT you want (source) and WHICH ONE (series_id), and it
    calls the right function to get it.

    Args:
        source: Which website to fetch from ('stooq', 'fred', 'ff3', 'ff_mom')
        series_id: What to fetch (ticker symbol for stocks, series ID for FRED, None for factors)

    Returns:
        DataFrame  with monthly data
    """
    # Route to the appropriate fetcher based on source
    if source == 'stooq':
        return _fetch_stooq(series_id)
    elif source == 'fred':
        return _fetch_fred(series_id)
    elif source == 'ff3':
        return _fetch_ff3()
    elif source == 'ff_mom':
        return _fetch_ff_mom()
    else:
        # raise error if source doesn't match any source
        raise ValueError("Unknown source: use 'stooq', 'fred', 'ff3', or 'ff_mom'.")
```

# 3. Dataset construction
## 3.1 Monthly Prices and Returns
- Fetch monthly stock prices,
- compute monthly returns,
- and define the calendar factors will be aligned to


```python
print("Fetching data...")

# download monthly close prices
# and rename the close row by to the ticker name
prices_stock = fetch_monthly_data('stooq', TICKER, START, END)[['Close']].rename(columns={'Close': TICKER})

# remove duplicate month end data
    # ~ means not -> ~duplicated() = not duplicated = unique rows only
prices = prices_stock.loc[~prices_stock.index.duplicated(keep='last')].copy()
```

    Fetching data...
    [Stooq] Fetching AAPL as aapl.us ...



```python
# compute monthly percentage returns
    # drop first row -> will be full of with NaN because no return could be calculated for the first date (no prior month)
returns = prices.pct_change().dropna()

# create a calendar that contains only months with a stock return
cal = returns.index
```

## 3.2 Align sentiment, FF3 and momentum to the Stock returns Calendar

- Align UMCSENT FF3 and Momentum
- to the stock’s monthly calendar
- without look-ahead


```python
# 4) Sentiment alignment
# -> get the raw monthly sentiment series from FRED (UMCSENT)
sentiment_raw = fetch_monthly_data('fred', 'UMCSENT', START, END)
sentiment = align_monthly_no_lookahead(sentiment_raw, cal)
# -> align sentiment to the stock calendar -> permits to avoid look ahead


# 5) FF3 (RF, Mkt_RF, SMB, HML) alignment

ff3_raw = fetch_monthly_data('ff3', None, START, END)
# -> download Fama–French 3-factor data (and RF) at monthly frequency

ff3_raw.columns = [c.replace('-', '_') for c in ff3_raw.columns]
# -> Clean column names (replace hyphens with underscores for Python)

ff3 = ff3_raw.apply(lambda s: align_monthly_no_lookahead(s, cal))
# -> align all four columns to our calendar (apply function to each column)


# 6) FF Momentum (MOM) alignment
mom_raw = fetch_monthly_data('ff_mom', None, START, END)['MOM']
mom = align_monthly_no_lookahead(mom_raw, cal)
# -> align momentum to the stock calendar with no look-ahead
```

    [FRED] Fetching UMCSENT data...
    [FF3] Fetching data...
    [MOM] Fetching Fama-French Momentum factor...


## 3.3 Unified data table & derived variables computation

- Build the final monthly dataset:
    - returns
    - FF3
    - mom
    - sentiment (raw and standardized)
    - lags and high-sentiment regime indicator



```python
# Construct dataframe indexed on calendar (ensures month-end dates)

data = pd.DataFrame(index=cal)

# Add to the dataframe:
data['Ret_stock'] = returns[TICKER]  # Stock return (monthly %)
data['Mkt_RF'] = ff3['Mkt_RF']  # Market risk premium
data['RF'] = ff3['RF']  # Risk-free rate

data['SMB'] = ff3['SMB']  # size factor (small-big)
data['HML'] = ff3['HML']  # value factor (high-low)
data['MOM'] = mom  # momentum factor

data['Sentiment'] = sentiment  # consumer sentiment index

# Add derived variables to the dataframe :

data['Excess_stock'] = data['Ret_stock'] - data['RF'] # stock return - rf rate
data['Sentiment_lag1'] = data['Sentiment'].shift(1)
    # -> compute senttiment with last month’s sentiment (lagged)
```


```python
# convertion to float needed for next calculations (error otherwise)
sent = data['Sentiment'].astype(float)

# Compute an expanding window mean and standard deviation of sentiment :
    # it requires at least 24 monthly observations to compute a stable mean and standard deviation of sentiment
mean_exp = sent.expanding(min_periods=24).mean()
std_exp = sent.expanding(min_periods=24).std(ddof=0)

# Compute z score sentiment:
data['Sentiment_z'] = (sent - mean_exp) / std_exp  # Z-score = (value - mean) / std_dev

# Add a lag of 1 m to z score sentiment:
    # Use LAST month's z-score to predict THIS month's return
data['Sentiment_z_lag1'] = data['Sentiment_z'].shift(1)

# Add a lag of 1 m to momentum:
    # Use LAST momentum to predict THIS month momentum
data['MOM_lag1'] = data['MOM'].shift(1)
# -> only use lagged momentum to predict returns, not contemporaneous MOM
```


```python
# Define "high sentiment" regime variables

    # as top 30% of z-sentiment
thr = data['Sentiment_z_lag1'].quantile(0.70)
data['Regime_highSent'] = (data['Sentiment_z_lag1'] > thr).astype(int)

    # linear relation w/ market beta in high sentiment regime
data['Mkt_RF_highSent'] = data['Mkt_RF'] * data['Regime_highSent']

# -> Mkt_RF = base market exposure in “normal/low” sentiment.
# -> Mkt_RF_highSent = extra beta when sentiment is very high.
```


```python
# Final dataset:

# clear: drop any rows with missing values in any column
data = data.dropna()

# show first rows
display(data.head())
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Ret_stock</th>
      <th>Mkt_RF</th>
      <th>RF</th>
      <th>SMB</th>
      <th>HML</th>
      <th>MOM</th>
      <th>Sentiment</th>
      <th>Excess_stock</th>
      <th>Sentiment_lag1</th>
      <th>Sentiment_z</th>
      <th>Sentiment_z_lag1</th>
      <th>MOM_lag1</th>
      <th>Regime_highSent</th>
      <th>Mkt_RF_highSent</th>
    </tr>
    <tr>
      <th>Date</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2018-02-28</th>
      <td>0.068273</td>
      <td>-0.0364</td>
      <td>0.0011</td>
      <td>0.0027</td>
      <td>-0.0110</td>
      <td>0.0368</td>
      <td>99.7</td>
      <td>0.067173</td>
      <td>95.7</td>
      <td>1.449297</td>
      <td>0.366814</td>
      <td>0.0408</td>
      <td>1</td>
      <td>-0.0364</td>
    </tr>
    <tr>
      <th>2018-03-31</th>
      <td>-0.058076</td>
      <td>-0.0235</td>
      <td>0.0012</td>
      <td>0.0405</td>
      <td>-0.0021</td>
      <td>-0.0120</td>
      <td>101.4</td>
      <td>-0.059276</td>
      <td>99.7</td>
      <td>1.777128</td>
      <td>1.449297</td>
      <td>0.0368</td>
      <td>1</td>
      <td>-0.0235</td>
    </tr>
    <tr>
      <th>2018-04-30</th>
      <td>-0.015059</td>
      <td>0.0027</td>
      <td>0.0014</td>
      <td>0.0109</td>
      <td>0.0053</td>
      <td>0.0045</td>
      <td>98.8</td>
      <td>-0.016459</td>
      <td>101.4</td>
      <td>1.022259</td>
      <td>1.777128</td>
      <td>-0.0120</td>
      <td>1</td>
      <td>0.0027</td>
    </tr>
    <tr>
      <th>2018-05-31</th>
      <td>0.135029</td>
      <td>0.0266</td>
      <td>0.0014</td>
      <td>0.0524</td>
      <td>-0.0314</td>
      <td>0.0391</td>
      <td>98.0</td>
      <td>0.133629</td>
      <td>98.8</td>
      <td>0.779591</td>
      <td>1.022259</td>
      <td>0.0045</td>
      <td>1</td>
      <td>0.0266</td>
    </tr>
    <tr>
      <th>2018-06-30</th>
      <td>-0.009374</td>
      <td>0.0049</td>
      <td>0.0014</td>
      <td>0.0111</td>
      <td>-0.0233</td>
      <td>-0.0226</td>
      <td>98.2</td>
      <td>-0.010774</td>
      <td>98.0</td>
      <td>0.810583</td>
      <td>0.779591</td>
      <td>0.0391</td>
      <td>1</td>
      <td>0.0049</td>
    </tr>
  </tbody>
</table>
</div>


## 3.4 Sanity checks on the dataset
- check for missing values
- completeness of FF factors
- monthly calendar consistency
- lag definitions
- absence of duplicates


```python
# 1) Factor completeness (FF + Momentum)
required = ["RF", "Mkt_RF", "SMB", "HML", "MOM"]

# 1a) Check that all required columns exist
missing_cols = [c for c in required if c not in data.columns]
assert not missing_cols, f"Missing required factor columns: {missing_cols}"

# 1b) Check that all factor values are non-NaN
row_ok = data[required].notna().all(axis=1)
missing_months = data.index[~row_ok]  # months where at least one factor is missing

if len(missing_months):
    print("Months with missing FF/MOM fields:")
    for d in missing_months:
        print(" -", d.date(), data.loc[d, required])
    raise AssertionError("Missing FF/MOM values in some months.")

# 2) Time index integrity: monthly, ordered, no gaps

# 2a) Index is strictly increasing
assert data.index.is_monotonic_increasing, "Index must be strictly increasing."

# 2b) All timestamps are aligned to month-end
assert (data.index == data.index.to_period('M').to_timestamp('M')).all(), \
    "Index must be aligned to month-end timestamps."

# 2c) No duplicate month-ends
assert not data.index.duplicated().any(), "Duplicate month-end rows detected."

# 2d) No gaps between first and last month
expected = pd.period_range(data.index.min(), data.index.max(), freq='M').to_timestamp('M')
assert data.index.equals(expected), "There are gaps in your monthly panel."

# 3) Lag logic: Sentiment_lag1 must really be Sentiment shifted by one month
if {"Sentiment", "Sentiment_lag1"}.issubset(data.columns):
    expected_lag = data["Sentiment"].shift(1)  # what the lag SHOULD be
    # Compare only where both sides are non-NaN
    mask = expected_lag.notna() & data["Sentiment_lag1"].notna()
    max_diff = (data.loc[mask, "Sentiment_lag1"] - expected_lag.loc[mask]).abs().max()
    assert max_diff < 1e-12, "Sentiment_lag1 must equal Sentiment shifted by one month."
    # -> use tight tolerance so we catch logic bugs, not rounding noise.

# 4) Consistency of excess return definition
if {"Ret_stock", "RF", "Excess_stock"}.issubset(data.columns):
    diff = (data["Ret_stock"] - data["RF"]) - data["Excess_stock"]
    assert diff.abs().max() < 1e-12, "Excess_stock must equal Ret_stock - RF."

# 5) Basic type sanity for Mkt_RF (should be float, not accidentally overwritten)
assert 'Mkt_RF' in data.columns and data['Mkt_RF'].dtype.kind == 'f', \
    "Mkt_RF must exist and be a float dtype (check you didn't overwrite it)."

print(f"Sanity OK — {len(data)} monthly rows from {data.index.min().date()} to {data.index.max().date()}")
```

    Sanity OK — 92 monthly rows from 2018-02-28 to 2025-09-30


# 4.  Helper functions for regression
## 4.1 Unified regression function

**one unique function** to run OLS for every models :
1) validate inputs
2) prepare X (predictors) and Y (target)
3) statsmodels OLS, if not available NumPy fallback


**return a dictionary with**:
- coefs
- R²
- residuals (errors)
- CI
- HAC stats
- write summaries of results


```python
def fit_regression_model(data, y_col, x_cols, model_name, factor_labels=None):
    """
    Fit an OLS regression: y_col ~ x_cols.
    Returns (dictionary):
      'model'           : statsmodels result (or None if NumPy fallback)
      'model_hac'       : statsmodels robust-covariance result (or None)
      'coefs'           : dict of Intercept and factor coefficients
      'r2'              : R-squared
      'r2_adj'          : Adjusted R-squared
      'predictions'     : fitted Y values
      'residuals'       : Y - predictions
      'yerr'            : 95% CI error bars for factors (None if unavailable)
      'index'           : index of rows used
      'factor_labels'   : list of labels for factors
      'n_obs'           : number of observations
      'summary_text'    : full statsmodels summary as text (or None)
      'hac_summary_text': HAC-robust summary as text (or None)
    """

    # STEP 1. Check that all required columns exist
    #       y_col is the dependent variable -> what we want to predict -> stock excess return
    #       x_cols ARE the factorS we use to predict
    required_cols = [y_col] + x_cols  # + concatenates the two lists
    missing_cols = [c for c in required_cols
                    if
                    c not in data.columns]  # For every c in required_cols, it checks if c exists in data.columns -> If not, it adds it to missing_cols.
    if missing_cols:
        raise ValueError(f"Missing columns for {model_name}: {missing_cols}")

    # STEP 2. clean the dataset
    #   .dropna() : Remove any rows that have missing values (NaN) in any of our columns
    #   .copy() : makes a safe copy so you can modify it later without touching the original data.
    df = data[required_cols].dropna().copy()

    if df.empty:
        raise ValueError(f"No data available for {model_name} after NaN dropping")

    # STEP 3. data preparation (numpy arrays)
    Y = df[y_col].values  #   .values converts Pandas columns into NumPy arrays
    X = df[x_cols].values

    # we name each factor as factor_labels input, otherwise use column names
    if factor_labels is None:
        factor_labels = x_cols

    # STEP 4: regression model fitting
    #   statsmodels -> _sm
    #   If not available we fall back to NumPy _np

    if HAS_STATSMODELS:

        # add a column of 1 -> in this column we will estimate the intercept (alpha, return unexplained by the factors)
        X_sm = sm.add_constant(X)

        # Fit the OLS regression + print summary
        model = sm.OLS(Y, X_sm).fit()

        # capture full summary as text (we removed print)
        summary_text = model.summary().as_text()

        # HAC adjusts standard errors when residual variance changes over time (heteroskedasticity) and when errors are autocorrelated
        hac_summary_text = None
        model_hac = None
        try:
            model_hac = model.get_robustcov_results(cov_type="HAC", maxlags=3)
            hac_summary_text = model_hac.summary().as_text()
        except Exception:
            # If robust cov fails, just leave as None
            model_hac = None
            hac_summary_text = None

        # with statsmodels -> model.param stores results (alpha betas here) but we dont know the nature of the object -> we turn it into an array Numpy
        params_array = np.asarray(model.params)

        # Store results in a dictionary by mapping each regression coefficient to its name
        #   params_array[0] = first position = intercept (alpha)
        #       -> convert to float + store in dictionary with the key "Intercept"
        #   params_array[i + 1] = coefficient i (beta i)
        #       For each label, assign the corresponding element from the array
        coefs = {'Intercept': float(params_array[0])}
        for i, label in enumerate(factor_labels):
            coefs[label] = float(params_array[i + 1])

        # extract model stats
        r2 = float(model.rsquared)  # r2: how much of the Y variance is explained by X
        r2_adj = float(model.rsquared_adj)  # r2 penalized for adding more factors

        # Get predicted values of Y (hat for Y^)
        y_hat = model.predict(X_sm)

        # Calculate residuals (errors = actual - predicted)
        resid = Y - y_hat

        # Confidence interval for parameters
        ci = model.conf_int(alpha=0.05)  # alpha=0.05 = 5% significance level = 95% CI
        ci_vals = np.asarray(ci)

        if ci_vals.shape[0] > 1:
            # Extract only factors (skip the intercept row)
            ci_factors = ci_vals[1:, :]  # CI -> rows after the first one, all columns
            center = params_array[1:]  # estimated betas, centers of the error bars -> same

            # calculate how wide confidence intervals are vs estimated betas
            lower_err = center - ci_factors[:, 0]
            upper_err = ci_factors[:, 1] - center

            # Stack them for matplotlib error bars
            yerr = np.vstack([lower_err, upper_err])
        else:
            yerr = None

        return {
            'model': model, 'model_hac': model_hac,
            'coefs': coefs,
            'r2': r2, 'r2_adj': r2_adj,
            'predictions': y_hat,
            'residuals': resid,
            'yerr': yerr,
            'index': df.index, 'factor_labels': factor_labels,
            'n_obs': int(len(Y)),
            'summary_text': summary_text, 'hac_summary_text': hac_summary_text
        }

    else:
        # numpy fallback path -> coefficients and R², no p-values or confidence intervals

        # If statsmodels is not available, we calculate OLS ourselves using numpy
        X_np = np.column_stack([np.ones(len(X)), X])  # add intercept column

        # Least squares method: minimize sum of squared residuals
        # This finds the coefficients that make predictions closest to actual values
        beta_hat = np.linalg.lstsq(X_np, Y, rcond=None)[0]

        # Calculate predicted values
        y_hat = X_np @ beta_hat  # @ is matrix multiplication

        # Calculate residuals (errors)
        resid = Y - y_hat

        # R² = 1 - (sum of squared residuals) / (total sum of squares)
        ss_res = np.sum(resid ** 2)  # How much error remains after fitting
        ss_tot = np.sum((Y - Y.mean()) ** 2)  # Total variance in Y
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

        # Adjusted R² = 1 - (1-R²) * (n-1)/(n-k-1)
        # where n = sample size, k = number of predictors
        n = len(Y)
        k = X_np.shape[1] - 1  # -1 because we don't count the intercept
        r2_adj = 1 - (1 - r2) * (n - 1) / (n - k - 1) if n > k + 1 else float('nan')

        # Store coefficients
        coefs = {'Intercept': float(beta_hat[0])}
        for i, label in enumerate(factor_labels):
            coefs[label] = float(beta_hat[i + 1])

        # Return results
        return {
            'model': None,  # No statsmodels object available
            'model_hac': None,
            'coefs': coefs,
            'r2': r2,
            'r2_adj': r2_adj,
            'predictions': y_hat,
            'residuals': resid,
            'yerr': None,  # No confidence intervals in NumPy fallback
            'index': df.index,
            'factor_labels': factor_labels,
            'n_obs': int(len(Y)),
            'summary_text': None,
            'hac_summary_text': None
        }
```

## 4.2 Printing regression results function

**Display a console summary formatted for all models wit**:
- All coefficients (intercept and factor loadings)
- R² (how well the model fits)
- Adjusted R² (R² penalized for model complexity)

**And give the option to display**:
- Full statsmodels summary (no edit applied)
- HACrobust p-values vs OLS p-values


```python
def print_results(results, model_name, show_full=False, show_hac=False):

    print(f"\n==== {model_name} Estimates ====")
    print(f"Observations       : {results.get('n_obs', 'NA')}")
    print(f"R²                 : {results['r2']: .3f}")
    print(f"Adj. R²            : {results['r2_adj']: .3f}")

    print("\nCoefficients (point estimates):")
    for key, val in results['coefs'].items():
        print(f"  {key:20s}: {val: .6f}")

    # ---- OPTIONAL: OLS vs HAC inference ----
    if show_hac and results.get('model') is not None and results.get('model_hac') is not None:
        ols = results['model']
        hac = results['model_hac']

        print("\np-values: OLS vs HAC-robust")

        # statsmodels params/pvalues can be pandas Series (with .index)
        # or NumPy arrays (no .index) depending on whether we passed pandas or NumPy.
        # Since we *know* the order of parameters (Intercept, then factors),
        # we use our own list of names and access params by position.
        param_names = ['Intercept'] + list(results['factor_labels'])

        for i, name in enumerate(param_names):
            beta = float(ols.params[i])
            p_ols = float(ols.pvalues[i])
            p_hac = float(hac.pvalues[i])
            print(f"  {name:12s}: β={beta: .4f}, p_OLS={p_ols:.3g}, p_HAC={p_hac:.3g}")

    if show_full and results.get('summary_text') is not None:
        print("\n[Full statsmodels summary]")
        print(results['summary_text'])

```

## 4.3 Plotting Factor Loadings

bar chart of factor loadings with 95% confidence interval error (when available)


```python
def plot_coefficients(results, model_name):
    """
    Create a bar chart showing factor coefficients with error bars.

    This visual helps us see:
    - Which factors have positive vs negative effects
    - Which factors are most important (largest bars)
    - How certain we are about each factor (error bars show 95% CI)
    """
    # Extract data for plotting
    labels = results['factor_labels']
    values = [results['coefs'][lbl] for lbl in labels]
    yerr = results.get('yerr', None)

    # Create the plot
    plt.figure(figsize=(7, 5))
    if yerr is not None:
        # If we have confidence intervals, show them as error bars
        plt.bar(range(len(values)), values, yerr=yerr, capsize=6)
    else:
        # Otherwise just show the bars without error bars
        plt.bar(range(len(values)), values, capsize=6)

    # Set x-axis labels to factor names
    plt.xticks(range(len(values)), labels, rotation=0)

    # Add a horizontal line at zero for reference
    # Bars above = positive effect, bars below = negative effect
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)

    # Add labels and title
    plt.title(f"{model_name} Coefficients (Monthly)")
    plt.ylabel("Coefficient Value")
    plt.tight_layout()
    plt.show()
```

## 4.4 Regression diagnostics

#### Run statistical diagnostic tests on OLS model:
1. Durbin-Watson: Tests for autocorrelation in residuals
2. Breusch-Pagan: Tests for heteroskedasticity (changing variance)
3. Variance inflation factor: Tests for multicollinearity
4. Ljung-Box: autocorrelation of residuals at multiple lags
5. Q-plot: residual normality check (visual)


```python
def diagnostics(df, y, X):

    # 1. Durbin-Watson
    # Extract the predictor columns as a numpy array
    X_arr = df[X].values
    # Add constant column for intercept
    Xc = sm.add_constant(X_arr)

    # We need to fit the model again to get residuals for testing
    model = sm.OLS(df[y].values, Xc).fit()
    print("DW:", durbin_watson(model.resid))

    # 2: BREUSCH-PAGAN (HETEROSKEDASTICITY)

    bp_lm, bp_p, _, _ = het_breuschpagan(model.resid, Xc)
    print("Breusch-Pagan LM, p:", bp_lm, bp_p)

    # 3: VIF (MULTICOLLINEARITY)

    # We only calculate VIF if we have 2+ predictors
    if X_arr.shape[1] >= 2:
        vifs = [variance_inflation_factor(X_arr, i) for i in range(X_arr.shape[1])]
        print("Variance Inflation Factor :",
              dict(zip(X, np.round(vifs, 2))))  # Print VIF values paired with predictor names
    else:
        print("Variance Inflation Factor : n/a, only one regressor")

    ########################
    # ADDED: Ljung-Box test + QQ-plot
    ########################

    # 4: LJUNG BOX -> test for autocorrelation at lag 12
    try:
        # Newer statsmodels: easier to ask for a DataFrame
        lb_df = acorr_ljungbox(model.resid, lags=[12], return_df=True)
        lb_stat = float(lb_df['lb_stat'].iloc[0])
        lb_p = float(lb_df['lb_pvalue'].iloc[0])
    except TypeError:
        # Older API: returns two arrays (stat, pvalue)
        lb_stat_arr, lb_p_arr = acorr_ljungbox(model.resid, lags=[12], return_df=False)
        lb_stat = float(lb_stat_arr[0])
        lb_p = float(lb_p_arr[0])

    print(f"Ljung-Box(12): stat={lb_stat:.3f}, p={lb_p:.3g}")

    # 5. QQ PLOT
    fig, ax = plt.subplots(figsize=(5, 5))
    qqplot(model.resid, line='45', ax=ax)
    ax.set_title("QQ-plot of residuals")
    plt.tight_layout()
    plt.show()

    return model



```

## 4.5 Rolling out-of-sample predictions

### Rolling window / expanding backtest:
- at each t -> fit on past data ONLY -> and predict y_t (out-of-sample R²)


```python
def rolling_oos_predictions(data, y_col, x_cols, model_name, window=60):
    """
    Rolling out-of-sample predictions:
    - At each t >= window, fit on [0, t-1]
    - Predict y_t using only information available at t-1
    Returns DataFrame with y, y_hat, and errors.
    """
    y_true = []
    y_pred = []
    idx = []

    for t in range(window, len(data)):
        # In-sample window: all data up to t-1
        train = data.iloc[:t].dropna(subset=[y_col] + x_cols)
        test_row = data.iloc[t]

        if train.empty or test_row[x_cols].isna().any():
            continue

        res = fit_regression_model(
            data=train,
            y_col=y_col,
            x_cols=x_cols,
            model_name=f"{model_name} rolling"
        )

        # Predict using stored coefficients (works even if statsmodels not available)
        yhat_t = res['coefs']['Intercept']
        for lbl, xname in zip(res['factor_labels'], x_cols):
            yhat_t += res['coefs'][lbl] * test_row[xname]

        y_true.append(test_row[y_col])
        y_pred.append(yhat_t)
        idx.append(test_row.name)

    oos_df = pd.DataFrame({
        'y_true': y_true,
        'y_pred': y_pred
    }, index=idx)

    # Out-of-sample R²
    ss_res = ((oos_df['y_true'] - oos_df['y_pred']) ** 2).sum()
    ss_tot = ((oos_df['y_true'] - oos_df['y_true'].mean()) ** 2).sum()
    r2_oos = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

    print(f"{model_name} OOS R² (rolling, window={window}): {r2_oos:.3f}")
    return oos_df, r2_oos
```

## 4.6 Risk-adjusted performance helpers
- compute annualized Sharpe ratio
- and evaluate sign-based strategies from model predictions

to be further enhanced


```python
def sharpe_ratio(ret, rf=0.0):
    excess = ret - rf
    # monthly → annualized assuming 12 months
    if excess.std() == 0:
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(12)
```

## 4.7 Model comparison tests
- comparison of nested models (CAPM vs FF3 vs Behavioral)
- using F-tests / ANOVA


```python
# F-tests only if statsmodels is available and all models exist
if HAS_STATSMODELS and all(name in globals() for name in ['capm_results', 'ff3_results', 'beh_results']):
    if capm_results['model'] is not None and ff3_results['model'] is not None:
        ff3_sm = ff3_results['model']  # unrestricted model
        capm_sm = capm_results['model']  # restricted model (subset of factors)

        f_stat, p_val, df_diff = ff3_sm.compare_f_test(capm_sm)
        print(f"FF3 vs CAPM (nested F-test): F={f_stat:.3f}, p={p_val:.3g}, df_diff={int(df_diff)}")

    if ff3_results['model'] is not None and beh_results['model'] is not None:
        beh_sm = beh_results['model']  # unrestricted (more factors)
        ff3_sm = ff3_results['model']  # restricted

        f_stat, p_val, df_diff = beh_sm.compare_f_test(ff3_sm)
        print(f"Behavioral vs FF3 (nested F-test): F={f_stat:.3f}, p={p_val:.3g}, df_diff={int(df_diff)}")
else:
    print("Cannot run F-tests: models not stored or statsmodels not available.")
```

    Cannot run F-tests: models not stored or statsmodels not available.


# 5. Empirical results

**For clarity**: one cell per model + same structure:
1. Clean df -> `dropna` columns adapted for the model concerned
2. Fit model -> with `fit_regression_model`
3. Print results -> OLS vs HAC
4. Extract and print alpha (intercept, return not explained by market) and p-value
5. Plot coefficients
6. Run diagnostics
7. Plot scatter + regression line (if 1D factor like CAPM)
8. Run rolling OOS + strategy Sharpe

## 5.1 CAPM

- estimate α and β
- show diagnostics
- visualize fit
- and evaluate rolling out-of-sample performance
- strat sharpe


```python
# 1) Clean dataset: keep only when both Y and X are available
capm_df = data[['Excess_stock', 'Mkt_RF']].dropna().copy()

# 2) Fit CAPM on the full sample (= in sample)
#    Model: Excess_stock_t = α + β * Mkt_RF_t + ε_t

capm_results = fit_regression_model(
    data=capm_df,                 # only rows with no NaN in Y or X
    y_col='Excess_stock',         # dependent variable: stock excess return
    x_cols=['Mkt_RF'],            # regressor: market excess return
    model_name=f'CAPM ({TICKER})',
    factor_labels=['Market (β)']  # readable label for beta coefficient
)

#3) in sample R²
capm_r2 = capm_results['r2']

# 4) print compact summary :
print_results(capm_results, f'CAPM ({TICKER})', show_hac=True)
    # coefficients
    # R²
    # OLS vs HAC-robust p-values

#5) display alpha and p-value
if capm_results['model'] is not None:
    # statsmodels available -> params & p-values too
    alpha = float(capm_results['model'].params[0])      # α = intercept
    alpha_p = float(capm_results['model'].pvalues[0])   # p-value for α
    print(f"Alpha: {alpha:.4%}, p={alpha_p:.3g}")
else:
    # statsmodels not available -> NumPy fallback → coef & no p-values
    alpha = float(capm_results['coefs']['Intercept'])
    print(f"Alpha (no p-value, NumPy fallback): {alpha:.4%}")

#6) plot coefficients xith 95% CI
plot_coefficients(capm_results, f'CAPM ({TICKER})')

# 7) run diagnostics: autocorrelation, heteroskedasticity, multicollinearity, Ljung-Box, QQ-plot
_ = diagnostics(capm_df, 'Excess_stock', ['Mkt_RF'])

#8) create a scatter plot + regression line
fig, ax = plt.subplots(figsize=(6, 5))
#       -> it shows the relationship between market returns and stock returns

# Scatter points: each dot is one month
#   X-axis: Market excess return that month
#   Y-axis: Stock excess return that month
ax.scatter(capm_df['Mkt_RF'], capm_df['Excess_stock'], alpha=0.6)  # alpha=0.6 -> points transparency

# Regression line: the best fit line through the points
#                   Excess_stock_t = α + β * Mkt_RF_t
xline = np.linspace(capm_df['Mkt_RF'].min(), capm_df['Mkt_RF'].max(), 100)
yline = capm_results['coefs']['Intercept'] + capm_results['coefs']['Market (β)'] * xline
ax.plot(xline, yline, linewidth=2)

ax.set_title(f"CAPM : {TICKER} Excess Return vs Market (Mkt-RF)")
ax.set_xlabel("Mkt-RF")
ax.set_ylabel(f"{TICKER} Excess Return")

plt.tight_layout() # adjust layout to no labels & titles overlap
plt.show()


# 9) Rolling oos performance (out of sample = backtest)
#    At each t >= window
#       -> fit on [0, t-1]
#       -> and predict y_t with only past information.

capm_oos, capm_r2_oos = rolling_oos_predictions(
    data=data,                    #  aligned me
    y_col='Excess_stock',
    x_cols=['Mkt_RF'],
    model_name=f'CAPM ({TICKER})',
    window=60                     # 60 months (~5 y) for the first training window
)

# 10) trading rule + sharpe ratio
#     Rule: go long if predicted excess return > 0, short if < 0.
capm_sign = np.sign(capm_oos['y_pred'])
strat_capm = capm_sign * capm_oos['y_true']
# -> realized returns of the CAPM-based strategy

# 11) show full statsmodels summaries below by removing #
# print(capm_results['summary_text'])
# print(capm_results['hac_summary_text'])
```

    
    ==== CAPM (AAPL) Estimates ====
    Observations       : 92
    R²                 :  0.465
    Adj. R²            :  0.459
    
    Coefficients (point estimates):
      Intercept           :  0.010785
      Market (β)          :  1.139896
    
    p-values: OLS vs HAC-robust
      Intercept   : β= 0.0108, p_OLS=0.104, p_HAC=0.101
      Market (β)  : β= 1.1399, p_OLS=7.52e-14, p_HAC=6.42e-17
    Alpha: 1.0785%, p=0.104



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_49_1.png)
    


    DW: 1.7379341308897178
    Breusch-Pagan LM, p: 1.2395127603857676 0.26556497744036817
    Variance Inflation Factor : n/a, only one regressor
    Ljung-Box(12): stat=10.318, p=0.588



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_49_3.png)
    



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_49_4.png)
    


    CAPM (AAPL) OOS R² (rolling, window=60): 0.093


## 5.2 Fama French 3 factor model
extend CAPM with size and value factors, compare fit vs CAPM, and test out-of-sample performance


```python
# 1) Clean dataset
ff3_df = data[['Excess_stock', 'Mkt_RF', 'SMB', 'HML']].dropna().copy()

# 2) Fit FF3 on the full sample -> in sample
ff3_results = fit_regression_model(
    data=ff3_df,
    y_col='Excess_stock',
    x_cols=['Mkt_RF', 'SMB', 'HML'],
    model_name=f'Fama-French 3-Factor ({TICKER})',
    factor_labels=['Market (β_m)', 'SMB (β_s)', 'HML (β_h)']
)

# 3) In-sample R²
ff_r2 = ff3_results['r2']

# 4) Coefficients + R² + OLS vs HAC p-values
print_results(ff3_results, f'Fama-French 3-Factor ({TICKER})', show_hac=True)

# r2 gain vs CAPM (if CAPM has been run)
if 'capm_r2' in globals():
    print(f"\nΔR² vs CAPM: {ff_r2 - capm_r2:+.3f}")

# 5) alpha + p value
if ff3_results['model'] is not None:
    alpha = float(ff3_results['model'].params[0])
    alpha_p = float(ff3_results['model'].pvalues[0])
    print(f"Alpha: {alpha:.4%}, p={alpha_p:.3g}")
else:
    alpha = float(ff3_results['coefs']['Intercept'])
    print(f"Alpha (no p-value, NumPy fallback): {alpha:.4%}")

# 6) Coefficient plot with CIs
plot_coefficients(ff3_results, f'Fama-French 3-Factor ({TICKER})')

# 7) Diagnostics:on the same cleaned sample
_ = diagnostics(ff3_df, 'Excess_stock', ['Mkt_RF', 'SMB', 'HML'])

# 8) Rolling out-of-sample performance
ff3_oos, ff3_r2_oos = rolling_oos_predictions(
    data=data,
    y_col='Excess_stock',
    x_cols=['Mkt_RF', 'SMB', 'HML'],
    model_name=f'Fama-French 3-Factor ({TICKER})',
    window=60
)

# 9) Simple FF3-based strategy + Sharpe
ff3_sign = np.sign(ff3_oos['y_pred'])
strat_ff3 = ff3_sign * ff3_oos['y_true']

print(f"FF3 rolling OOS R² (window=60): {ff3_r2_oos:.3f}")
print("FF3 strategy Sharpe (annualized from monthly):",
      f"{sharpe_ratio(strat_ff3):.3f}")

# full statsmodels output dispo:
# print(ff3_results['summary_text'])
# print(ff3_results['hac_summary_text'])
```

    
    ==== Fama-French 3-Factor (AAPL) Estimates ====
    Observations       : 92
    R²                 :  0.508
    Adj. R²            :  0.491
    
    Coefficients (point estimates):
      Intercept           :  0.009709
      Market (β_m)        :  1.161136
      SMB (β_s)           : -0.087201
      HML (β_h)           : -0.417306
    
    p-values: OLS vs HAC-robust
      Intercept   : β= 0.0097, p_OLS=0.135, p_HAC=0.111
      Market (β_m): β= 1.1611, p_OLS=1.53e-13, p_HAC=2.68e-16
      SMB (β_s)   : β=-0.0872, p_OLS=0.705, p_HAC=0.625
      HML (β_h)   : β=-0.4173, p_OLS=0.00758, p_HAC=0.00459
    
    ΔR² vs CAPM: +0.043
    Alpha: 0.9709%, p=0.135



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_51_1.png)
    


    DW: 1.7991358136551892
    Breusch-Pagan LM, p: 1.0062791780790863 0.7997325846085673
    Variance Inflation Factor : {'Mkt_RF': np.float64(1.12), 'SMB': np.float64(1.12), 'HML': np.float64(1.0)}
    Ljung-Box(12): stat=12.168, p=0.432



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_51_3.png)
    


    Fama-French 3-Factor (AAPL) OOS R² (rolling, window=60): 0.038
    FF3 rolling OOS R² (window=60): 0.038
    FF3 strategy Sharpe (annualized from monthly): 1.441


## 5.3 Behavioral predictive model : Sentiment + Momentum
**Behavioral model**: market factor + lagged standardized sentiment and lagged momentum to test predictive power vs CAPM/FF3


```python
# 1) Clean dataset
beh_df = data[['Excess_stock', 'Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1']].dropna().copy()

# 2) Fit behavioral model on full sample
beh_results = fit_regression_model(
    data=beh_df,
    y_col='Excess_stock',
    x_cols=['Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1'],
    model_name=f'Predictive Behavioral Model ({TICKER})',
    factor_labels=['Market (β_m)', 'Sentiment_z_lag1 (γ1)', 'MOM_lag1 (γ2)']
)

# 3) In-sample R²
beh_r2 = beh_results['r2']

# 4) Coefficients + R² + OLS vs HAC p-values
print_results(beh_results, f'Behavioral Model ({TICKER})', show_hac=True)

# R² gains vs CAPM and FF3 (if they were run before)
if 'capm_r2' in globals():
    print(f"\nΔR² vs CAPM: {beh_r2 - capm_r2:+.3f}")
if 'ff_r2' in globals():
    print(f"ΔR² vs FF3:  {beh_r2 - ff_r2:+.3f}")

# 5) Alpha and p-value
if beh_results['model'] is not None:
    alpha = float(beh_results['model'].params[0])
    alpha_p = float(beh_results['model'].pvalues[0])
    print(f"Alpha: {alpha:.4%}, p={alpha_p:.3g}")
else:
    alpha = float(beh_results['coefs']['Intercept'])
    print(f"Alpha (no p-value, NumPy fallback): {alpha:.4%}")

# 6) Coefficient plot with CIs
plot_coefficients(beh_results, f'Behavioral Model ({TICKER})')

# 7) Diagnostics on the same cleaned sample
_ = diagnostics(beh_df, 'Excess_stock', ['Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1'])

# 8) Rolling out-of-sample performance
beh_oos, beh_r2_oos = rolling_oos_predictions(
    data=data,
    y_col='Excess_stock',
    x_cols=['Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1'],
    model_name=f'Behavioral Model ({TICKER})',
    window=60
)

# 9) Simple behavioral strategy + Sharpe
beh_sign = np.sign(beh_oos['y_pred'])
strat_beh = beh_sign * beh_oos['y_true']

print(f"Behavioral model rolling OOS R² (window=60): {beh_r2_oos:.3f}")
print("Behavioral strategy Sharpe (annualized from monthly):",
      f"{sharpe_ratio(strat_beh):.3f}")

# Optional: full statsmodels output
# print(beh_results['summary_text'])
# print(beh_results['hac_summary_text'])
```

    
    ==== Behavioral Model (AAPL) Estimates ====
    Observations       : 92
    R²                 :  0.470
    Adj. R²            :  0.452
    
    Coefficients (point estimates):
      Intercept           :  0.009885
      Market (β_m)        :  1.143932
      Sentiment_z_lag1 (γ1): -0.001080
      MOM_lag1 (γ2)       : -0.145071
    
    p-values: OLS vs HAC-robust
      Intercept   : β= 0.0099, p_OLS=0.237, p_HAC=0.256
      Market (β_m): β= 1.1439, p_OLS=2.51e-13, p_HAC=7.73e-17
      Sentiment_z_lag1 (γ1): β=-0.0011, p_OLS=0.832, p_HAC=0.845
      MOM_lag1 (γ2): β=-0.1451, p_OLS=0.368, p_HAC=0.228
    
    ΔR² vs CAPM: +0.005
    ΔR² vs FF3:  -0.038
    Alpha: 0.9885%, p=0.237



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_53_1.png)
    


    DW: 1.7375725477655812
    Breusch-Pagan LM, p: 2.8054485107501397 0.42260378039154856
    Variance Inflation Factor : {'Mkt_RF': np.float64(1.08), 'Sentiment_z_lag1': np.float64(1.08), 'MOM_lag1': np.float64(1.01)}
    Ljung-Box(12): stat=9.223, p=0.684



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_53_3.png)
    


    Behavioral Model (AAPL) OOS R² (rolling, window=60): 0.110
    Behavioral model rolling OOS R² (window=60): 0.110
    Behavioral strategy Sharpe (annualized from monthly): 1.510


## 5.4 Behavioral regime-switching extension model

**Behavioral regime model**: allow market beta to change when sentiment is high (interaction term Mkt_RF_highSent) → tests for different risk/return regime under optimistic sentiment


```python
# spec:
# Beta changes in high-sentiment regimes via Mkt_RF_highSent interaction.

# 1) Clean dataset
beh_regime_df = data[
    ['Excess_stock', 'Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1', 'Mkt_RF_highSent']
].dropna().copy()

# 2) Fit regime model
beh_regime_results = fit_regression_model(
    data=beh_regime_df,
    y_col='Excess_stock',
    x_cols=['Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1', 'Mkt_RF_highSent'],
    model_name=f'Behavioral Regime Model ({TICKER})',
    factor_labels=[
        'Market (β_base)',
        'Sentiment_z_lag1 (γ1)',
        'MOM_lag1 (γ2)',
        'Mkt_RF_highSent (δ_regime)'
    ]
)

beh_regime_r2 = beh_regime_results['r2']

# 3) Coefficients + R² + HAC comparison
print_results(beh_regime_results, f'Behavioral Regime Model ({TICKER})', show_hac=True)

# Optional ΔR² vs simpler models
if 'capm_r2' in globals():
    print(f"\nΔR² vs CAPM: {beh_regime_r2 - capm_r2:+.3f}")
if 'ff_r2' in globals():
    print(f"ΔR² vs FF3:  {beh_regime_r2 - ff_r2:+.3f}")
if 'beh_r2' in globals():
    print(f"ΔR² vs Behavioral (no regime): {beh_regime_r2 - beh_r2:+.3f}")

# 4) Alpha and p-value
if beh_regime_results['model'] is not None:
    alpha = float(beh_regime_results['model'].params[0])
    alpha_p = float(beh_regime_results['model'].pvalues[0])
    print(f"Alpha: {alpha:.4%}, p={alpha_p:.3g}")
else:
    alpha = float(beh_regime_results['coefs']['Intercept'])
    print(f"Alpha (no p-value, NumPy fallback): {alpha:.4%}")

# 5) Coefficient plot
plot_coefficients(beh_regime_results, f'Behavioral Regime Model ({TICKER})')

# 6) Diagnostics (same cleaned sample)
_ = diagnostics(
    beh_regime_df,
    'Excess_stock',
    ['Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1', 'Mkt_RF_highSent']
)

# 7) Rolling out-of-sample performance
beh_regime_oos, beh_regime_r2_oos = rolling_oos_predictions(
    data=data,
    y_col='Excess_stock',
    x_cols=['Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1', 'Mkt_RF_highSent'],
    model_name=f'Behavioral Regime Model ({TICKER})',
    window=60
)

# 8) regime strategy + Sharpe
regime_sign = np.sign(beh_regime_oos['y_pred'])
strat_regime = regime_sign * beh_regime_oos['y_true']

print(f"Behavioral Regime model rolling OOS R² (window=60): {beh_regime_r2_oos:.3f}")
print("Behavioral Regime strategy Sharpe (annualized):",
      f"{sharpe_ratio(strat_regime):.3f}")

# full statsmodels output here
# print(beh_regime_results['summary_text'])
# print(beh_regime_results['hac_summary_text'])
```

    
    ==== Behavioral Regime Model (AAPL) Estimates ====
    Observations       : 92
    R²                 :  0.472
    Adj. R²            :  0.448
    
    Coefficients (point estimates):
      Intercept           :  0.009302
      Market (β_base)     :  1.194658
      Sentiment_z_lag1 (γ1): -0.001061
      MOM_lag1 (γ2)       : -0.144348
      Mkt_RF_highSent (δ_regime): -0.157177
    
    p-values: OLS vs HAC-robust
      Intercept   : β= 0.0093, p_OLS=0.272, p_HAC=0.311
      Market (β_base): β= 1.1947, p_OLS=7.54e-11, p_HAC=1.02e-15
      Sentiment_z_lag1 (γ1): β=-0.0011, p_OLS=0.836, p_HAC=0.847
      MOM_lag1 (γ2): β=-0.1443, p_OLS=0.372, p_HAC=0.237
      Mkt_RF_highSent (δ_regime): β=-0.1572, p_OLS=0.577, p_HAC=0.53
    
    ΔR² vs CAPM: +0.007
    ΔR² vs FF3:  -0.036
    ΔR² vs Behavioral (no regime): +0.002
    Alpha: 0.9302%, p=0.272



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_55_1.png)
    


    DW: 1.7270728745116493
    Breusch-Pagan LM, p: 3.436371121005166 0.48761897056565084
    Variance Inflation Factor : {'Mkt_RF': np.float64(1.57), 'Sentiment_z_lag1': np.float64(1.09), 'MOM_lag1': np.float64(1.01), 'Mkt_RF_highSent': np.float64(1.46)}
    Ljung-Box(12): stat=9.693, p=0.643



    
![png](thesis_project_m_dabek_v.1_files/thesis_project_m_dabek_v.1_55_3.png)
    


    Behavioral Regime Model (AAPL) OOS R² (rolling, window=60): 0.103
    Behavioral Regime model rolling OOS R² (window=60): 0.103
    Behavioral Regime strategy Sharpe (annualized): 1.666


# 6. Summary of results + Model comparison
## 6.1 In-sample and out-of-sample ummary

Aggregate key metrics (R², OOS R², alpha, Sharpe) for CAPM, FF3, Behavioral and Regime models


```python
# =======================================
# Out-of-sample comparison (rolling window)
# =======================================

window = 60

capm_oos, capm_r2_oos = rolling_oos_predictions(
    data=data,
    y_col='Excess_stock',
    x_cols=['Mkt_RF'],
    model_name=f'CAPM ({TICKER})',
    window=window
)

ff3_oos, ff3_r2_oos = rolling_oos_predictions(
    data=data,
    y_col='Excess_stock',
    x_cols=['Mkt_RF', 'SMB', 'HML'],
    model_name=f'FF3 ({TICKER})',
    window=window
)

beh_oos, beh_r2_oos = rolling_oos_predictions(
    data=data,
    y_col='Excess_stock',
    x_cols=['Mkt_RF', 'Sentiment_z_lag1', 'MOM_lag1'],
    model_name=f'Behavioral ({TICKER})',
    window=window
)

summary_oos = pd.DataFrame({
    'Model': ['CAPM', 'FF3', 'Behavioral'],
    'R2_in_sample': [
        capm_results['r2'],
        ff3_results['r2'],
        beh_results['r2']
    ],
    'R2_oos': [capm_r2_oos, ff3_r2_oos, beh_r2_oos]
})

print("\nIn-sample vs Out-of-sample R²:")
display(summary_oos)

# =======================================
# Strategy Sharpe ratios based on OOS signals
# =======================================

# CAPM strategy: long if predicted excess return > 0, short if < 0
capm_sign = np.sign(capm_oos['y_pred'])
strat_capm = capm_sign * capm_oos['y_true']  # realized excess returns conditional on our signal
print("CAPM strategy Sharpe (OOS):", sharpe_ratio(strat_capm))

# FF3 strategy
ff3_sign = np.sign(ff3_oos['y_pred'])
strat_ff3 = ff3_sign * ff3_oos['y_true']
print("FF3 strategy Sharpe (OOS):", sharpe_ratio(strat_ff3))

# Behavioral strategy
beh_sign = np.sign(beh_oos['y_pred'])
strat_beh = beh_sign * beh_oos['y_true']
print("Behavioral strategy Sharpe (OOS):", sharpe_ratio(strat_beh))
```

    CAPM (AAPL) OOS R² (rolling, window=60): 0.093
    FF3 (AAPL) OOS R² (rolling, window=60): 0.038
    Behavioral (AAPL) OOS R² (rolling, window=60): 0.110
    
    In-sample vs Out-of-sample R²:



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>R2_in_sample</th>
      <th>R2_oos</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>CAPM</td>
      <td>0.464574</td>
      <td>0.093392</td>
    </tr>
    <tr>
      <th>1</th>
      <td>FF3</td>
      <td>0.507745</td>
      <td>0.038393</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Behavioral</td>
      <td>0.470013</td>
      <td>0.110104</td>
    </tr>
  </tbody>
</table>
</div>


    CAPM strategy Sharpe (OOS): 1.5098346311616202
    FF3 strategy Sharpe (OOS): 1.4414430738634054
    Behavioral strategy Sharpe (OOS): 1.5098346311616202

