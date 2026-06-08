# A Multi-Branch Temporal Attention Framework for Future Stock Volatility Forecasting

# 1. Introduction

Stock market volatility forecasting is an important task in financial analysis, portfolio management, risk assessment, and investment decision-making. Volatility represents the degree of variation in stock prices over time and serves as a key indicator of market uncertainty. Accurate prediction of future volatility enables investors and financial institutions to evaluate potential risks, optimize trading strategies, and improve financial planning under dynamic market conditions.

Forecasting stock volatility is a challenging problem because financial markets exhibit nonlinear behavior, temporal dependencies, volatility clustering, and rapidly changing market dynamics. Traditional statistical approaches often struggle to capture these complex relationships, particularly when market conditions evolve over time. Consequently, deep learning techniques have gained significant attention due to their ability to automatically learn meaningful temporal representations from large-scale historical financial data.

Recent advances in sequence learning have demonstrated promising results for financial forecasting applications. In particular, Long Short-Term Memory (LSTM) networks effectively model temporal dependencies in financial time series, while attention mechanisms enhance forecasting performance by identifying the most informative historical observations. Furthermore, financial markets contain patterns operating at multiple temporal scales, making it essential to simultaneously learn short-term fluctuations and long-term market behavior.

In this study, a **Multi-Branch Temporal Attention Framework** is proposed for future stock volatility forecasting in the Indian stock market. The framework utilizes multiple temporal learning branches to capture both short-term and long-term market dynamics. Bidirectional Long Short-Term Memory networks are employed to extract temporal representations from historical stock sequences, while temporal attention mechanisms emphasize informative market states contributing to future volatility estimation.

The proposed framework incorporates stock selection, data preprocessing, feature engineering, sequence generation, deep learning-based volatility forecasting, and performance evaluation. Experiments are conducted using historical stock market data from the National Stock Exchange (NSE) of India. The objective is to develop an effective volatility forecasting framework capable of learning multi-scale temporal market behavior and improving future volatility prediction accuracy.

---

# 2. Dataset Description

## 2.1 Dataset Source

The experiments are conducted using the **India Stock Data (NSE 1990–2020)** dataset obtained from Kaggle.

**Dataset Link:**

https://www.kaggle.com/datasets/stoicstatic/india-stock-data-nse-1990-2020

The dataset contains historical daily trading records of companies listed on the National Stock Exchange (NSE) of India. It provides long-term stock market information suitable for financial forecasting, volatility modeling, and machine learning research.

---

## 2.2 Dataset Structure

The dataset consists of daily stock trading records where each row represents the trading activity of a particular company on a specific trading day.

The primary attributes utilized in this study are listed in Table 1.

### Table 1. Dataset Attributes

| Attribute | Description                                |
| --------- | ------------------------------------------ |
| Date      | Trading date                               |
| Open      | Opening stock price                        |
| High      | Highest stock price during the trading day |
| Low       | Lowest stock price during the trading day  |
| Close     | Closing stock price                        |
| VWAP      | Volume Weighted Average Price              |
| Volume    | Total number of shares traded              |
| Turnover  | Total trading value                        |
| Series    | Trading series category                    |

The Open, High, Low, and Close (OHLC) variables describe daily price movement, while VWAP, Volume, and Turnover provide information regarding liquidity and trading activity.

---

## 2.3 Dataset Description

The India Stock Data dataset contains historical stock market records spanning multiple companies and industrial sectors. The dataset captures diverse market conditions, including bullish trends, bearish trends, high-volatility periods, market corrections, and relatively stable trading phases. Such diversity enables forecasting models to learn generalized market behavior under varying financial environments.

Historical stock prices contain valuable information regarding trend direction, momentum characteristics, market volatility, and investor participation. The OHLC variables provide detailed descriptions of daily market movement, while volume and turnover information reflect trading intensity and liquidity conditions. These variables form the foundation for generating technical indicators that characterize market behavior from multiple perspectives.

In this study, the raw stock market data undergoes stock selection, data cleaning, preprocessing, feature engineering, normalization, and temporal sequence generation before being utilized for volatility forecasting. A set of actively traded and high-quality stocks is selected based on data completeness and trading activity to ensure reliable model development.

Furthermore, the availability of long-term historical observations makes the dataset particularly suitable for sequence learning architectures such as Bidirectional LSTM networks and attention-based temporal learning frameworks, which require substantial temporal information to effectively model short-term and long-term market dependencies.

The resulting dataset provides a comprehensive foundation for developing and evaluating the proposed Multi-Branch Temporal Attention Framework for future stock volatility forecasting.


# 3. Data Preparation and Preprocessing

## 3.1 Overview

Raw stock market data often contains inconsistencies, missing values, duplicate records, inactive trading periods, and stocks with insufficient historical observations. Such issues can negatively affect the learning capability of deep learning models and reduce forecasting reliability. Therefore, a comprehensive data preparation and preprocessing pipeline is developed to identify high-quality stocks, eliminate noisy observations, and generate a consistent dataset suitable for future volatility forecasting.

The proposed preprocessing framework consists of stock quality evaluation, stock selection, data cleaning, missing value handling, data validation, outlier treatment, and normalization.

---

## 3.2 Stock Quality Evaluation

Before feature engineering, all available stocks are evaluated using multiple quality indicators to identify actively traded and reliable stocks.

### 3.2.1 Historical Data Availability

Stocks must contain a sufficient number of historical observations to support temporal learning.

$$
Rows \ge 4000
$$

Stocks with fewer than 4000 observations are excluded from further analysis.

---

### 3.2.2 Missing Value Ratio

The proportion of missing observations is computed as

$$
MissingRatio=
\frac
{Total\ Missing\ Values}
{Total\ Feature\ Values}
$$

Stocks exhibiting excessive missing values are discarded.

The maximum allowable missing ratio is set to

$$
MissingRatio \le 0.03
$$

---

### 3.2.3 Zero-Volume Ratio

Trading activity is assessed using the percentage of observations with zero trading volume.

$$
ZeroVolumeRatio=
\frac
{\sum I(Volume \le 0)}
{N}
$$

where $I(\cdot)$ denotes the indicator function.

Stocks with excessive non-trading periods are removed.

The threshold used in this study is

$$
ZeroVolumeRatio \le 0.02
$$

---

### 3.2.4 Duplicate Date Analysis

Data consistency is evaluated through duplicate trading dates.

$$
DuplicateDates=
\sum I(Date_i=Date_j)
$$

Stocks containing excessive duplicate records are excluded.

---

### 3.2.5 Trading Activity Score

To identify highly active stocks, a trading score is computed using average turnover and average trading volume.

$$
TradingScore=
\log(1+AvgTurnover)
+
\log(1+AvgVolume)
$$

Stocks with higher trading scores generally exhibit stronger liquidity and more stable trading behavior.

---

## 3.3 Stock Selection

After quality evaluation, all eligible stocks are ranked according to the trading score.

The stocks are sorted in descending order based on:

$$
TradingScore
$$

The top five stocks with the highest scores are selected for subsequent analysis and volatility forecasting.

This selection process ensures that the forecasting framework focuses on stocks with sufficient historical records and active market participation.

---

## 3.4 Data Cleaning

The selected stocks undergo multiple preprocessing operations to remove inconsistencies and improve data quality.

The following operations are performed:

* Selection of Equity (EQ) trading series.
* Date conversion into datetime format.
* Removal of invalid date entries.
* Chronological sorting of records.
* Removal of duplicate dates.
* Numerical conversion of all market variables.

The cleaned dataset preserves only valid trading observations.

---

## 3.5 Missing Value Handling

Missing observations may arise due to data collection issues or incomplete trading records.

To preserve temporal continuity, missing values are handled using forward and backward propagation.

Forward filling is performed as

$$
x_t=x_{t-1}
$$

when the current observation is missing.

Similarly, backward filling is applied when previous values are unavailable.

This strategy maintains sequence consistency while minimizing information loss.

---

## 3.6 Data Validation

To ensure data reliability, several validity constraints are imposed.

For every trading record:

$$
Open > 0
$$

$$
High > 0
$$

$$
Low > 0
$$

$$
Close > 0
$$

Invalid observations violating these conditions are removed from the dataset.

Furthermore, stocks exhibiting extremely low price variation are discarded because they provide insufficient information for volatility learning.

---

## 3.7 Outlier Treatment

Financial markets occasionally experience abnormal price spikes that may negatively affect model training.

To reduce the influence of extreme observations, percentile-based clipping is applied to all numerical variables.

For each feature:

$$
Lower=Q_{0.01}
$$

$$
Upper=Q_{0.99}
$$

where:

* $Q_{0.01}$ represents the 1st percentile.
* $Q_{0.99}$ represents the 99th percentile.

Values outside this interval are clipped to the corresponding boundary values.

This procedure preserves overall market behavior while reducing the impact of extreme fluctuations.

---

## 3.8 Stock Identification

Since multiple stocks are processed simultaneously, each selected stock is assigned a unique numerical identifier.

$$
StockID \in {0,1,2,\ldots,K-1}
$$

where $K$ denotes the total number of selected stocks.

The generated stock identifier enables efficient organization and management of multi-stock sequences during model training.

---

## 3.9 Output of Data Preparation

The final preprocessed dataset contains the following variables:

* Date
* Open
* High
* Low
* Close
* VWAP
* Volume
* Turnover
* Stock_ID

These cleaned stock datasets serve as the foundation for subsequent feature engineering, temporal sequence generation, and future volatility forecasting.

# 4. Feature Engineering

## 4.1 Overview

Raw stock market variables provide limited information regarding future market volatility because they do not explicitly describe trend behavior, momentum characteristics, volatility patterns, or trading activity. Therefore, a comprehensive feature engineering framework is employed to transform historical stock data into a richer representation suitable for deep learning-based volatility forecasting.

The engineered features are categorized into trend indicators, momentum indicators, volatility indicators, volume-based indicators, and price-action descriptors. These features enable the forecasting model to learn complex relationships between historical market behavior and future volatility.

---

## 4.2 Return-Based Features

Returns describe the relative price movement between consecutive trading periods and serve as fundamental indicators of market behavior.

### 4.2.1 Daily Return

Daily return represents the percentage change in closing price between consecutive trading days.

$$
Return_t=
\frac
{Close_t-Close_{t-1}}
{Close_{t-1}}
$$

This feature captures short-term price movement and directional behavior.

---

### 4.2.2 Logarithmic Return

Logarithmic return provides a continuously compounded representation of price movement.

$$
LogReturn_t=
\ln
\left(
\frac
{Close_t}
{Close_{t-1}}
\right)
$$

Log returns are widely used in financial modeling due to their statistical properties and additive nature.

---

## 4.3 Volatility Features

Volatility indicators quantify the degree of market fluctuation and uncertainty.

### 4.3.1 Rolling Volatility

Volatility is estimated using the standard deviation of returns over a rolling 10-day window.

$$
Volatility_{10}
===============

Std(Return_t,10)
$$

Higher values indicate increased market uncertainty and price fluctuation.

---

## 4.4 Trend Indicators

Trend indicators describe the direction and persistence of market movement over time.

### 4.4.1 Moving Average

The Simple Moving Average (MA) is calculated as

$$
MA_t=
\frac{1}{N}
\sum_{i=0}^{N-1}
Close_{t-i}
$$

Two moving-average features are generated:

* MA10
* MA20

These indicators smooth short-term fluctuations and reveal underlying market trends.

---

### 4.4.2 Exponential Moving Average

The Exponential Moving Average assigns greater weight to recent observations.

$$
EMA_t=
\alpha Close_t
+
(1-\alpha)EMA_{t-1}
$$

where

$$
\alpha=
\frac{2}{N+1}
$$

The following EMA features are generated:

* EMA10
* EMA20

These indicators respond more rapidly to recent market changes compared with simple moving averages.

---

## 4.5 Momentum Indicators

Momentum indicators measure the strength and persistence of price movement.

### 4.5.1 Relative Strength Index (RSI)

The Relative Strength Index is computed using a 14-day period.

$$
RSI=
100-
\frac
{100}
{1+RS}
$$

where

$$
RS=
\frac
{AverageGain}
{AverageLoss}
$$

RSI measures market momentum and identifies overbought or oversold conditions.

---

### 4.5.2 Momentum

Momentum is calculated as the difference between the current closing price and the closing price ten trading days earlier.

$$
Momentum_{10}
=============

## Close_t

Close_{t-10}
$$

Positive values indicate upward momentum, while negative values indicate downward momentum.

---

### 4.5.3 Rate of Change

The Rate of Change (ROC) measures percentage price movement over a 10-day interval.

$$
ROC_{10}
========

\frac
{Close_t-Close_{t-10}}
{Close_{t-10}}
$$

ROC provides a normalized measure of market momentum.

---

## 4.6 Volatility and Range Indicators

### 4.6.1 Average True Range (ATR)

The True Range is computed as

$$
TR=
\max
\left(
High-Low,
|High-Close_{prev}|,
|Low-Close_{prev}|
\right)
$$

The Average True Range is then calculated using a 14-day moving average.

$$
ATR=
\frac1N
\sum_{i=1}^{N}
TR_i
$$

where $N=14$.

ATR is widely used as a measure of market volatility.

---

### 4.6.2 High–Low Spread

The intraday trading range is calculated as

$$
HighLowSpread=
High-Low
$$

This feature reflects daily price dispersion.

---

### 4.6.3 Close–Open Spread

The difference between closing and opening prices is computed as

$$
CloseOpenSpread=
Close-Open
$$

This indicator captures intraday directional movement.

---

### 4.6.4 Rolling Range

The rolling range measures market fluctuation over the previous ten trading days.

$$
RollingRange_{10}
=================

## Max(High_{10})

Min(Low_{10})
$$

This feature represents short-term price variability.

---

## 4.7 Volume-Based Indicators

Volume information provides insight into market participation and liquidity.

### 4.7.1 Volume Change

The percentage change in trading volume is computed as

$$
VolumeChange=
\frac
{Volume_t-Volume_{t-1}}
{Volume_{t-1}}
$$

This feature captures sudden changes in investor activity.

---

### 4.7.2 Volume Moving Average

The average trading volume over a 10-day period is calculated as

$$
VolumeMA_{10}
=============

\frac1{10}
\sum_{i=0}^{9}
Volume_{t-i}
$$

---

### 4.7.3 Volume Ratio

Volume ratio compares current trading activity with historical average activity.

$$
VolumeRatio=
\frac
{Volume}
{VolumeMA_{10}}
$$

Values greater than one indicate unusually high trading activity.

---

## 4.8 VWAP-Based Feature

The relationship between VWAP and closing price is calculated as

$$
VWAPCloseDiff=
VWAP-Close
$$

This feature describes the deviation between the market's average traded price and the closing price.

---

## 4.9 Bollinger Band Feature

Bollinger Bands are used to characterize market volatility.

The upper and lower bands are calculated as

$$
UpperBand=
MA_{20}
+
2\sigma_{20}
$$

$$
LowerBand=
MA_{20}
-------

2\sigma_{20}
$$

The Bollinger Band Width is computed as

$$
BBWidth=
UpperBand-LowerBand
$$

Larger values indicate increased market volatility.

---

## 4.10 Future Volatility Target Generation

The forecasting target is defined as future realized volatility over the next ten trading days.

$$
Target_{10}
===========

Std(Return_{t+1:t+10})
\times
\sqrt{252}
$$

where:

* $Std(\cdot)$ denotes standard deviation.
* 252 represents the approximate number of trading days in a year.

Annualization enables consistent volatility interpretation across different time horizons.

The target is shifted ten trading days forward, ensuring that only historical information is used for prediction.

---

## 4.11 Feature Normalization

The generated features exhibit different numerical scales. Therefore, Min-Max normalization is applied to improve numerical stability and model convergence.

For a feature $x$,

$$
X_{scaled}
==========

\frac
{x-x_{min}}
{x_{max}-x_{min}}
$$

The transformation maps all feature values into the interval

$$
[0,1]
$$

while preserving their relative relationships.

---

## 4.12 Feature Engineering Output

After feature generation, each stock record contains raw market variables, trend indicators, momentum descriptors, volatility measures, volume-based indicators, and future volatility targets.

These engineered features provide a comprehensive representation of market behavior and serve as the input for multi-scale sequence construction and deep learning-based volatility forecasting.

# 5. Sequence Generation

## 5.1 Overview

Financial markets exhibit temporal dependencies across multiple time scales. Short-term historical observations often capture immediate market reactions and recent trading behavior, whereas long-term observations provide information regarding broader market trends and volatility dynamics. To effectively learn these complementary patterns, a multi-scale sequence generation strategy is adopted.

The proposed framework constructs two temporal sequences from the engineered feature set:

1. Short-Term Sequence
2. Long-Term Sequence

These sequences enable the forecasting model to simultaneously learn recent market behavior and extended historical dependencies for future volatility prediction.

---

## 5.2 Multi-Scale Temporal Representation

Let

$$
X_t=
[x_1,x_2,\ldots,x_F]
$$

represent the feature vector at trading day $t$, where $F$ denotes the total number of engineered features.

The historical feature matrix is represented as

$$
X=
[X_1,X_2,\ldots,X_T]
$$

where $T$ denotes the total number of trading observations.

A sliding-window mechanism is employed to generate fixed-length temporal sequences suitable for deep learning models.

---

## 5.3 Short-Term Sequence Construction

The short-term branch is designed to capture recent market fluctuations, momentum changes, and immediate volatility behavior.

A short window length of five trading days is adopted.

For each observation:

$$
S_t=
[X_{t-5},X_{t-4},X_{t-3},X_{t-2},X_{t-1}]
$$

where

$$
S_t
\in
\mathbb{R}^{5\times F}
$$

The short-term sequence provides information regarding recent market activity immediately preceding the prediction point.

---

## 5.4 Long-Term Sequence Construction

The long-term branch is designed to capture broader market dynamics, persistent trends, and extended volatility patterns.

A long window length of thirty trading days is employed.

The long-term sequence is defined as

$$
L_t=
[X_{t-30},X_{t-29},\ldots,X_{t-1}]
$$

where

$$
L_t
\in
\mathbb{R}^{30\times F}
$$

This representation enables the model to learn long-range temporal dependencies associated with future volatility behavior.

---

## 5.5 Forecasting Target Association

For each pair of generated sequences, the corresponding future volatility target is assigned as

$$
Y_t
===

Target_{10}(t)
$$

where $Target_{10}$ represents the future annualized 10-day volatility generated during the feature engineering stage.

Consequently, each training sample consists of

$$
(S_t,L_t,Y_t)
$$

where:

* $S_t$ denotes the short-term sequence.
* $L_t$ denotes the long-term sequence.
* $Y_t$ denotes the future volatility target.

---

## 5.6 Sliding Window Generation

The sequence generation process begins after the first thirty observations because the long-term branch requires thirty historical trading days.

For a stock containing $N$ observations, the total number of generated samples is

$$
Samples=N-30
$$

Each new trading day produces one additional training sample through the sliding-window mechanism.

This strategy maximizes the utilization of available historical information while preserving temporal continuity.

---

## 5.7 Stock Identifier Integration

Since multiple stocks are processed simultaneously, each generated sample is associated with a stock identifier.

The stock identifier is represented as

$$
StockID
\in
{0,1,2,\ldots,K-1}
$$

where $K$ denotes the number of selected stocks.

The identifier enables the forecasting framework to distinguish between sequences originating from different companies during model training.

---

## 5.8 Final Dataset Representation

After sequence generation, the resulting dataset consists of four components:

### Short-Term Sequences

$$
X_{short}
\in
\mathbb{R}^{N\times5\times F}
$$

---

### Long-Term Sequences

$$
X_{long}
\in
\mathbb{R}^{N\times30\times F}
$$

---

### Stock Identifiers

$$
StockIDs
\in
\mathbb{R}^{N}
$$

---

### Future Volatility Targets

$$
Y
\in
\mathbb{R}^{N}
$$

where $N$ denotes the total number of generated samples.

---

## 5.9 Sequence Generation Output

The final sequence dataset contains:

* Short-Term Feature Sequences (5 Days)
* Long-Term Feature Sequences (30 Days)
* Stock Identifiers
* Future Volatility Targets

The generated multi-scale temporal sequences serve as inputs to the proposed Multi-Branch Temporal Attention Framework, enabling the model to simultaneously learn short-term market behavior and long-term volatility dynamics for future stock volatility forecasting.

# 6. Proposed Multi-Branch Temporal Attention Framework

## 6.1 Overview

To accurately forecast future stock volatility, a deep learning architecture named **Multi-Branch Temporal Attention Framework (MBTAF)** is proposed. The framework is specifically designed to capture volatility patterns occurring at different temporal scales by simultaneously learning short-term market behavior and long-term market dynamics.

The proposed architecture consists of five major components:

1. Short-Term Temporal Learning Branch
2. Long-Term Temporal Learning Branch
3. Temporal Attention Modules
4. Multi-Branch Feature Fusion Layer
5. Volatility Forecasting Head

The overall objective of the framework is to learn discriminative temporal representations from historical stock sequences and estimate future realized volatility.

The model receives three inputs:

$$
X_{short}
\in
\mathbb{R}^{5\times F}
$$

$$
X_{long}
\in
\mathbb{R}^{30\times F}
$$

$$
StockID
$$

where $F$ denotes the number of engineered features.

---

## 6.2 Short-Term Temporal Learning Branch

Short-term market movements often contain valuable information regarding recent momentum changes, volatility bursts, and immediate trading behavior. To capture these patterns, a Bidirectional Long Short-Term Memory (BiLSTM) network is employed.

Given the short-term sequence

$$
X_{short}
=========

[x_1,x_2,\ldots,x_5]
$$

the BiLSTM processes information in both forward and backward directions:

$$
\overrightarrow{h_t}
====================

LSTM_f(x_t,\overrightarrow{h_{t-1}})
$$

$$
\overleftarrow{h_t}
===================

LSTM_b(x_t,\overleftarrow{h_{t+1}})
$$

The hidden representations are concatenated as

$$
h_t
===

[\overrightarrow{h_t};
\overleftarrow{h_t}]
$$

This operation enables the model to learn contextual information from the entire short-term sequence.

The resulting output representation is

$$
H_{short}
\in
\mathbb{R}^{5\times 2d}
$$

where $d$ denotes the hidden dimension.

---

## 6.3 Short-Term Temporal Attention

Not all historical observations contribute equally to future volatility prediction. Therefore, an attention mechanism is introduced to identify informative short-term temporal states.

Attention scores are computed as

$$
e_t=
W_aH_{short}+b_a
$$

The normalized attention weights are obtained using the softmax function:

$$
\alpha_t=
\frac
{\exp(e_t)}
{\sum_{i=1}^{T}
\exp(e_i)}
$$

The short-term context vector is calculated as

$$
C_{short}
=========

\sum_{t=1}^{T}
\alpha_tH_t
$$

This operation enables the framework to focus on important recent market events.

---

## 6.4 Long-Term Temporal Learning Branch

Long-term market behavior contains valuable information regarding trend persistence, cyclical movement, and volatility clustering. To capture these dependencies, a second Bidirectional LSTM branch processes the long-term sequence.

The long-term input is represented as

$$
X_{long}
========

[x_1,x_2,\ldots,x_{30}]
$$

The BiLSTM generates hidden representations:

$$
H_{long}
\in
\mathbb{R}^{30\times 2d}
$$

By processing a longer historical context, the network learns broader market dynamics associated with future volatility behavior.

---

## 6.5 Long-Term Temporal Attention

Similar to the short-term branch, an attention mechanism is applied to the long-term hidden representations.

The attention weights are computed as

$$
\beta_t=
Softmax(W_bH_{long})
$$

The long-term context vector is obtained as

$$
C_{long}
========

\sum_{t=1}^{T}
\beta_tH_t
$$

This mechanism identifies influential historical periods contributing to future market volatility.

---

## 6.6 Stock Representation Learning

Since the framework simultaneously processes multiple stocks, a trainable embedding layer is utilized to learn stock-specific characteristics.

Each stock identifier is transformed into a dense representation:

$$
E_s=
Embedding(StockID)
$$

where

$$
E_s
\in
\mathbb{R}^{d_e}
$$

and $d_e$ denotes the embedding dimension.

The embedding representation allows the model to learn company-specific trading behavior and volatility characteristics.

---

## 6.7 Multi-Branch Feature Fusion

After extracting short-term and long-term temporal representations, the corresponding context vectors are combined with the stock embedding.

The fused representation is defined as

$$
H_F=
[C_{short};
C_{long};
E_s]
$$

where:

* $C_{short}$ represents short-term temporal information.
* $C_{long}$ represents long-term temporal information.
* $E_s$ represents stock-specific information.

This fusion strategy enables the model to jointly learn multi-scale market behavior and stock characteristics.

---

## 6.8 Volatility Forecasting Head

The fused feature vector is passed through a series of fully connected layers to generate the final volatility estimate.

The nonlinear transformation is expressed as

$$
H_1=
ReLU(W_1H_F+b_1)
$$

$$
H_2=
ReLU(W_2H_1+b_2)
$$

Dropout regularization is applied between layers to reduce overfitting and improve generalization.

The final prediction is obtained as

$$
\hat{Y}
=======

W_oH_2+b_o
$$

where

$$
\hat{Y}
=======

\widehat{Target}_{10}
$$

represents the predicted future annualized volatility.

---

## 6.9 Output Representation

The proposed framework can be represented as

$$
f(X_{short},
X_{long},
StockID)
========

\widehat{Target}_{10}
$$

where:

* $X_{short}$ denotes the 5-day temporal sequence.
* $X_{long}$ denotes the 30-day temporal sequence.
* $StockID$ denotes the stock identifier.
* $\widehat{Target}_{10}$ denotes the predicted future volatility.

By integrating multi-scale temporal learning, bidirectional sequence modeling, attention-based feature aggregation, and feature fusion, the proposed Multi-Branch Temporal Attention Framework effectively captures both recent market fluctuations and long-term volatility dynamics for future stock volatility forecasting.

# 7. Model Training and Optimization

## 7.1 Overview

The proposed Multi-Branch Temporal Attention Framework is trained to predict future stock volatility using the generated short-term and long-term temporal sequences. During training, the model learns multi-scale temporal representations from historical market data while simultaneously identifying important observations through attention mechanisms.

A supervised learning strategy is employed in which the model receives historical feature sequences as inputs and predicts future annualized volatility. The training process utilizes a robust regression loss function, adaptive optimization, learning rate scheduling, and early stopping to improve forecasting performance and generalization capability.

---

## 7.2 Training Dataset

The generated sequence dataset consists of:

### Short-Term Input

$$
X_{short}
\in
\mathbb{R}^{N\times5\times F}
$$

---

### Long-Term Input

$$
X_{long}
\in
\mathbb{R}^{N\times30\times F}
$$

---

### Stock Identifiers

$$
StockID
\in
\mathbb{R}^{N}
$$

---

### Future Volatility Targets

$$
Y
\in
\mathbb{R}^{N}
$$

where:

* $N$ denotes the total number of samples.
* $F$ denotes the number of engineered features.

The objective is to learn a mapping from historical market behavior to future volatility.

---

## 7.3 Training and Testing Split

To evaluate forecasting performance, the generated dataset is divided into training and testing subsets.

Let

$$
N
$$

denote the total number of generated samples.

The training size is calculated as

$$
N_{train}
=========

0.70N
$$

and the testing size is

$$
N_{test}
========

0.30N
$$

This partition enables model development on the training data while reserving unseen samples for performance evaluation.

---

## 7.4 Mini-Batch Learning

Instead of processing the entire dataset simultaneously, mini-batch learning is adopted.

For each iteration, a batch of samples is selected:

$$
B=
{
(X_1,Y_1),
(X_2,Y_2),
\dots,
(X_m,Y_m)
}
$$

where $m$ denotes the batch size.

The batch size used in this study is

$$
BatchSize = 32
$$

Mini-batch learning improves computational efficiency and provides more stable gradient estimation during optimization.

---

## 7.5 Huber Loss Function

Future stock volatility may occasionally contain extreme fluctuations that can negatively influence model learning. To improve robustness against outliers, the Huber Loss function is employed.

The Huber Loss is defined as

$$
L_{\delta}(y,\hat{y})
=====================

\begin{cases}
\frac{1}{2}(y-\hat{y})^2,
&
|y-\hat{y}| \le \delta
\
\delta|y-\hat{y}|
-----------------

\frac{1}{2}\delta^2,
&
|y-\hat{y}| > \delta
\end{cases}
$$

where:

* $y$ denotes the actual volatility.
* $\hat{y}$ denotes the predicted volatility.
* $\delta$ represents the transition threshold.

Huber Loss combines the advantages of Mean Squared Error and Mean Absolute Error by maintaining sensitivity to small errors while reducing the influence of extreme deviations.

---

## 7.6 Optimization Strategy

The model parameters are optimized using the Adam optimizer.

The parameter update process is expressed as

$$
\theta_{t+1}
============

## \theta_t

\eta
\frac{m_t}
{\sqrt{v_t}+\epsilon}
$$

where:

* $\theta_t$ denotes model parameters.
* $\eta$ denotes the learning rate.
* $m_t$ represents first-order moment estimates.
* $v_t$ represents second-order moment estimates.

The learning rate used during training is

$$
LearningRate=10^{-4}
$$

Adam optimization provides efficient convergence and stable training for deep neural networks.

---

## 7.7 Learning Rate Scheduling

To further improve convergence, a Reduce-on-Plateau learning rate scheduler is employed.

When validation performance ceases to improve, the learning rate is updated according to

$$
LR_{new}
========

0.5\times LR_{old}
$$

This adaptive strategy enables finer parameter updates during later training stages and helps prevent optimization stagnation.

---

## 7.8 Regularization

To improve generalization capability and reduce overfitting, dropout regularization is incorporated within the forecasting head.

Dropout randomly deactivates neurons during training:

$$
H'
==

H
\odot
M
$$

where:

* $H$ denotes hidden representations.
* $M$ denotes a binary dropout mask.

The forecasting head employs dropout rates of 0.3 and 0.2 within successive fully connected layers.

---

## 7.9 Early Stopping

To prevent overfitting and unnecessary computation, an early stopping strategy is adopted.

Let

$$
L_{test}
$$

denote the testing loss.

Training is terminated when no improvement in testing loss is observed for a predefined number of consecutive epochs.

The patience parameter is set to

$$
Patience=10
$$

This mechanism ensures that the model retains the best-performing parameter configuration.

---

## 7.10 Best Model Selection

During training, the model achieving the lowest testing loss is stored as the optimal forecasting model.

The best model is selected according to

$$
BestModel
=========

\arg\min(L_{test})
$$

The corresponding parameters are saved and subsequently utilized for final evaluation.

---

## 7.11 Training Output

Upon completion of optimization, the trained framework learns:

* Short-term market dynamics from 5-day sequences.
* Long-term market behavior from 30-day sequences.
* Important temporal observations through attention mechanisms.
* Relationships between engineered financial indicators and future volatility.

The optimized model is subsequently evaluated using multiple regression metrics to assess forecasting accuracy and robustness on unseen stock market data.

# 8. Performance Evaluation

## 8.1 Overview

The effectiveness of the proposed Multi-Branch Temporal Attention Framework is evaluated using multiple regression metrics that quantify prediction accuracy, robustness, and goodness-of-fit. Since future stock volatility forecasting is formulated as a continuous regression problem, regression-based evaluation measures are employed to compare predicted volatility values with actual future volatility observations.

The evaluation is conducted on both training and testing datasets to assess learning capability and generalization performance. In addition to numerical metrics, visual analyses are performed to investigate prediction behavior and stock-wise forecasting performance.

---

## 8.2 Mean Absolute Error (MAE)

Mean Absolute Error measures the average magnitude of prediction errors regardless of their direction.

$$
MAE
===

\frac{1}{N}
\sum_{i=1}^{N}
|y_i-\hat{y}_i|
$$

where:

* $y_i$ denotes the actual volatility.
* $\hat{y}_i$ denotes the predicted volatility.
* $N$ denotes the total number of samples.

Lower MAE values indicate better forecasting accuracy.

---

## 8.3 Root Mean Squared Error (RMSE)

Root Mean Squared Error measures the square root of the average squared prediction error.

$$
RMSE
====

\sqrt{
\frac{1}{N}
\sum_{i=1}^{N}
(y_i-\hat{y}_i)^2
}
$$

RMSE penalizes larger forecasting errors more heavily and is commonly used to evaluate regression models.

Smaller RMSE values indicate improved predictive performance.

---

## 8.4 Huber Loss

Huber Loss evaluates forecasting error while maintaining robustness against outliers.

$$
L_{\delta}(y,\hat{y})
=====================

\begin{cases}
\frac{1}{2}(y-\hat{y})^2,
&
|y-\hat{y}| \le \delta
\
\delta |y-\hat{y}|
------------------

\frac{1}{2}\delta^2,
&
|y-\hat{y}| > \delta
\end{cases}
$$

where:

* $y$ represents the actual volatility.
* $\hat{y}$ represents the predicted volatility.
* $\delta$ denotes the transition threshold.

Lower Huber Loss values indicate more robust forecasting performance.

---

## 8.5 Coefficient of Determination (R²)

The coefficient of determination evaluates how effectively the model explains the variability of future volatility.

$$
R^2
===

## 1

\frac
{\sum_{i=1}^{N}(y_i-\hat{y}*i)^2}
{\sum*{i=1}^{N}(y_i-\bar{y})^2}
$$

where:

* $\bar{y}$ denotes the mean actual volatility.

An $R^2$ value closer to 1 indicates stronger predictive capability and better model fit.

---

## 8.6 Training and Testing Evaluation

The proposed framework is evaluated separately on:

### Training Dataset

The training dataset evaluation measures how effectively the model learns volatility patterns from historical market observations.

### Testing Dataset

The testing dataset evaluation assesses the model's ability to generalize to unseen market conditions and future volatility behavior.

For both datasets, the following metrics are computed:

* MAE
* RMSE
* Huber Loss
* R² Score

This dual evaluation provides insights into model learning performance and generalization capability.

---

## 8.7 Actual versus Predicted Analysis

To visually assess forecasting quality, actual future volatility values are compared with predicted volatility values.

The generated visualization illustrates:

$$
ActualVolatility
\quad vs \quad
PredictedVolatility
$$

A strong overlap between the two curves indicates accurate forecasting performance and effective temporal representation learning.

This analysis provides intuitive insight into the model's ability to track future volatility fluctuations.

---

## 8.8 Stock-Wise Performance Evaluation

Since the dataset contains multiple stocks, individual stock-level evaluation is also performed.

For each stock:

$$
MAE_s
$$

$$
RMSE_s
$$

$$
R^2_s
$$

are computed separately.

Stock-wise analysis enables the identification of stocks for which the forecasting framework performs particularly well or encounters greater difficulty.

The resulting visualizations compare actual and predicted volatility values for each stock independently.

---

## 8.9 Comparative Metric Visualization

To facilitate performance interpretation, a comparative bar chart is generated using the evaluation metrics obtained from training and testing datasets.

The visualization includes:

* MAE Comparison
* RMSE Comparison
* R² Comparison

This graphical representation provides a concise overview of model performance and generalization behavior.

---

## 8.10 Evaluation Outcome

The proposed Multi-Branch Temporal Attention Framework is comprehensively evaluated using MAE, RMSE, Huber Loss, and R² metrics. Lower error values and higher R² scores indicate superior forecasting performance.

The combination of quantitative metrics and visual analyses enables a thorough assessment of the framework's capability to model complex volatility dynamics and predict future stock market volatility from multi-scale temporal representations.

The obtained experimental results are presented and discussed in the subsequent section to demonstrate the effectiveness of the proposed forecasting framework.


# Full Pipeline

```text
┌─────────────────────────────────────────────────────┐
│        India Stock Data (NSE 1990–2020)             │
│ Open, High, Low, Close, VWAP, Volume, Turnover      │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│              Stock Quality Evaluation               │
├─────────────────────────────────────────────────────┤
│ • Historical Data Availability                      │
│ • Missing Value Ratio                               │
│ • Zero Volume Ratio                                 │
│ • Duplicate Date Analysis                           │
│ • Trading Activity Assessment                       │
│ • Trading Score Computation                         │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│                  Stock Selection                    │
├─────────────────────────────────────────────────────┤
│ • Rank Stocks by Trading Score                      │
│ • Select Top-5 Active Stocks                        │
│ • High Liquidity and Long Historical Records        │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│                Data Preprocessing                   │
├─────────────────────────────────────────────────────┤
│ • Equity (EQ) Series Filtering                      │
│ • Date Conversion and Sorting                       │
│ • Duplicate Removal                                 │
│ • Missing Value Imputation                          │
│ • Numeric Conversion                                │
│ • Data Validation                                   │
│ • Outlier Clipping (1%–99%)                         │
│ • Stock ID Generation                               │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│                 Feature Engineering                 │
├─────────────────────────────────────────────────────┤
│ Return Features                                     │
│ • Return                                            │
│ • LogReturn                                         │
│                                                     │
│ Trend Features                                      │
│ • MA10                                              │
│ • MA20                                              │
│ • EMA10                                             │
│ • EMA20                                             │
│                                                     │
│ Momentum Features                                   │
│ • RSI                                               │
│ • Momentum_10                                       │
│ • ROC_10                                            │
│                                                     │
│ Volatility Features                                 │
│ • Volatility_10                                     │
│ • ATR                                               │
│ • BB_Width                                          │
│                                                     │
│ Volume Features                                     │
│ • Volume_Change                                     │
│ • Volume_MA_10                                      │
│ • Volume_Ratio                                      │
│                                                     │
│ Price Action Features                               │
│ • HighLow_Spread                                    │
│ • CloseOpen_Spread                                  │
│ • VWAP_Close_Diff                                   │
│ • Rolling_Range_10                                  │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│         Future Volatility Target Generation         │
├─────────────────────────────────────────────────────┤
│ • Rolling Return Volatility                         │
│ • 10-Day Future Volatility                          │
│ • Annualized Volatility Estimation                  │
│                                                     │
│ Target_10                                           │
│ = Future 10-Day Annualized Volatility               │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│                Feature Normalization                │
├─────────────────────────────────────────────────────┤
│ • Min-Max Scaling                                   │
│ • Feature Range Mapping to [0,1]                    │
│ • Improved Training Stability                       │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│             Multi-Scale Sequence Generation         │
├─────────────────────────────────────────────────────┤
│ Short-Term Branch                                   │
│ • 5-Day Sliding Window                              │
│                                                     │
│ Long-Term Branch                                    │
│ • 30-Day Sliding Window                             │
│                                                     │
│ Generate:                                           │
│ • Short Sequences                                   │
│ • Long Sequences                                    │
│ • Stock IDs                                         │
│ • Future Volatility Targets                         │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│     Proposed Multi-Branch Temporal Attention        │
│                     Framework                       │
├─────────────────────────────────────────────────────┤
│                                                     │
│ Short-Term Sequence (5 Days)                        │
│                │                                    │
│                ▼                                    │
│      Bidirectional LSTM Branch                      │
│                │                                    │
│                ▼                                    │
│         Temporal Attention                          │
│                │                                    │
│                ▼                                    │
│          Short Context Vector                       │
│                                                     │
│ --------------------------------------------------  │
│                                                     │
│ Long-Term Sequence (30 Days)                        │
│                │                                    │
│                ▼                                    │
│      Bidirectional LSTM Branch                      │
│                │                                    │
│                ▼                                    │
│         Temporal Attention                          │
│                │                                    │
│                ▼                                    │
│           Long Context Vector                       │
│                                                     │
│ --------------------------------------------------  │
│                                                     │
│ Stock ID                                            │
│      │                                               │
│      ▼                                               │
│ Stock Embedding Layer                               │
│      │                                               │
│      ▼                                               │
│ Embedded Stock Representation                       │
│                                                     │
│ --------------------------------------------------  │
│                                                     │
│ Multi-Branch Feature Fusion                         │
│                                                     │
│ [Short Context + Long Context + Embedding]          │
│                         │                           │
│                         ▼                           │
│                 Fully Connected Layers              │
│                         │                           │
│                         ▼                           │
│                Future Volatility Output             │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│              Model Training Stage                   │
├─────────────────────────────────────────────────────┤
│ • Train-Test Split (70:30)                          │
│ • Mini-Batch Learning (Batch Size = 32)             │
│ • Huber Loss Optimization                           │
│ • Adam Optimizer                                    │
│ • ReduceLROnPlateau Scheduler                       │
│ • Early Stopping                                    │
│ • Best Model Checkpoint Selection                   │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│             Performance Evaluation                  │
├─────────────────────────────────────────────────────┤
│ • Mean Absolute Error (MAE)                         │
│ • Root Mean Squared Error (RMSE)                    │
│ • Huber Loss                                        │
│ • R² Score                                          │
│ • Actual vs Predicted Analysis                      │
│ • Stock-Wise Evaluation                             │
│ • Training vs Testing Comparison                    │
└─────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│        Future Stock Volatility Forecasts            │
│                                                     │
│     Predicted 10-Day Annualized Volatility          │
└─────────────────────────────────────────────────────┘
```