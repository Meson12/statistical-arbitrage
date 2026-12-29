# Statistical Arbitrage Research

A reproducible research toolkit for studying pairs trading and mean reversion using historical price series.

## Features
- Estimate hedge ratios with ordinary least squares
- Construct a spread and standardise it into a rolling z-score
- Generate transparent entry/exit signals
- Simulate a simple lagged pairs strategy with turnover costs
- Measure spread stationarity using an ADF-style regression statistic (educational approximation; not a replacement for a validated econometrics package)
- Unit tests for core calculations

## Setup
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

See `example.py` for a synthetic demonstration.

## Method and caveats
The hedge ratio is estimated on the supplied sample in this baseline implementation. For honest out-of-sample research, estimate it on a training window and freeze or roll it using only past data. Signals are shifted one period before returns are applied. The simulator ignores borrow constraints, dividends, market impact, asynchronous markets and corporate actions. Cointegration tests require careful specification; this project’s regression statistic is explicitly a screening aid, not a formal Engle–Granger p-value.
