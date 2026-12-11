
# ORION | Forecasting & Pricing Intelligence

### Hotel Demand Forecasting & Dynamic Pricing Engine

Developed by Julia Fischer

## Project Overview

ORION is a hospitality predictive intelligence application
designed to support revenue management decisions through
demand forecasting, revenue projections and dynamic pricing.

While ATLAS focuses on historical hotel performance,
ORION extends this approach into predictive analytics
and pricing decision support.

The application combines hospitality domain expertise,
machine learning, statistical modelling and interactive
business intelligence.

## Business Objectives

- Anticipate future hotel occupancy.
- Monitor booking pace and net pickup.
- Forecast room revenue, ADR and RevPAR.
- Estimate the impact of cancellations.
- Recommend daily pricing adjustments.
- Compare alternative pricing strategies.
- Evaluate price sensitivity and revenue opportunities.
- Support data-driven revenue management decisions.

## Hotel Profile

| Attribute | Value |
|-----------|-------|
| Hotel | The Atlas Hotel |
| Location | Lisbon, Portugal |
| Category | Four-star hotel |
| Inventory | 180 rooms |
| Historical start | January 2024 |
| Simulation date | December 1, 2026 |
| Forecast horizon | 90 days |
| Forecast end | February 28, 2027 |
| Booking records | 184,202 |

All hotel information and booking records are synthetic.

Each booking record represents one room night rather
than an entire guest stay.

## Core Functionalities

### Executive Overview

- On The Books occupancy and revenue
- Forecast occupancy
- Forecast room revenue
- Forecast ADR and RevPAR
- Optimized revenue
- Potential revenue uplift
- Predictive model performance

### Booking Pace

- Historical booking snapshots
- Booking lead time analysis
- Same Time Last Year comparison (STLY)
- Room night and revenue variance

### Pickup Analysis

- Net room night pickup
- Net revenue pickup
- Cancellation-adjusted calculations
- Configurable pickup windows
- CSV report export

### Demand Forecasting

- Custom Ridge Regression model
- Feature engineering
- Regularized model training
- 90-day occupancy forecasting
- Expected net pickup
- Remaining inventory
- Historical backtesting
- Baseline model comparison

### Revenue Forecasting

- Existing booking revenue
- Estimated booking retention
- Expected cancellation losses
- Future booking ADR estimation
- Projected room revenue
- Financial forecast validation

### Dynamic Pricing Engine

- Daily pricing recommendations
- Seven candidate pricing adjustments
- Inventory-constrained optimization
- Constant elasticity demand modelling
- Preservation of existing reservation rates
- Potential revenue uplift analysis

### Scenario Simulator

- Interactive price adjustment
- Configurable price sensitivity
- Uniform versus dynamic pricing strategies
- Revenue, occupancy, ADR and RevPAR comparison
- Elasticity sensitivity analysis
- Downloadable scenario reports

## Machine Learning Methodology

ORION implements a custom Ridge Regression model
using NumPy.

Predictive features include:

- Month and day of the week
- Seasonality
- Weekend effects
- Simulated special events
- Booking lead time
- On The Books room nights
- Seven-day net pickup
- Reference room rates
- Room inventory

The model uses feature transformations, interaction
terms, standardization and L2 regularization.

Historical booking snapshots exclude booking and
cancellation activity occurring after the snapshot
cutoff.

Training uses completed historical stay dates only.

A chronological backtest is performed before the
final model is trained on all available historical data.

## Model Validation

Historical backtest: 90 days starting September 1, 2026.

| Demand Metric | Result |
|---------------|--------|
| Mean Absolute Error | 4.80 rooms |
| Root Mean Squared Error | 6.28 rooms |
| Occupancy Error | 2.67 percentage points |
| OTB Baseline MAE | 75.74 rooms |
| Seasonal Baseline MAE | 10.20 rooms |
| MAE Reduction vs. Seasonal Baseline | 52.94% |

### Revenue Model Validation

| Revenue Metric | Result |
|----------------|--------|
| Daily Revenue MAE | EUR 822.89 |
| Revenue RMSE | EUR 1,075.30 |
| Revenue WAPE | 3.35% |
| Revenue Bias | -0.87% |

These results describe performance on a single
synthetic historical backtest and do not establish
predictive accuracy in a real hotel.

## Forecast Results

90-day forecast as of December 1, 2026.

| KPI | Result |
|-----|--------|
| Available Room Nights | 16,200 |
| On The Books Room Nights | 4,817 |
| OTB Occupancy | 29.73% |
| Forecast Room Nights | 10,160 |
| Forecast Occupancy | 62.72% |
| Expected Net Pickup | 5,343 |
| OTB Revenue | EUR 620,027.38 |
| Expected Cancellation Loss | EUR 35,930.50 |
| Expected New Booking Revenue | EUR 705,929.16 |
| Forecast Room Revenue | EUR 1,290,026.04 |
| Forecast ADR | EUR 126.97 |
| Forecast RevPAR | EUR 79.63 |

## Pricing Optimization Results

| KPI | Baseline | Optimized |
|-----|----------|-----------|
| Revenue | EUR 1,290,026.04 | EUR 1,314,726.21 |
| Occupancy | 62.72% | 63.08% |
| ADR | EUR 126.97 | EUR 128.66 |
| RevPAR | EUR 79.63 | EUR 81.16 |

**Potential simulated revenue uplift: EUR 24,700.17 (+1.91%)**

### Elasticity Sensitivity Analysis

| Assumption | Potential Revenue Uplift |
|------------|--------------------------|
| Low price sensitivity | +2.43% |
| Base price sensitivity | +1.91% |
| High price sensitivity | +1.87% |

These are simulated outcomes under assumed price
elasticities, not verified commercial results.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Application and business logic |
| NumPy | Machine learning and numerical modelling |
| Pandas | Data processing and feature engineering |
| SQLite | Relational database |
| SQL | Historical booking analysis |
| Streamlit | Interactive web application |
| Plotly | Interactive data visualization |
| Git | Version control |
| TOML | Application theme configuration |

## Project Architecture

    project-orion/
    |
    |-- .streamlit/
    |   |-- config.toml
    |
    |-- app.py
    |-- init_db.py
    |-- generate_data.py
    |-- booking_pace.py
    |-- demand_model.py
    |-- forecast.py
    |-- revenue_forecast.py
    |-- pricing_engine.py
    |-- scenario_simulator.py
    |-- requirements.txt
    |-- .gitignore
    |-- README.md

### Application Workflow

    Synthetic Booking Data
             |
             v
       SQLite Database
             |
             v
      Booking Pace & Pickup
             |
             v
       Feature Engineering
             |
             v
       Ridge Regression
             |
             v
        Demand Forecast
             |
             v
        Revenue Forecast
             |
             v
       Pricing Optimization
             |
             v
       Scenario Simulation
             |
             v
      Interactive Dashboard

## Installation

Clone this repository and open the project directory.

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Launch the application:

    python -m streamlit run app.py

The application automatically initializes the database
and generates synthetic data when the database is absent.

Open in your browser:

    http://localhost:8501

## Testing and Validation

The project includes validation checks for:

- Database integrity
- Booking snapshot consistency
- Pickup calculations
- Forecast inventory constraints
- Chronological model evaluation
- Financial reconciliation
- Baseline scenario consistency
- Existing booking revenue preservation
- Pricing optimization
- Elasticity sensitivity analysis

The application also supports manual functional
testing of dashboard navigation, date filters,
interactive simulations and CSV reporting.

## Current Limitations

ORION is a functional portfolio MVP, not a
production-ready Revenue Management System.

- All booking data is synthetic.
- The simulation uses a fixed reference date.
- Forecasting is limited to a 90-day horizon.
- Model validation uses one historical test period.
- Predictions estimate occupied rooms rather than
  unconstrained market demand.
- Price elasticities are assumed, not empirically
  estimated from real customer behaviour.
- Pricing recommendations represent adjustments
  to estimated new booking ADR, not room-type BAR.
- Optimization focuses on room revenue, not profit.
- Cancellation losses use proportional revenue estimates.
- No live PMS, competitor or market data integrations.
- No automated distribution of recommended rates.

## Future Development

- Rolling-origin model validation
- Forecast uncertainty and prediction intervals
- Alternative machine learning models
- Empirical price elasticity estimation
- Room type and market segment forecasting
- Competitive rate intelligence
- Profit-based pricing optimization
- Live PMS and channel manager integrations
- Automated forecast updates
- Revenue manager approval workflows

## About the Developer

Julia Fischer

Hotel Operations Manager with a Bachelor's degree
in Hospitality Management, an MBA and a Master's
in Revenue Management and Hospitality.

Professional interests include hospitality technology,
revenue management, predictive analytics, business
intelligence and product development.

ORION was developed as a hands-on portfolio project
combining hospitality domain expertise with
AI-assisted software development.

## Hospitality Technology Portfolio

- ATLAS — Revenue Intelligence
- ORION — Forecasting & Pricing Intelligence

## Disclaimer

The Atlas Hotel and all associated booking data
are fictional.

No confidential hotel information or real guest
records have been used.

This project is intended for educational,
demonstration and professional portfolio purposes.

## Project Status

Version 0.1 — Functional MVP
