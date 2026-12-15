
# JRBA Section 2 — AI/ML Developer

AI/ML practical assessment for customer churn prediction and support ticket classification at Malligai Fibernet.

## Project structure

- prep.py — Customer data cleaning and EDA
- train.py — Churn prediction and fairness evaluation
- tickets.py — Support ticket classification
- ml_utils.py — ML helper functions
- data/ — Customer and ticket datasets
- MODEL_CARD.md — Model documentation

## Requirements

Install dependencies:

```powershell
pip install -r requirements.txt
```

## How to run

| Command | Purpose |
|---|---|
| `python prep.py` | Clean customer data and generate EDA |
| `python train.py` | Train and evaluate churn models |
| `python tickets.py "Net not working"` | Classify a support ticket |

## Ticket categories

- billing
- installation
- no_connection
- slow_speed

Uncertain predictions are sent to a human support agent.
