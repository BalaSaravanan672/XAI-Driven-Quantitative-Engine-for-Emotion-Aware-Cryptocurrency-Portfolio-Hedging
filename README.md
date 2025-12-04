XAI Crypto Hedging Engine

A multi-modal, emotion-driven risk management system powered by deep learning and explainable AI.

⸻

Overview

This project combines social-media sentiment and visual-emotion analysis to build an adaptive hedging engine for crypto markets.
It extracts text-based sentiment from Twitter and facial-emotion cues from TikTok, then fuses them into a unified Crowd Emotion Index (CEI).

The CEI is used by a GRU-based volatility predictor to adjust hedge sizes dynamically during emotionally stressed market conditions.

An XAI layer using SHAP provides interpretability, showing which emotional signals (fear spikes, negative sentiment, etc.) influenced hedging decisions.

⸻

Key Features

Twitter NLP Pipeline
	•	Transformer-based sentiment classification
	•	Noise removal, tokenization, temporal aggregation

TikTok Facial Emotion Recognition
	•	CNN-based emotion classifier
	•	Frame sampling, face detection, emotion scoring

Crowd Emotion Index (CEI)
	•	Fusion of text and visual emotion signals
	•	Captures real-time collective market psychology

GRU Volatility Predictor
	•	Short-term volatility forecasting
	•	Dynamic hedge sizing based on emotional risk

Explainable AI (SHAP)
	•	Feature-level explanations
	•	Identifies emotional triggers causing hedging actions

Backtesting Engine
	•	Compares hedged and unhedged portfolios
	•	Metrics include Sharpe Ratio, Maximum Drawdown, volatility drag

⸻

Results
	•	Significant reduction in Maximum Drawdown during high-volatility events
	•	Approximately 2× improvement in Sharpe Ratio vs. a non-hedged benchmark
	•	CEI reliably detects fear-driven volatility clusters
	•	SHAP clearly highlights emotion-level drivers behind hedge decisions

⸻

Tech Stack
	•	Python
	•	PyTorch / TensorFlow
	•	HuggingFace Transformers
	•	OpenCV
	•	GRU / RNN
	•	SHAP
	•	Pandas, NumPy

⸻

Repository Structure

XAI_CRYPTO_ENGINE/
|
|-- data/
|   |-- processed/
|   |   `-- cei.csv
|   |
|   `-- raw/
|       |-- binance_ohlcv.csv
|       |-- sample_tweets.csv
|       `-- cei.csv
|
|-- models/
|
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_text_model_dev.ipynb
|   |-- 03_cv_model_dev.ipynb
|   |-- 04_cei_fusion_testing.ipynb
|   |-- 05_gru_volatility_model.ipynb
|   `-- 06_xai_shap_analysis.ipynb
|
|-- src/
|   |-- __pycache__/
|   |-- layer_2_analysis/
|   |-- layer_3_fusion/
|   |-- layer_4_prediction/
|   |-- layer_5_hedging/
|   |-- utils/
|   |-- generate_raw_data.py
|   |-- main.py
|   `-- __init__.py
|
|-- tests/
|   |-- __pycache__/
|   |-- test_cei_calculator.py
|   |-- test_hedging_logic.py
|   `-- test_text_pipeline.py
|
|-- venv/
|-- bin/
|-- etc/
|-- share/
|
|-- .gitignore
|-- package.json
|-- pycache_info
|-- README.md
`-- requirements.txt
