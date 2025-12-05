import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax
import pandas as pd

# --- 1. Load Model and Tokenizer ---
# We use a RoBERTa model pre-trained on a massive dataset of tweets.
# This is ideal for your project.
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval() # Set model to evaluation mode

print(f"Loaded model: {MODEL_NAME}")

def process_text_pipeline(texts: list[str]) -> pd.DataFrame:
    """
    Analyzes a list of text strings (tweets) and returns a DataFrame
    with sentiment probabilities and the final S_text score.
    
    This function implements the logic from your paper.
    """
    results = []
    
    with torch.no_grad(): # Disable gradient calculation for inference
        for text in texts:
            # 1. Tokenize the input text
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
            
            # 2. Get model output (logits)
            outputs = model(**inputs)
            logits = outputs.logits[0]
            
            # 3. Convert logits to probabilities using softmax
            probabilities = softmax(logits, dim=0)
            
            # 4. Extract probabilities based on the model's config
            # This model is trained to output: [negative, neutral, positive]
            p_neg = probabilities[0].item()
            p_neu = probabilities[1].item()
            p_pos = probabilities[2].item()
            
            # 5. Calculate the S_text score as defined in your paper 
            # S_text = P_pos - P_neg
            s_text = p_pos - p_neg
            
            results.append({
                "text": text,
                "p_neg": p_neg,
                "p_neu": p_neu,
                "p_pos": p_pos,
                "s_text": s_text
            })
            
    return pd.DataFrame(results)

# --- 2. Example Usage (Simulating 'sample_tweets.csv') ---

if __name__ == "__main__":
    # These are our simulated tweets from Stage 1, Layer 1.
    sample_tweets = [
        "BTC is absolutely crashing, this is a disaster! Selling everything.", # Very Negative
        "Looks like $ETH is holding support at $3000. Cautiously optimistic.", # Slightly Positive/Neutral
        "TO THE MOON! 🚀🚀🚀 $DOGE IS UNSTOPPABLE! BUY BUY BUY!", # Very Positive
        "Just read a whitepaper on a new L2, looks interesting." # Neutral
    ]
    
    # Run the pipeline
    sentiment_results = process_text_pipeline(sample_tweets)
    
    print("\n--- Sentiment Analysis Results ---")
    print(sentiment_results)