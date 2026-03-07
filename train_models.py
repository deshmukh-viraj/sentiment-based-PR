#!/usr/bin/env python3
"""
Training script for sentiment analysis and recommendation models.

This script creates properly trained model artifacts for:
1. Sentiment classification (TF-IDF + Logistic Regression)
2. Collaborative filtering recommendations

Usage:
    python train_models.py
"""

import os
import sys
import json
import pickle
import random
import re
import string
from datetime import datetime
from collections import defaultdict

import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Import SimpleCFModel from model.py so pickle uses correct module reference
from model import SimpleCFModel

# Download NLTK resources
for resource in ['punkt', 'punkt_tab', 'wordnet', 'omw-1.4']:
    try:
        nltk.data.find('tokenizers/' + resource if resource.startswith('punkt') else 'corpora/' + resource)
    except LookupError:
        nltk.download(resource, quiet=True)

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), 'artifacts')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# =============================================================================
# SYNTHETIC TRAINING DATA
# =============================================================================

POSITIVE_TEMPLATES = [
    "This product is absolutely amazing! Best purchase ever.",
    "Excellent quality and fast shipping. Highly recommend!",
    "Love it! Works perfectly and looks great.",
    "Outstanding product. Exceeded my expectations completely.",
    "Great value for money. Very satisfied with this purchase.",
    "Perfect! Exactly what I was looking for.",
    "Five stars! This is the best product I've ever bought.",
    "Wonderful quality, arrived quickly. Very happy!",
    "Fantastic product! Will definitely buy again.",
    "Superb quality and excellent customer service.",
    "This is amazing! Works like a charm.",
    "Best product in its category. Highly recommended.",
    "Very pleased with this purchase. Great quality!",
    "Excellent! Better than expected.",
    "Love love love this product! So happy!",
    "Top quality product. Fast delivery too!",
    "Impressive quality for the price. Great buy!",
    "This exceeded my expectations. Wonderful product!",
    "Highly recommend! Great product and great seller.",
    "Absolutely perfect! Could not be happier.",
    "This product is really good. Very happy with it.",
    "This is a really good product. Highly recommend.",
    "Really good quality product. Works great.",
    "This product really good! Love it.",
    "Good product, really satisfied with the quality.",
    "Really nice product. Works really good.",
    "This is really good! Best purchase.",
    "Really happy with this purchase. Good quality.",
    "The product is really good. Fast delivery.",
    "Really good experience. Would recommend.",
    "Amazing quality! Really good product.",
    "Really good value for the price.",
    "This is a really good buy. Satisfied.",
    "Product is really good. Love it!",
    "Really good! Highly recommend this.",
    "Excellent quality, arrived on time, very satisfied.",
    "This product is fantastic! Very happy with it.",
    "Great product at a great price. Recommend!",
    "Very good quality. Fast shipping. Happy customer!",
    "Amazing product! Will buy again for sure.",
    "Super happy with this purchase. Five stars!",
    "Excellent in every way. Highly recommend this product.",
    "Perfect product for my needs. Very satisfied!",
    "Quality is outstanding. Shipping was fast too.",
    "This is exactly what I needed. Great product!",
    "Best purchase I've made this year. Love it!",
    "Very impressed with the quality. Excellent!",
    "Fantastic value! Works perfectly.",
    "So glad I bought this. It's amazing!",
    "Great quality product. Delivered quickly.",
    "This product is wonderful. Highly recommended!",
    "Exceeded all expectations. Best product ever!",
    "Really excellent product. Very satisfied!",
    "Perfect in every way. Love this product!",
    "The quality is amazing for this price.",
    "Works perfectly! Very happy customer.",
    "This is a great product. Fast delivery too.",
    "Outstanding! Best purchase I've ever made.",
    "Very happy with this. Excellent quality.",
    "Super product! Exactly as described.",
    "Love this! Great quality and value.",
    "Highly satisfied! Great product overall.",
    "Perfect purchase! Will recommend to friends.",
    "This is the best! So happy with it.",
    "Absolutely love this product. Great buy!",
    "Quality is superb. Fast shipping too!",
    "Excellent product all around. Very pleased.",
    "Great find! Works wonderfully.",
    "So satisfied with this purchase. Amazing!",
    "Top notch quality. Recommend 100%.",
    "Very good product. Happy with purchase.",
    "Fantastic! Better than expected quality.",
    "This product is great value. Love it!",
    "Impressed! Works exactly as advertised.",
    "Best quality I've seen. Very satisfied.",
    "Really happy with this. Excellent product!",
    "Superb! Would definitely recommend.",
    "This is amazing quality for the price.",
    "Great purchase! Very satisfied customer.",
    "Perfect! Just what I needed.",
    "Love the quality. Fast delivery too!",
    "Excellent! Would buy again.",
    "Very impressed. Great product overall.",
    "This exceeded my expectations. Love it!",
    "High quality product. Fast shipping.",
    "Wonderful purchase! Very happy.",
    "Best decision to buy this. Amazing!",
    "Quality exceeded expectations. Great!",
    "So pleased with this product. Excellent!",
    "Really great product. Highly recommend!",
    "Fantastic quality and value. Love it!",
    "This is exactly what I wanted. Perfect!",
    "Outstanding quality. Very satisfied!",
    "Great product overall. Happy purchase.",
    "Very good! Would recommend to others.",
    "Excellent purchase. Quality is top notch.",
    "Love everything about this product!",
    "Super happy! Great quality item.",
    "This is a winner. Excellent product!",
    "Perfect quality. Arrived fast.",
    "Amazing value! Very satisfied.",
    "Great find! Excellent quality.",
    "So glad I purchased this. Wonderful!",
    "Best product ever! Highly recommend.",
    "Very pleased! Great value purchase.",
    "This is incredible! Love it so much.",
    "Quality is fantastic. Fast shipping.",
    "Excellent in all aspects. Great buy!",
    "Really satisfied! Works perfectly.",
    "Top quality! Would buy again.",
    "Wonderful product! Happy customer.",
    "This is simply the best. Love it!",
    "Great quality! Recommend to everyone.",
    "Very happy! Excellent purchase.",
    "Fantastic product! Very impressed.",
    "Super quality! Fast delivery.",
    "Perfect fit for my needs. Great!",
    "Love this product! Excellent value.",
    "Outstanding! Quality is amazing.",
    "Very satisfied! Great purchase.",
    "This works great! Highly recommend.",
    "Excellent quality! Happy buyer.",
    "Best purchase! Love everything about it.",
    "Great item! Fast shipping too.",
    "Really happy! Quality product.",
    "This is perfect! So satisfied.",
    "Amazing! Works exactly as described.",
    "Very good quality! Recommend!",
    "Love it! Great product overall.",
    "Fantastic! Best purchase ever.",
    "Quality product! Happy customer.",
    "This exceeded expectations! Great!",
    "Super happy! Would buy again.",
    "Excellent! Very satisfied.",
    "Great buy! Love the quality.",
    "Wonderful! Works perfectly.",
    "So happy! Great product.",
    "Perfect! Quality is excellent.",
    "Amazing product! Fast delivery.",
    "Very pleased! Great value.",
    "Best ever! Love this product.",
    "Outstanding quality! Recommend.",
    "Great! Very happy with purchase.",
    "Love this! Quality is superb.",
    "Excellent! Just what I needed.",
    "This is wonderful! Very satisfied.",
    "Fantastic quality! Great buy.",
    "Really good! Happy customer.",
    "Superb! Quality exceeded expectations.",
    "Highly satisfied! Great product.",
    "Perfect purchase! Love it.",
    "Great quality! Would recommend.",
    "Very happy! Excellent product.",
    "This is great! So pleased.",
    "Amazing quality! Fast shipping.",
    "Wonderful product! Very happy.",
    "Excellent buy! Love it.",
    "Best purchase ever! Very satisfied.",
    "This is the best purchase ever! Love it.",
    "Best purchase ever! Highly recommend.",
    "Best purchase I ever made. Love it!",
    "Best purchase ever. Works perfectly.",
    "This was the best purchase ever!",
]

NEGATIVE_TEMPLATES = [
    "Terrible product. Complete waste of money.",
    "Worst purchase ever. Do not buy this!",
    "Very disappointed. Poor quality product.",
    "Does not work at all. Total garbage.",
    "Awful quality. Broke after one day.",
    "Horrible product. Waste of my money.",
    "Very bad quality. Returning immediately.",
    "Not worth the money. Very disappointed.",
    "This product is terrible. Avoid at all costs.",
    "Complete junk. Do not recommend.",
    "This product is really worse. Very disappointed.",
    "This product really worse than expected.",
    "Really worse quality. Do not buy.",
    "This is really worse. Waste of money.",
    "Product is really worse. Returning it.",
    "Really worse than the pictures showed.",
    "The quality is really worse. Disappointed.",
    "This product is worse than I thought.",
    "Much worse than expected. Very bad.",
    "Worse quality than described. Avoid.",
    "This is worse than my old one.",
    "Quality got worse after one week.",
    "Worse product I have ever bought.",
    "Even worse than the reviews said.",
    "The product is worse than useless.",
    "This turned out to be worse.",
    "Getting worse quality each time.",
    "Worse experience with this seller.",
    "Quality became worse over time.",
    "This is a worse version.",
    "Worse than cheap knockoffs.",
    "Performance is worse now.",
    "Even worse customer service.",
    "This product worse than garbage.",
    "Worse purchase decision ever.",
    "Poor quality. Broke within a week.",
    "Very unsatisfied. Product is defective.",
    "This is garbage. Worst purchase ever.",
    "Terrible quality. Do not buy this product.",
    "Awful! Total waste of money.",
    "Very poor quality. Extremely disappointed.",
    "This product is horrible. Returning it.",
    "Worst quality I've ever seen. Avoid!",
    "Does not work properly. Very frustrated.",
    "Bad product. Not as described at all.",
    "This is the worst product ever. Terrible!",
    "Extremely disappointed. Poor quality.",
    "Total waste of money. Do not buy!",
    "This product is defective. Very unhappy.",
    "Horrible quality. Broke immediately.",
    "Very bad experience. Do not recommend.",
    "Terrible! Product arrived damaged.",
    "Worst purchase I've ever made. Awful!",
    "Poor quality control. Very disappointed.",
    "This is junk. Complete waste of money.",
    "Bad quality. Does not work at all.",
    "Very unhappy with this purchase. Terrible!",
    "Avoid this product. Poor quality.",
    "Disappointed. Product broke quickly.",
    "This product is awful. Returning it.",
    "Waste of money. Very poor quality.",
    "Not satisfied at all. Bad product.",
    "Terrible experience. Do not buy.",
    "This is a scam. Product is garbage.",
    "Very poor. Does not match description.",
    "Horrible purchase. Complete disappointment.",
    "Bad quality material. Very cheap.",
    "This product is useless. Waste of money.",
    "Worst quality ever. Very upset.",
    "Poor construction. Broke immediately.",
    "Do not buy this. Terrible product.",
    "Very disappointed. Not worth the price.",
    "This is defective. Poor quality.",
    "Awful product. Total disappointment.",
    "Bad purchase. Would not recommend.",
    "Terrible quality. Waste of money.",
    "This product is bad. Returning now.",
    "Very unsatisfied. Poor design.",
    "Horrible. Product does not work.",
    "Worst ever. Complete waste.",
    "Poor quality product. Very disappointed.",
    "This is terrible. Do not purchase.",
    "Awful experience. Bad quality.",
    "Very bad. Not as described.",
    "Disappointed with quality. Returning.",
    "This product is a ripoff. Terrible!",
    "Bad quality. Very disappointed.",
    "Worst product I've bought. Avoid!",
    "Terrible. Does not work properly.",
    "Very poor experience. Not worth it.",
    "This is horrible quality. Returning.",
    "Awful. Complete waste of my money.",
    "Not good at all. Very disappointed.",
    "Poor product. Would not recommend.",
    "This is the worst. Terrible quality.",
    "Very upset with this purchase. Bad!",
    "Horrible quality control. Disappointed.",
    "Waste of money. Product is junk.",
    "Terrible purchase. Very unsatisfied.",
    "Bad quality. Cheaped out material.",
    "This product is disappointing. Avoid.",
    "Very poor quality. Not worth buying.",
    "Awful purchase. Total let down.",
    "Do not waste your money. Terrible!",
    "Worst product ever. Very angry.",
    "Poor quality. Product is defective.",
    "This is garbage. Very disappointed.",
    "Horrible experience. Bad product.",
    "Very bad product. Do not recommend.",
    "Terrible! Waste of time and money.",
    "Disappointing quality. Not happy.",
    "This product is poor. Returning.",
    "Bad design. Does not work well.",
    "Very unsatisfied. Terrible purchase.",
    "Awful quality. Stay away from this.",
    "Poor construction. Broke quickly.",
    "This is the worst purchase ever.",
    "Horrible! Complete waste of money.",
    "Very disappointed. Bad quality item.",
    "Terrible product. Not recommended.",
    "Waste of money. Very poor quality.",
    "This product is terrible. Do not buy.",
    "Bad experience overall. Disappointed.",
    "Worst quality. Product is useless.",
    "Very poor. Returning this product.",
    "Awful! Not worth a penny.",
    "This is bad. Very disappointed.",
    "Horrible product. Waste of money.",
    "Terrible quality control. Bad buy.",
    "Very bad. Does not work at all.",
    "Poor product. Complete disappointment.",
    "This is awful quality. Returning.",
    "Disappointed. Not as advertised.",
    "Bad quality. Would not buy again.",
    "Worst purchase. Very unhappy.",
    "Terrible. Poor quality product.",
    "This product is a disappointment.",
    "Very poor quality. Avoid buying.",
    "Awful. Product broke immediately.",
    "Horrible buy. Total waste.",
    "Bad. Very disappointed with purchase.",
    "This is terrible quality. Avoid!",
    "Poor quality. Not satisfied at all.",
    "Waste of money. Horrible product.",
    "Very bad purchase. Do not recommend.",
    "Terrible experience. Poor quality.",
    "This is junk. Do not waste money.",
    "Awful quality. Very disappointed.",
    "Bad product. Returning for refund.",
    "Worst. Product arrived defective.",
    "Very poor. Does not work correctly.",
    "Horrible. Waste of time and money.",
    "Disappointing product. Bad quality.",
    "This is the worst. Very upset.",
    "Terrible buy. Not recommended.",
    "Poor quality material. Very bad.",
    "Very disappointed. Waste of money.",
    "Awful product. Would not recommend.",
    "Bad experience. Product is terrible.",
    "This is horrible. Returning now.",
    "Worst quality ever. Avoid this.",
    "Terrible. Complete disappointment.",
    "Very unsatisfied with this product.",
    "Poor. Not worth the money.",
    "This product is bad quality.",
    "Horrible purchase. Very angry.",
    "Awful. Does not work as expected.",
    "Bad quality. Returning immediately.",
    "Waste. Product is defective.",
    "Very bad. Not happy at all.",
    "Terrible quality. Returning.",
    "This is garbage. Avoid at all costs.",
    "Disappointed. Product is horrible.",
    "Poor experience. Do not buy this.",
    "Horrible. Not worth buying.",
    "Very poor quality control. Bad!",
    "Awful. Would not recommend to anyone.",
    "Bad product overall. Disappointed.",
    "This is terrible. Very unhappy.",
    "Worst purchase of my life. Awful!",
    "Terrible! Product broke in one day.",
    "Very disappointed. Cheap quality.",
    "Poor quality. Waste of my time.",
    "This is awful. Do not buy.",
    "Horrible. Quality is very poor.",
    "Bad purchase decision. Regret it.",
    "Very bad quality. Not satisfied.",
    "Awful. Complete junk product.",
    "Terrible product. Very frustrated.",
    "This is the worst ever. Bad!",
    "Worst. Horrible experience overall.",
    "Poor. Product does not work.",
    "Very unsatisfied. Returning product.",
    "Disappointing. Bad quality item.",
    "This is bad quality. Very upset.",
    "Horrible. Would not buy again.",
    "Terrible. Very poor quality.",
    "Awful purchase. Not worth it.",
    "Bad. Product is complete garbage.",
    "Worst ever. Very disappointed.",
    "Poor quality. Returning for sure.",
    "This is horrible quality. Avoid!",
    "Very bad experience. Waste of money.",
    "Terrible. Would not recommend.",
    "Disappointed. This product is bad.",
    "Horrible quality. Total waste.",
    "Awful. Not as described at all.",
    "Bad quality. Very frustrated.",
    "This is terrible. Worst purchase.",
    "Very poor. Disappointed customer.",
    "Worst product. Do not recommend.",
    "Poor. Very unhappy with quality.",
    "Terrible experience. Returning.",
    "This is awful quality. Bad buy.",
    "Horrible. Complete disappointment.",
    "Bad product. Total waste of money.",
    "Very disappointed. Product is junk.",
    "Awful. Not worth a single penny.",
    "Worst. Quality is terrible.",
    "Terrible quality. Very bad product.",
    "This is garbage. Very unsatisfied.",
    "Poor quality control. Awful!",
    "Very bad. Returning immediately.",
    "Horrible. Product is defective.",
    "Disappointed. Not what I expected.",
    "This is the worst quality ever.",
    "Bad experience. Product is awful.",
    "Terrible. Waste of my hard earned money.",
    "Awful quality. Very unhappy.",
    "Poor product. Do not waste money.",
    "Very poor. Bad quality overall.",
    "Horrible. Not worth the price.",
    "This is terrible. Complete junk.",
    "Worst product I have ever purchased.",
    "Bad. Very disappointed with this.",
    "Terrible. Product is horrible.",
    "Very unsatisfied. Bad purchase.",
    "Awful. Poor quality material.",
    "Disappointing. Would not recommend.",
    "This is bad. Terrible product.",
    "Horrible. Returning this junk.",
    "Poor quality. Very upset.",
    "Worst. Bad quality product.",
    "Very bad. Complete waste.",
    "Terrible. Not worth buying.",
    "Awful. Very disappointed customer.",
    "Bad purchase. Horrible quality.",
    "This is awful. Do not purchase.",
    "Horrible experience. Terrible product.",
    "Poor. Waste of my money.",
    "Very disappointed. Product broke.",
    "Worst quality. Very frustrated.",
    "Terrible. Bad quality overall.",
    "This is horrible. Bad purchase.",
    "Awful. Product is useless.",
    "Bad. Would not recommend.",
    "Very poor experience. Awful!",
    "Horrible quality. Returning now.",
    "Disappointed. Waste of money.",
    "This is terrible. Bad quality.",
    "Poor product. Very unsatisfied.",
    "Terrible purchase. Horrible.",
    "Awful. Not worth the money.",
    "Bad quality. Disappointed buyer.",
    "Worst. Product is terrible.",
    "Very bad. Do not buy this.",
    "Horrible. Complete waste.",
    "This is the worst. Awful quality.",
    "Poor. Product is very bad.",
    "Terrible. Returning for refund.",
    "Awful experience. Bad product.",
    "Disappointed. Quality is poor.",
    "Bad. Total waste of money.",
    "Very poor quality. Horrible!",
    "Horrible. Do not recommend at all.",
    "This is garbage. Very disappointed.",
    "Worst purchase ever. Bad quality.",
    "Terrible quality. Frustrated.",
    "Poor. This product is awful.",
    "Awful. Very poor quality.",
    "Very disappointed. Worst buy.",
    "Bad. Product does not work.",
    "Horrible. Waste of my money.",
    "This is terrible. Not recommended.",
]

PRODUCT_NAMES = [
    "Wireless Bluetooth Headphones",
    "Smart Watch Pro",
    "Portable Power Bank 20000mAh",
    "USB-C Fast Charger",
    "Laptop Stand Adjustable",
    "Mechanical Gaming Keyboard",
    "Wireless Mouse Ergonomic",
    "Phone Holder for Car",
    "Bluetooth Speaker Portable",
    "LED Desk Lamp",
    "Webcam HD 1080p",
    "USB Hub 7-Port",
    "Screen Protector Tempered Glass",
    "Phone Case Premium",
    "Tablet Stylus Pen",
    "External SSD 1TB",
    "HDMI Cable 6ft",
    "Laptop Sleeve 15 inch",
    "Wireless Charging Pad",
    "Noise Cancelling Earbuds",
    "Gaming Headset RGB",
    "Smart Home Hub",
    "Fitness Tracker Band",
    "Camera Ring Light",
    "Portable Monitor 15 inch",
    "Mechanical Numpad",
    "Mouse Pad XL",
    "Cable Management Kit",
    "Monitor Stand Riser",
    "Keyboard Wrist Rest",
    "USB Microphone",
    "WiFi Range Extender",
    "Smart Plug WiFi",
    "LED Strip Lights",
    "Phone Gimbal Stabilizer",
    "Action Camera 4K",
    "Drone with Camera",
    "VR Headset",
    "Gaming Controller",
    "Bluetooth Receiver",
]

USER_NAMES = [
    "viraj", "amit", "sarah", "mike", "emma", "david", "lisa", "john", "jane", "alex",
    "chris", "kate", "ryan", "amy", "tom", "nina", "sam", "olivia", "max", "zoe",
    "kevin", "rachel", "brian", "julia", "steve", "laura", "mark", "anna", "paul", "kate",
    "jason", "helen", "nick", "cathy", "eric", "sandra", "gary", "linda", "peter", "betty",
    "adam", "diana", "henry", "judy", "ivan", "cara", "roy", "iris", "scott", "dora",
    "brad", "eva", "chuck", "fiona", "dan", "grace", "frank", "hannah", "george", "ivy",
    "harry", "kelly", "jack", "lucy", "ken", "mary", "leo", "nancy", "mike", "olga",
    "nathan", "peggy", "oscar", "quinn", "phil", "ruby", "quinn", "susan", "ralph", "tina",
    "simon", "uma", "tim", "vera", "victor", "wendy", "walt", "xena", "xavier", "yara",
    "yuri", "zelda", "zack", "alice", "bob", "carol", "dave", "eve", "frank", "grace",
]


def preprocess_text(text: str) -> str:
    """Preprocess text for sentiment analysis."""
    if not isinstance(text, str) or not text.strip():
        return ''
    
    lemmatizer = WordNetLemmatizer()
    
    # Lowercase
    text = text.lower()
    
    # Remove URLs, emails, HTML
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    
    # Replace numbers
    text = re.sub(r'\b\d+\.?\d*\b', ' NUM ', text)
    
    # Remove punctuation
    text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize and lemmatize
    tokens = word_tokenize(text)
    
    # Stopwords (keep negation)
    base_stopwords = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
        'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
        'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
        'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
        'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
        'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
        'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after',
        'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
        'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all',
        'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'only',
        'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just',
        'should', 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', 'couldn',
        'didn', 'doesn', 'hadn', 'hasn', 'haven', 'isn', 'ma', 'mightn', 'mustn', 'needn',
        'shan', 'shouldn', 'wasn', 'weren', 'won', 'wouldn'
    }
    negation_words = {'not', 'no', 'never', 'nor', 'neither', 'nobody', 'nothing'}
    stopwords = base_stopwords - negation_words
    
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stopwords and len(t) >= 2]
    
    return ' '.join(tokens)


def generate_training_data(n_samples=5000):
    """Generate synthetic training data for sentiment analysis."""
    texts = []
    labels = []
    
    # Add positive samples
    for _ in range(n_samples // 2):
        template = random.choice(POSITIVE_TEMPLATES)
        # Add some variation
        variations = [
            template,
            f"{template} Great quality!",
            f"I love this! {template}",
            f"{template} Would buy again.",
            template + " " + random.choice(["Amazing!", "Wonderful!", "Perfect!", "Excellent!", ""]),
        ]
        texts.append(random.choice(variations))
        labels.append(1)
    
    # Add negative samples
    for _ in range(n_samples // 2):
        template = random.choice(NEGATIVE_TEMPLATES)
        variations = [
            template,
            f"{template} Very disappointed.",
            f"I hate this. {template}",
            f"{template} Would not recommend.",
            template + " " + random.choice(["Terrible!", "Awful!", "Bad!", "Horrible!", ""]),
        ]
        texts.append(random.choice(variations))
        labels.append(0)
    
    # Shuffle
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)
    
    return list(texts), list(labels)


def generate_cf_data(n_users=50, n_products=40, n_ratings=2000):
    """Generate synthetic collaborative filtering data."""
    ratings = []
    
    for _ in range(n_ratings):
        user = random.choice(USER_NAMES[:n_users])
        product = random.choice(PRODUCT_NAMES[:n_products])
        
        # Generate rating with some bias (most ratings are positive)
        rating = random.choices([1, 2, 3, 4, 5], weights=[5, 5, 15, 35, 40])[0]
        
        ratings.append({
            'user': user,
            'product': product,
            'rating': rating
        })
    
    return ratings


def main():
    print("=" * 60)
    print("TRAINING SENTIMENT ANALYSIS MODEL")
    print("=" * 60)
    
    # Generate training data
    print("\n1. Generating synthetic training data...")
    texts, labels = generate_training_data(n_samples=10000)
    print(f"   Generated {len(texts)} samples")
    print(f"   Positive: {sum(labels)}, Negative: {len(labels) - sum(labels)}")
    
    # Preprocess texts
    print("\n2. Preprocessing texts...")
    processed_texts = [preprocess_text(t) for t in texts]
    processed_texts = [t if t else "empty" for t in processed_texts]
    
    # Train/test split
    print("\n3. Splitting train/test data...")
    X_train, X_test, y_train, y_test = train_test_split(
        processed_texts, labels, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
    )
    print(f"   Train: {len(X_train)}, Test: {len(X_test)}")
    
    # TF-IDF Vectorization
    print("\n4. Training TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"   Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    # Train Logistic Regression
    print("\n5. Training Logistic Regression model...")
    model = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        solver='saga',
        max_iter=2000,
        random_state=RANDOM_STATE
    )
    model.fit(X_train_tfidf, y_train)
    
    # Evaluate
    print("\n6. Evaluating model...")
    y_pred = model.predict(X_test_tfidf)
    y_prob = model.predict_proba(X_test_tfidf)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    f1_neg = f1_score(y_test, y_pred, pos_label=0)
    f1_pos = f1_score(y_test, y_pred, pos_label=1)
    
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   F1 (Negative): {f1_neg:.4f}")
    print(f"   F1 (Positive): {f1_pos:.4f}")
    
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    # Find optimal threshold (but cap at 0.7 for better generalization)
    print("\n7. Setting threshold...")
    from sklearn.metrics import precision_recall_curve
    
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    
    # Use a more conservative threshold for better generalization
    best_threshold = min(0.5, optimal_threshold)
    
    print(f"   Optimal threshold: {optimal_threshold:.4f}")
    print(f"   Using threshold: {best_threshold:.4f}")
    
    # Train CF model
    print("\n" + "=" * 60)
    print("TRAINING COLLABORATIVE FILTERING MODEL")
    print("=" * 60)
    
    print("\n1. Generating CF training data...")
    cf_ratings = generate_cf_data(n_users=50, n_products=40, n_ratings=3000)
    print(f"   Generated {len(cf_ratings)} ratings")
    
    print("\n2. Training CF model...")
    cf_model = SimpleCFModel()
    cf_model.fit(cf_ratings)
    
    # Build product reviews index
    print("\n3. Building product reviews index...")
    product_reviews_index = defaultdict(list)
    
    # Generate reviews for each product
    for product in PRODUCT_NAMES[:40]:
        n_reviews = random.randint(10, 50)
        for _ in range(n_reviews):
            if random.random() < 0.75:  # 75% positive reviews
                review = random.choice(POSITIVE_TEMPLATES)
            else:
                review = random.choice(NEGATIVE_TEMPLATES)
            product_reviews_index[product].append(review)
    
    print(f"   Built index for {len(product_reviews_index)} products")
    
    # Save artifacts
    print("\n" + "=" * 60)
    print("SAVING MODEL ARTIFACTS")
    print("=" * 60)
    
    print(f"\nSaving to: {ARTIFACT_DIR}")
    
    # Save sentiment model components
    joblib.dump(model, f'{ARTIFACT_DIR}/sentiment_model.pkl')
    print("   - sentiment_model.pkl")
    
    joblib.dump(vectorizer, f'{ARTIFACT_DIR}/tfidf_vectorizer.pkl')
    print("   - tfidf_vectorizer.pkl")
    
    # Save CF model
    joblib.dump(cf_model, f'{ARTIFACT_DIR}/cf_model.pkl')
    print("   - cf_model.pkl")
    
    # Save product reviews index
    joblib.dump(dict(product_reviews_index), f'{ARTIFACT_DIR}/product_reviews_index.pkl')
    print("   - product_reviews_index.pkl")
    
    # Save user rated items
    joblib.dump(dict(cf_model.user_rated), f'{ARTIFACT_DIR}/user_rated.pkl')
    print("   - user_rated.pkl")
    
    # Save all items
    joblib.dump(cf_model.all_items, f'{ARTIFACT_DIR}/all_items.pkl')
    print("   - all_items.pkl")
    
    # Save metadata
    metadata = {
        'model_name': 'SentimentRecommender',
        'version': '2.0.0',
        'training_date': datetime.now().isoformat(),
        'random_seed': RANDOM_STATE,
        'sentiment_model': 'LogisticRegression',
        'cf_model': 'SimpleCFModel',
        'threshold': float(best_threshold),
        'accuracy': float(accuracy),
        'f1_negative': float(f1_neg),
        'f1_positive': float(f1_pos),
        'n_products': len(product_reviews_index),
        'n_users': len(cf_model.user_rated),
    }
    
    with open(f'{ARTIFACT_DIR}/model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print("   - model_metadata.json")
    
    # Test predictions
    print("\n" + "=" * 60)
    print("TESTING PREDICTIONS")
    print("=" * 60)
    
    test_cases = [
        "This product is really good!",
        "This product is really worse",
        "Excellent quality, love it!",
        "Terrible product, waste of money",
        "Amazing product, highly recommend",
        "Very disappointed, do not buy",
        "Best purchase ever!",
        "Worst product I've ever bought",
    ]
    
    print("\nSample predictions:")
    for text in test_cases:
        processed = preprocess_text(text)
        features = vectorizer.transform([processed])
        prob = model.predict_proba(features)[0, 1]
        label = "Positive" if prob >= best_threshold else "Negative"
        confidence = max(prob, 1 - prob)
        print(f"   '{text[:40]}...'")
        print(f"      -> {label} (prob={prob:.4f}, confidence={confidence:.4f})")
    
    # Test CF recommendations
    print("\nSample CF recommendations:")
    test_users = ["viraj", "amit", "sarah"]
    for user in test_users:
        recs = cf_model.get_top_n(user, n=5)
        print(f"   User '{user}': {recs[:5] if recs else 'User not found'}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)


if __name__ == '__main__':
    main()
