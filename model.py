"""
Sentiment-Based Product Recommendation System

this module provides sentiment analysis and product recommendation functionality.

key Components:
-TextPreprocessor: Text cleaning and normalization
-SentimentClassifier: TF-IDF + ML model for sentiment prediction
-CFRecommender:collaborative filtering using SVD (Surprise library)
- sentimentRecommender: main class combining all components
"""

import os
import re
import pickle
import string
import logging
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

import numpy as np
import pandas as pd

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

for resource in ['punkt', 'punkt_tab', 'wordnet', 'omw-1.4', 'stopwords']:
    try:
        if resource == 'punkt' or resource == 'punkt_tab':
            nltk.data.find('tokenizers/punkt')
        elif resource == 'stopwords':
            nltk.data.find('corpora/stopwords')
        else:
            nltk.data.find(f'corpora/{resource}')
    except LookupError:
        nltk.download(resource, quiet=True)

logger = logging.getLogger(__name__)


ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')



#text processor

class TextPreprocessor:
    """text preprocessing class for cleaning and normalizing review text."""
    
    CONTRACTIONS = {
        "won't": "will not", "can't": "cannot", "n't": " not",
        "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
        "you're": "you are", "you've": "you have", "you'll": "you will",
        "it's": "it is", "that's": "that is", "don't": "do not",
        "didn't": "did not", "doesn't": "does not", "isn't": "is not",
        "wasn't": "was not", "weren't": "were not", "haven't": "have not",
        "wouldn't": "would not", "shouldn't": "should not", "couldn't": "could not",
        "hasn't": "has not", "hadn't": "had not", "ain't": "is not",
        "aren't": "are not", "needn't": "need not", "mustn't": "must not",
    }
    
    NEGATION_WORDS = {
        'not', 'no', 'never', 'nor', 'neither', 'nobody', 'nothing',
        'nowhere', 'hardly', 'barely', 'scarcely', 'rarely', 'seldom'
    }
    
    STOPWORDS = set(stopwords.words('english')) - NEGATION_WORDS
    
    _CONTRACTION_RE = re.compile(
        r'\b(' + '|'.join(re.escape(k) for k in sorted(CONTRACTIONS.keys(), key=len, reverse=True)) + r')\b',
        re.IGNORECASE
    )
    _URL_RE = re.compile(r'https?://\S+|www\.\S+')
    _EMAIL_RE = re.compile(r'\S+@\S+')
    _HTML_RE =re.compile(r'<[^>]+>')
    _NUMBER_RE =re.compile(r'\b\d+\.?\d*\b')
    _PUNCT_RE =re.compile(f'[{re.escape(string.punctuation)}]')
    _SPACE_RE = re.compile(r'\s+')
    
    @classmethod
    def preprocess(cls, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            return ''
        
        lemmatizer = WordNetLemmatizer()
        text = text.lower()
        
        text = cls._CONTRACTION_RE.sub(
            lambda m: cls.CONTRACTIONS.get(m.group().lower(), m.group()), text
        )
        text = cls._URL_RE.sub(' ', text)
        text = cls._EMAIL_RE.sub(' ', text)
        text = cls._HTML_RE.sub(' ', text)
        text = cls._NUMBER_RE.sub(' num ', text)
        text = cls._PUNCT_RE.sub(' ', text)
        text = cls._SPACE_RE.sub(' ', text).strip()
        
        tokens= word_tokenize(text)
        tokens = [
            lemmatizer.lemmatize(token)
            for token in tokens
            if token not in cls.STOPWORDS and len(token) >= 2
        ]
        
        return ' '.join(tokens)
    
    @classmethod
    def preprocess_batch(cls, texts: List[str]) -> List[str]:
        return [cls.preprocess(text) for text in texts]



#sentimnt classifier

class SentimentClassifier:
    """sentiment classifier using TF-IDF vectorization and a trained ML model."""
    
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.threshold = 0.5
        self.classes_ = ['Negative', 'Positive']
    
    def load(self, artifact_dir: str):
        """load model artifacts from directory."""
        model_path =os.path.join(artifact_dir, 'sentiment_model.pkl')
        vectorizer_path = os.path.join(artifact_dir, 'tfidf_vectorizer.pkl')
        metadata_path = os.path.join(artifact_dir, 'model_metadata.pkl')
        
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
                self.threshold = metadata.get('threshold', 0.5)
        
        logger.info(f"SentimentClassifier loaded. Threshold: {self.threshold}")
    
    def predict(self, text: str, return_proba: bool = True) -> Dict:
        processed = TextPreprocessor.preprocess(text)
        
        if not processed:
            return {
                'label': 'Unknown',
                'confidence': 0.5,
                'probability': 0.5,
                'recommendation': 'NEUTRAL'
            }
        
        features = self.vectorizer.transform([processed])
        prob_positive = float(self.model.predict_proba(features)[0, 1])
        
        label ='Positive' if prob_positive >= self.threshold else 'Negative'
        confidence =max(prob_positive, 1 - prob_positive)
        
        if prob_positive >= 0.70:
            recommendation = 'RECOMMEND'
        elif prob_positive >= 0.50:
            recommendation = 'NEUTRAL'
        else:
            recommendation ='DO_NOT_RECOMMEND'
        
        result = {
            'label': label,
            'confidence': round(confidence, 4),
            'recommendation': recommendation
        }
        
        if return_proba:
            result['probability'] = round(prob_positive, 4)
        
        return result
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        processed = TextPreprocessor.preprocess_batch(texts)
        results = []
        
        for raw,  proc in zip(texts, processed):
            if not proc:
                results.append({
                    'label': 'Unknown',
                    'confidence': 0.5,
                    'probability': 0.5,
                    'recommendation': 'NEUTRAL'
                })
            else:
                results.append(None)
        
        valid_indices = [i for i, p in enumerate(processed) if p]
        valid_texts = [processed[i] for i in valid_indices]
        
        if valid_texts:
            features = self.vectorizer.transform(valid_texts)
            probs = self.model.predict_proba(features)[:, 1]
            
            for idx, prob in zip(valid_indices, probs):
                prob = float(prob)
                label = 'Positive' if prob >= self.threshold else 'Negative'
                confidence = max(prob, 1 - prob)
                
                if prob >= 0.70:
                    rec = 'RECOMMEND'
                elif prob >= 0.50:
                    rec = 'NEUTRAL'
                else:
                    rec ='DO_NOT_RECOMMEND'
                
                results[idx] = {
                    'label': label,
                    'probability': round(prob, 4),
                    'confidence': round(confidence, 4),
                    'recommendation': rec
                }
        
        return results
    
    def get_product_sentiment(self, reviews: List[str], min_reviews: int = 3) -> Dict:
        if len(reviews) < min_reviews:
            return {
                'n_reviews': len(reviews),
                'mean_sentiment': None,
                'std_sentiment': None,
                'recommendation': 'INSUFFICIENT_DATA',
                'confidence': 'low',
                'reason': f'Only {len(reviews)} reviews (minimum: {min_reviews})'
            }
        
        predictions = self.predict_batch(reviews)
        probs = [p['probability'] for p in predictions if p['probability'] is not None]
        
        if not probs:
            return {
                'n_reviews': len(reviews),
                'mean_sentiment': None,
                'std_sentiment': None,
                'recommendation': 'INSUFFICIENT_DATA',
                'confidence': 'low',
                'reason': 'All reviews empty after preprocessing'
            }
        
        mean_s = float(np.mean(probs))
        std_s = float(np.std(probs))
        
        if mean_s >= 0.70:
            recommendation, confidence ='RECOMMEND', 'high'
        elif mean_s >= 0.50:
            recommendation, confidence ='NEUTRAL', 'medium'
        else:
            recommendation, confidence ='DO_NOT_RECOMMEND', 'high'
        
        return {
            'n_reviews': len(reviews),
            'mean_sentiment': round(mean_s, 4),
            'std_sentiment': round(std_s, 4),
            'recommendation': recommendation,
            'confidence': confidence
        }


#collaborative filtering 

class CFRecommender:
    """
    collaborative filtering recommender using Surprise SVD model.
    
    the key insight: CF predictions are PERSONALIZED - each user gets different
    predicted ratings for products based on their rating history.
    
    For cold-start users (not in training data), we cannot make CF predictions.
    """
    
    def __init__(self):
        self.cf_model = None  
        self.all_products = set()
        self.user_rated = {} 
        self.n_users = 0
        self.n_products = 0
        self.is_loaded = False
    
    def load(self, filepath: str):
        """
        load CF model and supporting data from pickle file.
        
        expected data structure in pickle:
        - 'model': Surprise SVD model
        - 'user_rated': dict of username -> set of rated products
        - 'all_products': set of all product names
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        #handle different save formats
        if hasattr(data, 'predict') and callable(getattr(data, 'predict', None)):
            #direct Surprise SVD model
            self.cf_model = data
            #try to get user_rated and all_products from model attributes
            self.user_rated =getattr(data, 'user_rated', {})
            self.all_products = getattr(data, 'all_products', set())
            
        elif isinstance(data, dict):
            #dictionary format with model and metadata
            self.cf_model = data.get('model') or data.get('cf_model')
            self.user_rated = data.get('user_rated', {})
            self.all_products = data.get('all_products', data.get('all_items', set()))
            
        else:
            raise ValueError(f"Unknown CF model format: {type(data)}")
        
        self.n_users = len(self.user_rated)
        self.n_products = len(self.all_products)
        self.is_loaded = True
        
        logger.info(f"CFRecommender loaded. Users: {self.n_users}, Products: {self.n_products}")
    
    def get_top_n(self, username: str, n: int = 20) -> List[Tuple[str, float]]:
        """
        get top N recommendations for a user using SVD collaborative filtering.
        """
        #check if user is in CF training set
        if username not in self.user_rated:
            logger.debug(f"User '{username}' not in CF training set - cold start user")
            return []
        
        #get products user hasn't rated
        rated_items = self.user_rated.get(username, set())
        unrated = self.all_products - rated_items
        
        if not unrated:
            logger.debug(f"User '{username}' has rated all products")
            return []
        
        #predict ratings for unrated items using SVD
        predictions = []
        for item in unrated:
            try:
                #surprise SVD predict method
                pred = self.cf_model.predict(username, item)
                predictions.append((item, pred.est))
            except Exception as e:
                logger.debug(f"Prediction failed for {username}/{item}: {e}")
                continue
        
        #sort by predicted rating (descending) - THIS IS THE PERSONALIZATION
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:n]
    
    def is_cold_start_user(self, username: str) -> bool:
        """Check if user is a cold-start user (not in CF training data)."""
        return username not in self.user_rated
    
    def get_cf_eligible_users(self) -> List[str]:
        """Get list of users eligible for CF recommendations."""
        return list(self.user_rated.keys())


class SentimentRecommender:
    """
    main class that combines sentiment analysis with collaborative filtering.
    """
    
    def __init__(self, artifact_dir: Optional[str] = None):
        self.artifact_dir = artifact_dir or ARTIFACT_DIR
        
        #components
        self.sentiment_classifier = SentimentClassifier()
        self.cf_recommender = CFRecommender()
        
        #product reviews index
        self.product_reviews_index = {}
        
        #popular products for cold-start fallback (precomputed)
        self.popular_products = []
        
        #metadata
        self.metadata = {}
        
        #load artifacts
        self._load_artifacts()
    
    def _load_artifacts(self):
        """Load all model artifacts."""
        try:
            #load sentiment classifier
            self.sentiment_classifier.load(self.artifact_dir)
            
            #load CF model - try multiple possible filenames
            cf_paths = [
                os.path.join(self.artifact_dir, 'cf_model.pkl'),
                os.path.join(self.artifact_dir, 'user_based_cf_model.pkl'),
                os.path.join(self.artifact_dir, 'user_cf_model.pkl'),
                os.path.join(self.artifact_dir, 'svd_model.pkl'),
            ]
            
            cf_loaded = False
            for cf_path in cf_paths:
                if os.path.exists(cf_path):
                    try:
                        self.cf_recommender.load(cf_path)
                        if self.cf_recommender.n_users > 0:
                            cf_loaded = True
                            logger.info(f"Loaded CF model from {os.path.basename(cf_path)}")
                            break
                        else:
                            logger.warning(f"CF model {os.path.basename(cf_path)} has no users")
                    except Exception as e:
                        logger.warning(f"Failed to load {cf_path}: {e}")
                        continue
            
            if not cf_loaded:
                logger.warning("No CF model found. User recommendations will use popularity fallback.")
            
            #load product reviews index
            reviews_index_path = os.path.join(self.artifact_dir, 'product_reviews_index.pkl')
            if os.path.exists(reviews_index_path):
                with open(reviews_index_path, 'rb') as f:
                    self.product_reviews_index = pickle.load(f)
                logger.info(f"Loaded product reviews index: {len(self.product_reviews_index)} products")
            
            #load metadata
            metadata_path = os.path.join(self.artifact_dir, 'model_metadata.pkl')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
            
            #precompute popular products for cold-start users
            self._compute_popular_products()
            
            logger.info(f"SentimentRecommender initialized. Products: {len(self.product_reviews_index)}")
            
        except FileNotFoundError as e:
            raise RuntimeError(
                f"Missing artifact: {e.filename}. Please run the training notebook first."
            ) from e
    
    def predict(self, text: str, return_proba: bool = True) -> Dict:
        """Predict sentiment for a text."""
        return self.sentiment_classifier.predict(text, return_proba)
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict sentiment for multiple texts."""
        return self.sentiment_classifier.predict_batch(texts)
    
    def get_product_recommendation(self, reviews: List[str], min_reviews: int = 3) -> Dict:
        """Get recommendation for a product based on its reviews."""
        return self.sentiment_classifier.get_product_sentiment(reviews, min_reviews)
    
    def _compute_popular_products(self):
        """
        Precompute popular products with good sentiment for cold-start fallback.
        Sorted by: review count (popularity) * mean sentiment (quality)
        """
        product_scores = []
        
        for product, reviews in self.product_reviews_index.items():
            if len(reviews) < 5:  # Need at least 5 reviews for reliability
                continue
            
            sentiment_result = self.get_product_recommendation(reviews)
            if sentiment_result['recommendation'] in ['INSUFFICIENT_DATA']:
                continue
            
            #combined score
            popularity = np.log1p(len(reviews))  
            quality = sentiment_result['mean_sentiment']
            combined = popularity * quality
            
            product_scores.append({
                'product': product,
                'mean_sentiment': quality,
                'n_reviews': len(reviews),
                'recommendation': sentiment_result['recommendation'],
                'popularity_score': combined
            })
        
        #sort by combined score
        product_scores.sort(key=lambda x: x['popularity_score'], reverse=True)
        self.popular_products =product_scores[:50]  
        logger.info(f"Precomputed {len(self.popular_products)} popular products for cold-start fallback")
    
    def _get_cold_start_recommendations(self, top_n: int = 5) -> List[Dict]:
        """
        get recommendations for cold-start users.
        eturns popular products with good sentiment.
        """
        recommendations = []
        for item in self.popular_products[:top_n]:
            recommendations.append({
                'product': item['product'],
                'cf_score': 0.0,  #no CF score for cold-start
                'mean_sentiment': item['mean_sentiment'],
                'positive_percentage': round(item['mean_sentiment'] * 100, 1),
                'n_reviews': item['n_reviews'],
                'recommendation': item['recommendation'],
                'confidence': 'high' if item['n_reviews'] >= 10 else 'medium'
            })
        return recommendations
    
    def recommend_for_user(self, username: str, 
                           top_n_candidates: int = 20,
                           top_n_final: int = 5) -> Dict:
        """
        get personalized recommendations for a user.
        
        get top N candidates from CF (personalized predictions)
        score each candidate by sentiment
        fILTER to products with good sentiment
        sort by CF score to preserve personalization
        return top 5
        
        this ensures different users get different recommendations because
        CF scores are personalized, and we sort by CF score.
        
        Args:
            username: User to get recommendations for
            top_n_candidates: Number of CF candidates (default: 20)
            top_n_final: Number of final recommendations (default: 5)
            
        Returns:
            dictionary with recommendations and metadata
        """
        #check if user is CF-eligible
        if self.cf_recommender.is_cold_start_user(username):
            #fallback to popular products with good sentiment
            cold_start_recs = self._get_cold_start_recommendations(top_n_final)
            return {
                'username': username,
                'cf_type': 'popularity_fallback',
                'cf_method': 'Popularity-Based (Cold-Start Fallback)',
                'recommendations': cold_start_recs,
                'total_candidates': len(self.popular_products),
                'scored_candidates': len(cold_start_recs),
                'reason': 'Cold-start user - showing popular products with good sentiment. Rate 3+ products for personalized recommendations.',
                'is_cold_start': True,
                'summary': {
                    'cf_candidates': 0,
                    'final_count': len(cold_start_recs),
                    'filtering': 'Popular products filtered by sentiment quality'
                }
            }
        
        #get top N candidates from CF
        candidates = self.cf_recommender.get_top_n(username, n=top_n_candidates)
        
        if not candidates:
            #fallback even for CF-eligible users if no candidates
            fallback_recs = self._get_cold_start_recommendations(top_n_final)
            return {
                'username': username,
                'cf_type': 'popularity_fallback',
                'cf_method': 'Popularity-Based (No unrated products)',
                'recommendations': fallback_recs,
                'total_candidates': 0,
                'scored_candidates': len(fallback_recs),
                'reason': 'No unrated products available - showing popular products',
                'is_cold_start': False,
                'summary': {
                    'cf_candidates': 0,
                    'final_count': len(fallback_recs),
                    'filtering': 'Popular products filtered by sentiment quality'
                }
            }
        
        #score each candidate by sentiment
        scored = []
        for product, cf_score in candidates:
            #get reviews for this product
            reviews = self.product_reviews_index.get(product, [])
            
            if not reviews:
                continue
            
            #get sentiment analysis
            sentiment_result = self.get_product_recommendation(reviews)
            
            if sentiment_result['recommendation'] == 'INSUFFICIENT_DATA':
                continue
            
            #calculate positive percentage
            predictions = self.predict_batch(reviews)
            positive_count =sum(1 for p in predictions if p['label'] == 'Positive')
            positive_pct =(positive_count / len(predictions)) * 100 if predictions else 0
            
            scored.append({
                'product': product,
                'cf_score':round(cf_score, 2),
                'mean_sentiment':sentiment_result['mean_sentiment'],
                'positive_percentage':round(positive_pct, 1),
                'n_reviews': sentiment_result['n_reviews'],
                'recommendation': sentiment_result['recommendation'],
                'confidence': sentiment_result['confidence']
            })
        
        
        #personalization. CF scores are personalized per user, sentiment scores
        #are notall users see the same sentiment for a product
        #filter to good sentiment products first, THEN sort by CF score.
        
        #filter to products with acceptable sentiment (>= 50% positive)
        good_sentiment_products = [s for s in scored if s['mean_sentiment'] >= 0.70]
        
        #if not enough good sentiment products, include neutral ones
        if len(good_sentiment_products) < top_n_final:
            neutral_products = [s for s in scored if 0.50 <= s['mean_sentiment'] < 0.70]
            #sort neutral products by CF score
            neutral_products.sort(key=lambda x: x['cf_score'], reverse=True)
            good_sentiment_products.extend(neutral_products)
        
        #sort by CF score (DESCENDING) - THIS IS THE PERSONALIZATION
        #products with higher CF scores are ranked higher, and CF scores are
        #personalized per user, so different users get different rankings!
        good_sentiment_products.sort(key=lambda x: x['cf_score'], reverse=True)
        
        #get top N final recommendations
        top_recommendations = good_sentiment_products[:top_n_final]
        
        #if still not enough, add more from scored
        if len(top_recommendations) < top_n_final:
            remaining =[s for s in scored if s not in good_sentiment_products]
            remaining.sort(key=lambda x: x['cf_score'], reverse=True)
            needed = top_n_final - len(top_recommendations)
            top_recommendations.extend(remaining[:needed])
        
        return {
            'username': username,
            'cf_type': 'svd',
            'cf_method': 'SVD Collaborative Filtering + Sentiment',
            'total_candidates': len(candidates),
            'scored_candidates': len(scored),
            'recommendations': top_recommendations,
            'is_cold_start': False,
            'summary': {
                'cf_candidates': top_n_candidates,
                'final_count': len(top_recommendations),
                'filtering': 'Filtered by sentiment (>=70% prioritized), ranked by CF score for personalization'
            }
        }
    
    def get_model_info(self) -> Dict:
        """get information about loaded models."""
        return {
            'sentiment_model': type(self.sentiment_classifier.model).__name__ if self.sentiment_classifier.model else None,
            'threshold': self.sentiment_classifier.threshold,
            'n_products': len(self.product_reviews_index),
            'n_cf_users': self.cf_recommender.n_users,
            'n_cf_products': self.cf_recommender.n_products,
            'cf_model_type': 'surprise_svd',
            'metadata': self.metadata
        }

# utility functionS

def load_artifacts(artifact_dir: Optional[str] = None) -> SentimentRecommender:
    """load the complete recommender system."""
    return SentimentRecommender(artifact_dir)


if __name__ == '__main__':
    print("Testing SentimentRecommender module...")
    
    try:
        recommender =SentimentRecommender()
        info =recommender.get_model_info()
        print(f"Model info: {info}")
        
        #test sentiment prediction
        test_text ="This product is amazing! Best purchase ever."
        result =recommender.predict(test_text)
        print(f"Sentiment test: {result}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
