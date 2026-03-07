"""
Flask Application for Sentiment-Based Product Recommendation System

this application provides a REST API and web interface for:
-sentiment analysis of product reviews
-product recommendations using collaborative filtering + sentiment analysis

Endpoints:
- GET  / : web interface
- GET  /health : health check
- POST /predict : predict sentiment for a single review
- POST /predict_batch : predict sentiment for multiple reviews
- POST /recommend : get product recommendation based on reviews
- POST /recommend_for_user : get personalized recommendations for a user

the recommendation algorithm prioritizes CF score for personalization.
different users receive different recommendations based on their
predicted preferences from collaborative filtering.
"""

import os
import sys
import logging
from datetime import datetime
from typing import Dict, Any

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from model import SentimentRecommender

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

#configuration
PORT= int(os.environ.get('PORT', 5001))
DEBUG= os.environ.get('DEBUG', 'False').lower() == 'true'

#initialize Flask app
app = Flask(__name__, static_folder='.', static_url_path='/static')
CORS(app)

#rate limiting
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200/minute"],
    storage_uri="memory://"
)

# load model
logger.info("Loading model artifacts...")
try:
    recommender= SentimentRecommender()
    logger.info(f"Model loaded successfully: {recommender.get_model_info()}")
except RuntimeError as e:
    logger.error(f"Failed to load model: {e}")
    sys.exit(1)



#error handlers

@app.errorhandler(400)
def bad_request(error):
    return jsonify({'error': 'Bad Request', 'message': str(error.description)}), 400


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not Found', 'message': str(error.description)}), 404


@app.errorhandler(429)
def rate_limited(error):
    return jsonify({
        'error': 'Too Many Requests',
        'message': 'Please slow down.'
    }), 429


@app.errorhandler(500)
def internal_error(error):
    logger.exception("Internal error: %s", error)
    return jsonify({'error': 'Internal Server Error'}), 500


def _require_json(request):
    """jelper to check if request is JSON."""
    if not request.is_json:
        return jsonify({'error': 'Content-Type must be application/json'}), 400
    return None

#routes

@app.route('/')
def index():
    """serve the web interface."""
    return send_from_directory('templates', 'index.html')


@app.route('/health', methods=['GET'])
def health_check():
    """gealth check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': True,
        'capabilities': [
            'sentiment-analysis',
            'collaborative-filtering',
            'user-recommendations'
        ]
    })


@app.route('/model_info', methods=['GET'])
def get_model_info():
    """get model information for the UI."""
    info = recommender.get_model_info()
    return jsonify({
        'sentiment_model': info.get('sentiment_model', 'Unknown'),
        'threshold': round(float(info.get('threshold', 0.5)), 2),
        'n_products': info.get('n_products', 0),
        'n_users_user_based': info.get('n_cf_users', 0)
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    predict sentiment for a single review.
    
    Request Body:
    {
        "text": "This product is amazing!",
        "return_proba": true
    }
    """
    err = _require_json(request)
    if err:
        return err
    
    data = request.get_json()
    
    if 'text' not in data:
        return jsonify({'error': 'Missing required field: text'}), 400
    
    text = data['text']
    
    if not isinstance(text, str) or not text.strip():
        return jsonify({'error': 'text must be a non-empty string'}), 400
    
    if len(text) > 10000:
        return jsonify({'error': 'text exceeds 10,000 characters'}), 400
    
    try:
        result = recommender.predict(text, return_proba=data.get('return_proba', True))
        return jsonify(result)
    except Exception as e:
        logger.exception("predict() failed")
        return jsonify({'error': 'Prediction failed', 'details': str(e)}), 500


@app.route('/predict_batch', methods=['POST'])
@limiter.limit("30/minute")
def predict_batch():
    """
    predict sentiment for multiple reviews.
    request Body:
    {
        "texts": ["Great product!", "Terrible quality"]
    }
    """
    err = _require_json(request)
    if err:
        return err
    
    data = request.get_json()
    texts = data.get('texts', [])
    
    if not isinstance(texts, list) or len(texts) == 0 or len(texts) > 100:
        return jsonify({'error': 'texts must be a list (1-100 items)'}), 400
    
    try:
        predictions = recommender.predict_batch(texts)
        return jsonify({'predictions': predictions, 'count': len(predictions)})
    except Exception as e:
        logger.exception("predict_batch() failed")
        return jsonify({'error': 'Batch prediction failed'}), 500


@app.route('/recommend', methods=['POST'])
def recommend():
    """
    get product recommendation based on reviews.
    
    Request Body:
    {
        "reviews": ["Great product!", "Good quality", ...],
        "min_reviews": 3
    }
    """
    err = _require_json(request)
    if err:
        return err
    
    data = request.get_json()
    reviews = data.get('reviews', [])
    
    if not isinstance(reviews, list) or len(reviews) == 0:
        return jsonify({'error': 'reviews must be a non-empty list'}), 400
    
    try:
        result = recommender.get_product_recommendation(
            reviews, 
            min_reviews=data.get('min_reviews', 3)
        )
        return jsonify(result)
    except Exception as e:
        logger.exception("recommend() failed")
        return jsonify({'error': 'Recommendation failed'}), 500


@app.route('/recommend_for_user', methods=['POST'])
@limiter.limit("20/minute")
def recommend_for_user():
    """
    Get personalized recommendations for a user.
    
    ALGORITHM:
 
    collaborative filtering (SVD) gets top 20 candidate products
       -these are PERSONALIZED predictions based on user's rating history
       -different users get different candidates!
    
    Sentiment Analysis filters and scores candidates
       -each candidate's reviews are analyzed for sentiment
       -products with good sentiment (>=70% positive) are prioritized
    
    final ranking by CF SCORE (not sentiment)
       -this preserves personalization
       -higher CF score = higher rank
       -each user sees products ordered by THEIR predicted preference
    
    Request Body:
    {
        "username": "johndoe",
        "top_n_candidates": 20,
        "top_n_final": 5
    }
    
    Response:
    {
        "username": "johndoe",
        "cf_type": "svd",
        "cf_method": "SVD Collaborative Filtering + Sentiment",
        "total_candidates": 20,
        "scored_candidates": 18,
        "recommendations": [...],
        "is_cold_start": false,
        "summary": {...}
    }
    """
    err = _require_json(request)
    if err:
        return err
    
    data = request.get_json()
    username = data.get('username', '').strip()
    
    if not username:
        return jsonify({'error': 'Missing required field: username'}), 400
    
    top_n_candidates = data.get('top_n_candidates', 20)
    top_n_final = data.get('top_n_final', 5)
    
    if not isinstance(top_n_candidates, int) or not (1 <= top_n_candidates <= 50):
        return jsonify({'error': 'top_n_candidates must be 1-50'}), 400
    
    if not isinstance(top_n_final, int) or not (1 <= top_n_final <= 20):
        return jsonify({'error': 'top_n_final must be 1-20'}), 400
    
    try:
        result = recommender.recommend_for_user(
            username,
            top_n_candidates=top_n_candidates,
            top_n_final=top_n_final
        )
        return jsonify(result)
        #always return 200, even for cold-start users
    except Exception as e:
        logger.exception("recommend_for_user() failed")
        return jsonify({'error': 'Recommendation failed', 'details': str(e)}), 500


@app.route('/cf_users', methods=['GET'])
def get_cf_users():
    """
    get list of users eligible for CF recommendations.
    useful for testing the recommendation system.
    """
    try:
        users = recommender.cf_recommender.get_cf_eligible_users()
        return jsonify({
            'count': len(users),
            'users': users[:100],  
            'total': len(users)
        })
    except Exception as e:
        logger.exception("get_cf_users() failed")
        return jsonify({'error': 'Failed to get CF users', 'details': str(e)}), 500

if __name__ == '__main__':
    logger.info("Starting Flask API on port %d", PORT)
    logger.info("Available endpoints:")
    logger.info("  GET  /              - Web interface")
    logger.info("  GET  /health        - Health check")
    logger.info("  POST /predict       - Single sentiment prediction")
    logger.info("  POST /predict_batch - Batch sentiment prediction")
    logger.info("  POST /recommend     - Product recommendation from reviews")
    logger.info("  POST /recommend_for_user - Personalized user recommendations")
    logger.info("  GET  /cf_users      - List CF-eligible users")
    
    app.run(host='0.0.0.0', port=PORT, debug=DEBUG)
