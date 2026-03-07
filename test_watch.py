"""Test script for new test case"""
import logging
logging.basicConfig(level=logging.DEBUG, format='%(levelname)s: %(message)s')

from model import AspectAnalyzer, SmartRecommender

# Test the new case
text = "The smartwatch tracks my workouts perfectly, but the screen is impossible to read in direct sunlight"

print('='*70)
print('TEST: Smartwatch review')
print('='*70)
print(f'Input: {text}')
print()

analyzer = AspectAnalyzer()
aspects = analyzer.analyze(text)

print(f'Aspects detected: {len(aspects)}')
for aspect, data in aspects.items():
    print(f'  - {aspect}: {data["sentiment"]} (score: {data["score"]})')
    print(f'    Mentions: {data["mentions"]}')
    print(f'    Indicators: {data["indicators"]}')

recommender = SmartRecommender()
recommendations = recommender.generate(aspects, 'electronics')

print()
print('Recommendations:', recommendations['recommendation_plan'])
