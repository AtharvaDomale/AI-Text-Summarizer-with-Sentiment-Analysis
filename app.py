from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline
import torch

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Initialize AI models
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
sentiment_analyzer = pipeline("sentiment-analysis")

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'Text Summarizer API'
    })

@app.route('/api/summarize', methods=['POST'])
def summarize_text():
    """
    Summarize text and analyze sentiment
    Expected JSON: { "text": "your long text here" }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'No text provided',
                'message': 'Please send JSON with "text" field'
            }), 400
        
        text = data['text']
        
        # Validate text length
        if len(text) < 100:
            return jsonify({
                'error': 'Text too short',
                'message': 'Please provide at least 100 characters'
            }), 400
        
        if len(text) > 10000:
            return jsonify({
                'error': 'Text too long',
                'message': 'Maximum 10000 characters allowed'
            }), 400
        
        # Generate summary
        word_count = len(text.split())
        max_length = min(130, word_count // 2)
        min_length = min(30, max_length // 2)
        
        summary_result = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )
        
        summary_text = summary_result[0]['summary_text']
        
        # Analyze sentiment of summary
        sentiment_result = sentiment_analyzer(summary_text)[0]
        
        # Return results
        return jsonify({
            'success': True,
            'original_length': len(text),
            'summary': summary_text,
            'summary_length': len(summary_text),
            'sentiment': {
                'label': sentiment_result['label'],
                'score': round(sentiment_result['score'], 4)
            }
        }), 200
        
    except Exception as e:
        return jsonify({
            'error': 'Processing failed',
            'message': str(e)
        }), 500

@app.route('/api/sentiment', methods=['POST'])
def analyze_sentiment():
    """
    Analyze sentiment only
    Expected JSON: { "text": "your text here" }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                'error': 'No text provided'
            }), 400
        
        text = data['text']
        
        if len(text) < 10:
            return jsonify({
                'error': 'Text too short'
            }), 400
        
        # Analyze sentiment
        result = sentiment_analyzer(text)[0]
        
        return jsonify({
            'success': True,
            'sentiment': {
                'label': result['label'],
                'score': round(result['score'], 4)
            }
        }), 200
        
    except Exception as e:
        return jsonify({
            'error': 'Processing failed',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    print("Starting Text Summarizer API on http://localhost:5000")
    print("Endpoints:")
    print("  GET  /api/health - Health check")
    print("  POST /api/summarize - Summarize and analyze sentiment")
    print("  POST /api/sentiment - Analyze sentiment only")
    app.run(debug=True, port=5000, host='0.0.0.0')