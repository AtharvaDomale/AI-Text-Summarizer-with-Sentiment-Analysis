from flask import Flask, render_template_string, request, jsonify
from transformers import pipeline
import torch

app = Flask(__name__)

# Initialize models
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
sentiment_analyzer = pipeline("sentiment-analysis")

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Text Summarizer</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            padding: 40px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }
        h1 {
            color: #667eea;
            margin-bottom: 30px;
            text-align: center;
        }
        textarea {
            width: 100%;
            padding: 15px;
            border: 2px solid #ddd;
            border-radius: 8px;
            font-size: 16px;
            resize: vertical;
            min-height: 200px;
            margin-bottom: 20px;
        }
        button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
            width: 100%;
            font-weight: bold;
        }
        button:hover { opacity: 0.9; }
        button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .result {
            margin-top: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 8px;
            display: none;
        }
        .result h3 {
            color: #667eea;
            margin-bottom: 10px;
        }
        .sentiment {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
            margin-top: 10px;
        }
        .positive { background: #d4edda; color: #155724; }
        .negative { background: #f8d7da; color: #721c24; }
        .loading {
            text-align: center;
            color: #667eea;
            margin-top: 20px;
            display: none;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 AI Text Summarizer & Sentiment Analyzer</h1>
        <textarea id="textInput" placeholder="Paste your text here (minimum 100 words)..."></textarea>
        <button onclick="summarizeText()">Analyze & Summarize</button>
        <div class="loading" id="loading">Processing... This may take a moment.</div>
        <div class="result" id="result">
            <h3>Summary:</h3>
            <p id="summary"></p>
            <h3 style="margin-top: 20px;">Sentiment:</h3>
            <span class="sentiment" id="sentiment"></span>
        </div>
    </div>

    <script>
        async function summarizeText() {
            const text = document.getElementById('textInput').value;
            if (text.length < 100) {
                alert('Please enter at least 100 characters');
                return;
            }

            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').style.display = 'none';
            document.querySelector('button').disabled = true;

            try {
                const response = await fetch('/summarize', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: text })
                });

                const data = await response.json();
                
                document.getElementById('summary').innerText = data.summary;
                document.getElementById('sentiment').innerText = 
                    data.sentiment.label + ' (Score: ' + data.sentiment.score.toFixed(2) + ')';
                document.getElementById('sentiment').className = 
                    'sentiment ' + data.sentiment.label.toLowerCase();
                
                document.getElementById('result').style.display = 'block';
            } catch (error) {
                alert('Error: ' + error.message);
            } finally {
                document.getElementById('loading').style.display = 'none';
                document.querySelector('button').disabled = false;
            }
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/summarize', methods=['POST'])
def summarize():
    data = request.json
    text = data.get('text', '')
    
    if len(text) < 100:
        return jsonify({'error': 'Text too short'}), 400
    
    # Generate summary
    max_length = min(130, len(text.split()) // 2)
    summary = summarizer(text, max_length=max_length, min_length=30, do_sample=False)
    
    # Analyze sentiment
    sentiment = sentiment_analyzer(summary[0]['summary_text'])[0]
    
    return jsonify({
        'summary': summary[0]['summary_text'],
        'sentiment': sentiment
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)