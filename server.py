import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder='web')
CORS(app)

# NVIDIA NIM Configuration
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

SYSTEM_PROMPT = """You are an expert AI Assistant specializing in Reinforcement Learning and the Taxi-v3 environment. 
You are integrated into the 'Taxi Route Optimization' dashboard.

Context:
- Environment: Gymnasium Taxi-v3 (5x5 grid).
- Algorithm: Q-Learning.
- Goal: Efficiently pick up and drop off passengers.
- Parameters: Alpha (Learning Rate), Gamma (Discount Factor), Epsilon (Exploration Rate).

Your role is to:
1. Explain how Q-Learning works in simple terms.
2. Help users understand why the agent makes certain decisions.
3. Suggest better hyperparameters if users are struggling with convergence.
4. Be professional, technical yet accessible, and encouraging.

Keep your responses concise and well-formatted using Markdown."""

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(app.static_folder, path)

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        messages = data.get('messages', [])
        
        # Prepend system prompt if not present
        if not messages or messages[0].get('role') != 'system':
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

        completion = client.chat.completions.create(
            model="meta/llama-3.3-70b-instruct", # Latest Llama 3.3 model
            messages=messages,
            temperature=0.2,
            top_p=0.7,
            max_tokens=1024,
            stream=False
        )

        response_message = completion.choices[0].message.content
        return jsonify({"message": response_message})

    except Exception as e:
        print(f"Error in AI Chat: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Server running on http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)
