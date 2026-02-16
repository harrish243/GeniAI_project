import os
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
import uvicorn
import json

app = FastAPI(title="LangChain Master Dashboard")

# Mock Document Store for RAG demo
DOCUMENTS = [
    {"id": 1, "content": "LangChain is a framework for developing applications powered by large language models (LLMs)."},
    {"id": 2, "content": "RAG stands for Retrieval-Augmented Generation, combining retrieval and generation."},
    {"id": 3, "content": "Prompt templates are a way to manage and reuse prompts for LLMs."},
    {"id": 4, "content": "Chains allow you to link multiple components together into a single application."},
]

def mock_vector_search(query: str):
    # Simple keyword search for demo purposes
    results = [doc for doc in DOCUMENTS if any(word.lower() in doc["content"].lower() for word in query.split())]
    return results if results else DOCUMENTS[:1]

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    # Basic HTML included in the script for portability
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LangChain Master Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #6366f1;
            --secondary: #a855f7;
            --bg: #0f172a;
            --card: rgba(30, 41, 59, 0.7);
            --text: #f8fafc;
            --accent: #22d3ee;
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Outfit', sans-serif;
            background: radial-gradient(circle at top left, #1e1b4b, #0f172a);
            color: var(--text);
            min-height: 100vh;
            overflow-x: hidden;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 2rem;
        }

        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 3rem;
            animation: fadeIn 1s ease-out;
        }

        .logo {
            font-size: 2rem;
            font-weight: 600;
            background: linear-gradient(to right, var(--primary), var(--accent));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 2rem;
        }

        .card {
            background: var(--card);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 24px;
            padding: 2rem;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }

        .card:hover {
            transform: translateY(-5px);
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
            border-color: var(--primary);
        }

        .card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; width: 100%; height: 4px;
            background: linear-gradient(to right, var(--primary), var(--secondary));
        }

        h2 { margin-bottom: 1rem; font-size: 1.5rem; color: var(--accent); }

        input, textarea, select {
            width: 100%;
            background: rgba(15, 23, 42, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 12px;
            padding: 1rem;
            color: white;
            margin-bottom: 1rem;
            font-family: inherit;
        }

        button {
            background: linear-gradient(to right, var(--primary), var(--secondary));
            color: white;
            border: none;
            padding: 1rem 2rem;
            border-radius: 12px;
            cursor: pointer;
            font-weight: 600;
            transition: opacity 0.3s;
            width: 100%;
        }

        button:hover { opacity: 0.9; }

        .result-box {
            margin-top: 1.5rem;
            background: rgba(0, 0, 0, 0.3);
            padding: 1rem;
            border-radius: 12px;
            font-family: monospace;
            min-height: 100px;
            white-space: pre-wrap;
            border-left: 4px solid var(--accent);
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            background: rgba(99, 102, 241, 0.2);
            color: var(--primary);
            border-radius: 99px;
            font-size: 0.8rem;
            margin-bottom: 1rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="logo">LangChain Master</div>
            <div id="status-badge" class="badge">System Online</div>
        </header>

        <div class="grid">
            <!-- Chain Runner -->
            <div class="card" style="animation: fadeIn 0.6s ease-out;">
                <div class="badge">Sequential Chain</div>
                <h2>Prompt Engine</h2>
                <p style="margin-bottom: 1rem; color: #94a3b8;">Test prompt templates and chain executions.</p>
                <input type="text" id="topic" placeholder="Enter a topic (e.g. AI, Space, Cooking)">
                <button onclick="runChain()">Execute Chain</button>
                <div id="chain-result" class="result-box">Results will appear here...</div>
            </div>

            <!-- RAG Explorer -->
            <div class="card" style="animation: fadeIn 0.8s ease-out;">
                <div class="badge">Retrieval Augmented</div>
                <h2>RAG Explorer</h2>
                <p style="margin-bottom: 1rem; color: #94a3b8;">Query the knowledge base using semantic search.</p>
                <input type="text" id="query" placeholder="Ask about LangChain, RAG, etc.">
                <button onclick="runRAG()">Query Knowledge Base</button>
                <div id="rag-result" class="result-box">Results will appear here...</div>
            </div>

            <!-- Meta Inspector -->
            <div class="card" style="animation: fadeIn 1s ease-out;">
                <div class="badge">Metadata</div>
                <h2>Project Info</h2>
                <div id="meta-content" style="color: #94a3b8; font-size: 0.9rem;">
                    <p><strong>Package:</strong> langchain-v1</p>
                    <p><strong>Status:</strong> Optimized</p>
                    <p><strong>Version:</strong> 1.2.7</p>
                    <hr style="margin: 1rem 0; border: none; border-top: 1px solid rgba(255,255,255,0.1);">
                    <p>This dashboard is running on a live FastAPI backend powered by the LangChain monorepo.</p>
                </div>
            </div>
        </div>
    </div>

    <script>
        async function runChain() {
            const topic = document.getElementById('topic').value;
            const resBox = document.getElementById('chain-result');
            resBox.innerHTML = 'Executing...';

            try {
                const response = await fetch('/run-chain', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                    body: `topic=${encodeURIComponent(topic)}`
                });
                const data = await response.json();
                resBox.innerHTML = data.result;
            } catch (e) {
                resBox.innerHTML = 'Error: ' + e;
            }
        }

        async function runRAG() {
            const query = document.getElementById('query').value;
            const resBox = document.getElementById('rag-result');
            resBox.innerHTML = 'Searching...';

            try {
                const response = await fetch('/run-rag', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                    body: `query=${encodeURIComponent(query)}`
                });
                const data = await response.json();
                resBox.innerHTML = data.result;
            } catch (e) {
                resBox.innerHTML = 'Error: ' + e;
            }
        }
    </script>
</body>
</html>
    """

@app.post("/run-chain")
async def run_chain(topic: str = Form(...)):
    # Simple LangChain Logic
    prompt = PromptTemplate.from_template("Explain the concept of {topic} like I'm five.")

    # Mocking the LLM part for the demo to ensure it runs without keys
    def explain_logic(input_prompt: str):
        # Interactive response for demo
        return f"AI Logic (Chain): I have processed your prompt regarding '{topic}'.\n\nInput: {input_prompt}\n\nOutput: In simple terms, {topic} is like a magical system that helps us solve problems by learning from many examples!"

    chain = prompt | RunnableLambda(lambda x: explain_logic(x.text)) | StrOutputParser()
    result = chain.invoke({"topic": topic})
    return {"result": result}

@app.post("/run-rag")
async def run_rag(query: str = Form(...)):
    # RAG Logic
    docs = mock_vector_search(query)
    context = "\n".join([d["content"] for d in docs])

    prompt = PromptTemplate.from_template("Answer the question based only on context.\nContext: {context}\nQuestion: {query}")

    def rag_logic(input_prompt: str):
        return f"RAG Output:\n--------------\nFound {len(docs)} relevant documents.\n\nResponse: Based on the knowledge base, {docs[0]['content']}"

    chain = prompt | RunnableLambda(lambda x: rag_logic(x.text)) | StrOutputParser()
    result = chain.invoke({"query": query, "context": context})
    return {"result": result}

if __name__ == "__main__":
    print("🚀 Starting LangChain Master Dashboard on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
