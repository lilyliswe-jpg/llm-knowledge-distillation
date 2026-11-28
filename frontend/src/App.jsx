import { useState } from 'react'
import './App.css'

const models = [
  { id: 'original', name: 'Original Gemma' },
  { id: 'sft', name: 'SFT Gemma' },
  { id: 'distilled', name: 'Distilled Gemma' }
]

function App() {
  const [prompt, setPrompt] = useState('')
  const [results, setResults] = useState({})
  const [loading, setLoading] = useState(false)

  async function compare() {
    if (!prompt.trim() || loading) return

    setLoading(true)
    setResults({})

    for (const model of models) {
      try {
        const response = await fetch(
          `http://127.0.0.1:8000/generate/${model.id}`,
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json'
            },
            body: JSON.stringify({ prompt })
          }
        )

        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`)
        }

        const data = await response.json()

        setResults(prev => ({
          ...prev,
          [model.id]: data
        }))
      } catch (error) {
        setResults(prev => ({
          ...prev,
          [model.id]: {
            answer: 'Error: ' + error.message
          }
        }))
      }
    }

    setLoading(false)
  }

  return (
    <main>
      <header>
        <span className="tag">LOCAL AI RESEARCH</span>
        <h1>LLM Distillation Lab</h1>
        <p>Compare original, fine-tuned and distilled language models.</p>
      </header>

      <section className="input-panel">
        <textarea
          value={prompt}
          onChange={e => setPrompt(e.target.value)}
          placeholder="Enter a math problem..."
        />
        <button onClick={compare} disabled={loading}>
          {loading ? 'Running models...' : 'Compare Models'}
        </button>
      </section>

      <section className="models">
        {models.map(model => {
          const result = results[model.id]

          return (
            <article key={model.id}>
              <h2>{model.name}</h2>
              <span className="subtitle">
                Gemma 3 · 1B · 4-bit
              </span>

              <div className="answer">
                {result?.answer ||
                  (loading ? 'Waiting for model...' : 'Ready')}
              </div>

              {result && !result.answer.startsWith('Error:') && (
                <div className="metrics">
                  <p>Latency: {result.latency_seconds} s</p>
                  <p>Speed: {result.tokens_per_second} tokens/s</p>
                  <p>Tokens: {result.generated_tokens}</p>
                  <p>Memory: {result.peak_memory_gb} GB</p>
                </div>
              )}
            </article>
          )
        })}
      </section>
    </main>
  )
}

export default App
