# reer_mlx

REER (Reverse-Engineered Reasoning) optimizes reasoning chains by working backwards from known good outputs. Given an input-output pair (x, y), it searches for a reasoning chain z that minimizes the perplexity of y conditioned on (x, z). Paired with a DSPy GEPA optimizer and social media posting tools.

| | |
|---|---|
| Python | 3.11+ |
| Backends | MLX (Apple Silicon local), Together API (cloud) |
| License | MIT |
| Status | Research prototype |

## How REER works

```
Input (x) --> Reasoning chain (z) --> Output (y)
```

The algorithm:

1. Segment the reasoning chain into chunks
2. Generate candidate variations for each segment
3. Score each candidate by perplexity of y given (x, z_candidate)
4. Keep the lowest-perplexity candidates
5. Repeat until convergence or iteration limit

Lower perplexity means the reasoning chain makes the known-good output more probable under the language model.

## Components

| Directory | What it does |
|---|---|
| `reer/` | Core trajectory search algorithm |
| `dspy_program/` | DSPy modules, GEPA optimizer, MLX server config |
| `tools/` | PPL evaluators (MLX and Together), memory profiler, schema validation |
| `scripts/` | CLI entry points: `reer_synthesize.py`, `reer_benchmark.py`, social posting |
| `tests/` | Unit, integration, contract, and e2e tests |

## Backends

| Backend | Hardware | PPL method | Cost |
|---|---|---|---|
| MLX | Apple Silicon (M1/M2/M3) | Local inference, sliding window (2048 tokens, 1024 stride) | Free |
| Together | Any | API loglikelihood endpoint | Per-token API pricing |

The Together backend requires models that expose loglikelihood. The system validates this at startup and fails fast if the model does not support it.

## Dependencies

Core: dspy-ai >= 2.4.0, mlx >= 0.19.0, mlx-lm >= 0.17.0, pydantic >= 2.0.0, httpx, aiohttp, typer, rich, loguru, jsonschema, jsonlines.

## Install

```bash
git clone https://github.com/jmanhype/reer_mlx.git
cd reer_mlx
pip install -r requirements.txt
```

Not published to PyPI.

## Usage

### Trajectory synthesis (local MLX)

```bash
python scripts/reer_synthesize.py examples/qa.jsonl \
  --backend mlx \
  --model "mlx-community/Llama-3.2-1B-Instruct" \
  --x-field "question" \
  --y-field "answer" \
  --limit 5
```

### Trajectory synthesis (Together API)

```bash
export TOGETHER_API_KEY="your-key"

python scripts/reer_synthesize.py examples/qa.jsonl \
  --backend together \
  --model "meta-llama/Llama-3-8b-hf" \
  --x-field "question" \
  --y-field "answer" \
  --limit 5
```

### GEPA optimization

GEPA (Gradient-Estimation-based Prompt Adaptation) tunes DSPy modules using a reflection LM. Requires an OpenAI API key for the reflection step (uses GPT-4).

```python
from dspy_program.gepa_runner import run_gepa
import os

os.environ["OPENAI_API_KEY"] = "sk-..."

train = [
    {"topic": "AI productivity", "audience": "tech professionals"},
    {"topic": "Startup growth", "audience": "founders"},
]

optimized = run_gepa(
    train,
    gen_model="mlx-community/Llama-3.2-3B-Instruct-4bit",
    reflection_model="gpt-4o",
    auto="light",
)

result = optimized(topic="AI tools", audience="developers")
```

## Environment variables

| Variable | Required for | Notes |
|---|---|---|
| OPENAI_API_KEY | GEPA reflection | GPT-4 used for prompt analysis |
| TOGETHER_API_KEY | Together backend | Must support loglikelihood |
| TWITTER_API_KEY / _SECRET | Social posting | Optional |
| FACEBOOK_ACCESS_TOKEN | Social posting | Optional |
| DISCORD_BOT_TOKEN | Social posting | Optional |
| SLACK_BOT_TOKEN | Social posting | Optional |
| WANDB_API_KEY | W&B tracking | Optional |

## Performance

Measured on M2 Max with Llama-3.2-1B via MLX backend:

| Metric | Value |
|---|---|
| Throughput | ~50 tokens/sec |
| Memory | 2-4 GB for 1B model |

These numbers are for PPL evaluation, not text generation.

## Limitations

- The MLX backend only runs on Apple Silicon. There is no CUDA or CPU fallback for local inference.
- GEPA requires a paid OpenAI API key for the reflection step; there is no local-only GEPA path.
- Social media posting scripts exist but are not tested end-to-end in CI.
- The sliding window PPL approximation (2048 window, 1024 stride) may diverge from exact PPL on very long sequences.
- Not packaged for PyPI. Install from source only.
- The Together backend validates loglikelihood support at startup; many Together-hosted models do not support it.

## License

MIT
