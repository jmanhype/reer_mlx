"""REER × DSPy × MLX Social Posting Pack - Core Module.

This package provides the core functionality for REER (REverse-Engineered Reasoning)
trajectory synthesis, integrated with DSPy for prompt optimization and MLX for
Apple Silicon acceleration.

## Core Components

### Exception Hierarchy
- REERBaseException: Base exception for all REER-related errors
- Storage Exceptions: StorageError, TraceStoreError, DataImportError
- Processing Exceptions: ValidationError, NormalizationError
- Mining Exceptions: ExtractionError, PatternAnalysisError, SynthesisError
- Optimization Exceptions: OptimizationError, ConvergenceError, FitnessError
- Evaluation Exceptions: ScoringError, PerplexityError
- Domain Exceptions: TrainingError, TrajectoryError, StrategyError

### Data Stores
- REERTraceStore: Persistent storage for REER traces with validation
- TraceRecord: Pydantic model for trace data validation

### Synthesis & Optimization
- REERTrajectorySynthesizer: Synthesizes high-quality reasoning trajectories
- StrategyPattern: Represents discovered strategy patterns
- StrategySynthesis: Result container for synthesis operations

### Content Scoring
- REERCandidateScorer: Multi-dimensional content quality scoring
- ContentCandidate: Represents content to be scored
- ScoringMetrics: Comprehensive scoring results with perplexity and engagement

## Quick Start

```python
from core import REERCandidateScorer, ContentCandidate, REERTraceStore

# Initialize scorer
scorer = REERCandidateScorer()
await scorer.initialize()

# Score content
candidate = ContentCandidate(
    candidate_id="post-001",
    text="Check out our new AI features!",
)
metrics = await scorer.score_candidate(candidate)
print(f"Score: {metrics.overall_score:.2f}")

# Store traces
trace_store = REERTraceStore(file_path="traces.jsonl")
await trace_store.append_trace({
    "id": "trace-001",
    "score": 0.85,
    "metrics": {"engagement": 0.9},
})
```

## Version History
- 0.1.0: Initial release with REER core functionality
"""

# Core modules (sorted imports)
from .candidate_scorer import ContentCandidate, REERCandidateScorer, ScoringMetrics
from .exceptions import (
    ConvergenceError,
    DataImportError,
    ExtractionError,
    FitnessError,
    ImportError,  # Backward compatibility alias
    NormalizationError,
    OptimizationError,
    PatternAnalysisError,
    PerplexityError,
    REERBaseException,
    ScoringError,
    StorageError,
    StrategyError,
    SynthesisError,
    TraceStoreError,
    TrainingError,
    TrajectoryError,
    ValidationError,
)
from .trace_store import REERTraceStore, TraceRecord
from .trajectory_synthesizer import (
    REERTrajectorySynthesizer,
    StrategyPattern,
    StrategySynthesis,
)

__version__ = "0.1.0"
__author__ = "REER Team"
__description__ = "Core functionality for social posting with DSPy and MLX"

__all__ = [
    # Exceptions
    "REERBaseException",
    "StorageError",
    "TraceStoreError",
    "DataImportError",
    "ImportError",  # Backward compatibility alias for DataImportError
    "NormalizationError",
    "ValidationError",
    "ExtractionError",
    "PatternAnalysisError",
    "SynthesisError",
    "OptimizationError",
    "ConvergenceError",
    "FitnessError",
    "TrainingError",
    "ScoringError",
    "PerplexityError",
    "TrajectoryError",
    "StrategyError",
    # Trace Store
    "REERTraceStore",
    "TraceRecord",
    # Trajectory Synthesizer
    "REERTrajectorySynthesizer",
    "StrategySynthesis",
    "StrategyPattern",
    # Candidate Scorer
    "REERCandidateScorer",
    "ContentCandidate",
    "ScoringMetrics",
]


# GEPA trainer compatibility shim (deprecated)
class REERGEPATrainer:  # pragma: no cover - import-time shim
    def __init__(self, *_, **__):
        raise ImportError(
            "REERGEPATrainer has been removed. Use dspy_program.gepa_runner.run_gepa instead."
        )


# Backwards-compat names removed: Individual, Population, OptimizationResult
