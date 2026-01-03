# nim-ml-dist

Distributed ML semantics, plans, and consistency models for Nim.

## Overview

nim-ml-dist provides abstractions for distributed machine learning training, including:

- **Distributed Semantics** - Defines what differs from single-node training
- **Distribution Plans** - Data parallel, tensor parallel, pipeline parallel configurations
- **Collective Operations** - AllReduce, AllGather, ReduceScatter specifications
- **Consistency Models** - BSP, ASP, SSP, Local SGD
- **Worker Management** - Worker lifecycle and health monitoring
- **Communication Patterns** - Point-to-point, broadcast, ring, tree topologies

## Installation

```bash
nimble install ml_dist
```

## Modules

| Module | Description | Tests |
|--------|-------------|-------|
| semantics | Aggregation, numerical, failure semantics | 41 |
| plan | Data/tensor/pipeline parallel plans, FSDP | 44 |
| collective | Collective operations and groups | 22 |
| consistency | BSP, ASP, SSP, Local SGD models | 38 |
| worker | Worker abstraction and groups | 34 |
| communication | Message types and communication patterns | 42 |

**Total: 221 tests passing**

## Usage

```nim
import ml_dist

# Create data parallel semantics
let sem = defaultDataParallel(worldSize = 4, localRank = 0)

# Validate configuration
assert sem.validate()

# Check equivalence to single-node
if sem.isEquivalentToSingleNode():
  echo "Mathematically equivalent to single-node training"

# Compute effective batch size
echo "Effective batch multiplier: ", sem.effectiveBatchMultiplier()
```

## License

Apache-2.0
