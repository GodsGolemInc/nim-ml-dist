# nim-ml-dist Specification

## Overview

分散機械学習の意味論を定義する。
並列化戦略、集約スペック、一貫性モデルを提供。

---

## Module Structure

```
nim-ml-dist/
├── src/
│   ├── nimml_dist.nim           # エントリポイント
│   └── nimml_dist/
│       ├── semantics.nim        # 分散意味論
│       ├── plan.nim             # 分割計画
│       ├── collective.nim       # CollectiveSpec
│       └── consistency.nim      # 一貫性モデル
└── nimml_dist.nimble
```

---

## 1. Semantics Module (`nimml_dist/semantics.nim`)

### Purpose

分散学習の意味論を定義。「単一ノードと何が同じで何が違うか」を明確化。

### Types

```nim
type
  DistributedSemantics* = object
    parallelism*: ParallelismSpec
    aggregation*: AggregationSemantics
    consistency*: ConsistencyModel
    numerical*: NumericalPolicy
    failure*: FailureSemantics

  AggregationSemantics* = object
    kind*: AggregationKind        # Sum or Mean
    syncPoint*: SyncPoint         # When to aggregate
    dtype*: DType                 # Aggregation precision
    accumulation*: int            # Gradient accumulation steps

  AggregationKind* = enum
    akSum       # Sum of gradients
    akMean      # Mean of gradients (data parallel)

  SyncPoint* = enum
    spEveryStep       # Sync after every step
    spEveryNSteps     # Sync after N steps (gradient accumulation)
    spAsync           # Async SGD (stale allowed)

  NumericalPolicy* = object
    aggregationDtype*: DType      # Usually fp32
    allowedDivergence*: float     # Max allowed diff between replicas
    deterministicOps*: bool       # Use deterministic ops (slower)
    rngSync*: bool                # Sync RNG state across workers

  FailureSemantics* = object
    mode*: FailureMode
    maxRetries*: int
    elasticTraining*: bool        # Allow worker joins/leaves
    checkpointFrequency*: int     # Steps between checkpoints

  FailureMode* = enum
    fmStrict      # Fail if any worker fails
    fmRestart     # Restart failed step
    fmSkip        # Skip failed contribution
```

### API

```nim
proc defaultDataParallel*(): DistributedSemantics
  ## Default semantics for data-parallel training.

proc defaultTensorParallel*(): DistributedSemantics
  ## Default semantics for tensor-parallel training.

proc validate*(sem: DistributedSemantics): bool
  ## Validate semantics are consistent.

proc isEquivalent*(single, distributed: DistributedSemantics): bool
  ## Check if distributed training is mathematically equivalent to single.

proc describeEquivalence*(sem: DistributedSemantics): string
  ## Human-readable description of what changes vs single-node.
```

---

## 2. Plan Module (`nimml_dist/plan.nim`)

### Purpose

モデルとデータの分割計画を定義。

### Types

```nim
type
  ParallelismKind* = enum
    pkDataParallel      # Batch split, gradient mean
    pkTensorParallel    # Weight split across devices
    pkPipelineParallel  # Layer split across devices
    pkExpertParallel    # MoE expert split
    pkSequenceParallel  # Sequence dimension split
    pkFSDP              # Fully Sharded Data Parallel

  ParallelismSpec* = object
    kind*: ParallelismKind
    worldSize*: int           # Total number of workers
    localRank*: int           # This worker's rank
    shardSpec*: ShardSpec

  ShardSpec* = object
    totalShards*: int
    shardId*: int
    dimension*: int           # Which dimension to split
    overlap*: int             # Halo exchange overlap

  # Data Parallel
  DataParallelPlan* = object
    batchSize*: int           # Global batch size
    microBatchSize*: int      # Per-worker batch size
    gradientAccumulation*: int

  # Tensor Parallel
  TensorParallelPlan* = object
    columnParallel*: seq[string]   # Layers to split by column
    rowParallel*: seq[string]      # Layers to split by row
    communicationGroups*: seq[seq[string]]

  # Pipeline Parallel
  PipelineParallelPlan* = object
    stages*: seq[PipelineStage]
    microBatches*: int
    schedule*: PipelineSchedule

  PipelineStage* = object
    stageId*: int
    layers*: seq[string]
    workers*: seq[string]

  PipelineSchedule* = enum
    psGPipe         # All forward then all backward
    ps1F1B          # 1 forward 1 backward (memory efficient)
    psInterleaved   # Interleaved stages

  # Combined
  HybridParallelPlan* = object
    dataParallel*: DataParallelPlan
    tensorParallel*: Option[TensorParallelPlan]
    pipelineParallel*: Option[PipelineParallelPlan]
```

### API

```nim
# Plan creation
proc newDataParallelPlan*(batchSize: int, worldSize: int,
                          gradientAccumulation: int = 1): DataParallelPlan

proc newTensorParallelPlan*(model: Module, worldSize: int,
                            columnParallel, rowParallel: seq[string]): TensorParallelPlan

proc newPipelineParallelPlan*(model: Module, stages: int,
                              schedule: PipelineSchedule = ps1F1B): PipelineParallelPlan

# Shard operations
proc shardForWorker*(plan: ParallelismSpec, tensorRef: TensorRef,
                     workerId: int): TensorRef
  ## Get the shard of tensor for given worker.

proc gatherShards*(plan: ParallelismSpec, shards: seq[TensorRef]): TensorRef
  ## Gather shards back to full tensor.

proc computeLocalBatchSize*(plan: DataParallelPlan, rank: int): int
proc computeEffectiveBatchSize*(plan: DataParallelPlan): int

# Validation
proc validate*(plan: ParallelismSpec, model: Module): bool
proc estimateMemory*(plan: ParallelismSpec, model: Module): uint64
proc estimateCommunication*(plan: ParallelismSpec, model: Module): uint64
```

---

## 3. Collective Module (`nimml_dist/collective.nim`)

### Purpose

CollectiveSpecを定義。MLランタイムが実行する集約操作の仕様。

### Types

```nim
type
  CollectiveSpec* = object
    id*: string
    kind*: CollectiveKind
    participants*: seq[string]
    inputRefs*: seq[TensorRef]
    outputRef*: TensorRef
    dtype*: DType
    syncMode*: SyncMode
    timeout*: Duration

  CollectiveKind* = enum
    ckAllReduceSum
    ckAllReduceMean
    ckAllGather
    ckReduceScatter
    ckBroadcast
    ckAllToAll

  SyncMode* = enum
    smStrict          # All must participate
    smElastic         # Allow participant changes
    smBestEffort      # No guarantees

  CollectiveGroup* = object
    groupId*: string
    members*: seq[string]
    groupType*: GroupType

  GroupType* = enum
    gtWorld           # All workers
    gtDataParallel    # DP group
    gtTensorParallel  # TP group
    gtPipeline        # PP group
```

### API

```nim
# Spec creation
proc newAllReduceMean*(participants: seq[string],
                       inputRefs: seq[TensorRef],
                       dtype: DType = dtFloat32,
                       syncMode: SyncMode = smStrict): CollectiveSpec

proc newAllGather*(participants: seq[string],
                   inputRefs: seq[TensorRef]): CollectiveSpec

proc newBroadcast*(root: string, participants: seq[string],
                   inputRef: TensorRef): CollectiveSpec

# Group management
proc createGroup*(members: seq[string], groupType: GroupType): CollectiveGroup
proc getGroup*(groupId: string): Option[CollectiveGroup]
proc splitWorld*(worldSize: int, dpSize, tpSize, ppSize: int): seq[CollectiveGroup]

# Execution plan
type
  CollectivePlan* = object
    steps*: seq[CollectiveSpec]
    dependencies*: Table[string, seq[string]]

proc planAllReduce*(plan: ParallelismSpec,
                    tensorRefs: seq[TensorRef]): CollectivePlan
  ## Plan all-reduce operations for a training step.

proc optimize*(plan: CollectivePlan): CollectivePlan
  ## Optimize collective plan (fusion, overlap with compute).
```

---

## 4. Consistency Module (`nimml_dist/consistency.nim`)

### Purpose

分散学習の一貫性モデルを定義。

### Types

```nim
type
  ConsistencyModel* = object
    kind*: ConsistencyKind
    staleness*: StalenessPolicy
    checkpoint*: CheckpointPolicy

  ConsistencyKind* = enum
    ckBSP             # Bulk Synchronous Parallel (strict)
    ckASP             # Asynchronous Parallel (stale gradients)
    ckSSP             # Stale Synchronous Parallel (bounded staleness)
    ckLocal           # Local SGD (periodic sync)

  StalenessPolicy* = object
    maxStaleness*: int        # Max allowed stale iterations
    staleTolerance*: float    # Allowed gradient magnitude difference

  CheckpointPolicy* = object
    frequency*: int           # Checkpoint every N steps
    keepLast*: int            # Number of checkpoints to keep
    async*: bool              # Async checkpointing
    location*: string         # Checkpoint storage path

  # State synchronization
  SyncState* = object
    globalStep*: int
    participants*: seq[string]
    participantSteps*: Table[string, int]
    syncBarrier*: string      # Barrier ID

  # Checkpoint
  Checkpoint* = object
    step*: int
    modelState*: ModuleState
    optimizerState*: JsonNode
    rngState*: seq[byte]
    metadata*: Table[string, string]
```

### API

```nim
# Consistency
proc defaultBSP*(): ConsistencyModel
  ## Strict bulk synchronous parallel.

proc defaultASP*(maxStaleness: int = 10): ConsistencyModel
  ## Async with bounded staleness.

proc defaultLocalSGD*(syncFrequency: int = 10): ConsistencyModel
  ## Local SGD with periodic sync.

proc validateStep*(model: ConsistencyModel, state: SyncState,
                   workerId: string): bool
  ## Check if worker can proceed with its step.

# Checkpointing
proc createCheckpoint*(model: Module, optimizer: Optimizer,
                       step: int): Checkpoint

proc saveCheckpoint*(cp: Checkpoint, path: string): Future[void]
proc loadCheckpoint*(path: string): Future[Checkpoint]

proc restoreFromCheckpoint*(model: Module, optimizer: Optimizer,
                            cp: Checkpoint): void

# Distributed checkpoint (sharded)
proc saveDistributedCheckpoint*(cp: Checkpoint, basePath: string,
                                 plan: ParallelismSpec): Future[void]
proc loadDistributedCheckpoint*(basePath: string,
                                 plan: ParallelismSpec): Future[Checkpoint]
```

---

## Dependencies

```nim
# nimml_dist.nimble
requires "nim >= 2.0.0"
requires "nimml_core >= 0.1.0"
requires "nimml_nn >= 0.1.0"
requires "nimml_runtime >= 0.1.0"
```

---

## Usage Example

```nim
import nimml_dist
import nimml_nn
import nimml_runtime

# Define distributed semantics
let semantics = DistributedSemantics(
  parallelism: ParallelismSpec(
    kind: pkDataParallel,
    worldSize: 4,
    localRank: 0
  ),
  aggregation: AggregationSemantics(
    kind: akMean,
    syncPoint: spEveryStep,
    dtype: dtFloat32
  ),
  consistency: defaultBSP(),
  numerical: NumericalPolicy(
    aggregationDtype: dtFloat32,
    deterministicOps: false
  ),
  failure: FailureSemantics(
    mode: fmRestart,
    maxRetries: 3
  )
)

# Create data parallel plan
let dpPlan = newDataParallelPlan(
  batchSize: 128,
  worldSize: 4,
  gradientAccumulation: 2
)

# Create collective spec for gradient sync
let gradRefs = model.parameters().mapIt(it.gradRef.get)
let collectiveSpec = newAllReduceMean(
  participants: @["worker-0", "worker-1", "worker-2", "worker-3"],
  inputRefs: gradRefs,
  syncMode: smStrict
)

# Create checkpoint policy
let checkpointPolicy = CheckpointPolicy(
  frequency: 1000,
  keepLast: 3,
  async: true,
  location: "/checkpoints"
)

# Training loop
for step in 0..<totalSteps:
  # Forward/backward...

  # Sync gradients
  let result = await collectiveMgr.allReduceMean(collectiveSpec, localGrads)

  # Optimizer step
  optimizer.step(executor)

  # Checkpoint
  if step mod checkpointPolicy.frequency == 0:
    let cp = createCheckpoint(model, optimizer, step)
    asyncCheck saveDistributedCheckpoint(cp, checkpointPolicy.location, dpPlan)
```
