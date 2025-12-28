## Distributed Semantics Module
##
## Defines semantics for distributed ML training.
## Clarifies what is the same and what differs from single-node training.

import std/[strformat, strutils]
import nimml_core

type
  # Aggregation
  AggregationKind* = enum
    akSum       ## Sum of gradients
    akMean      ## Mean of gradients (data parallel)

  SyncPoint* = enum
    spEveryStep       ## Sync after every step
    spEveryNSteps     ## Sync after N steps (gradient accumulation)
    spAsync           ## Async SGD (stale allowed)

  AggregationSemantics* = object
    kind*: AggregationKind
    syncPoint*: SyncPoint
    dtype*: DType
    accumulation*: int  ## Gradient accumulation steps

  # Numerical
  NumericalPolicy* = object
    aggregationDtype*: DType      ## Usually fp32
    allowedDivergence*: float     ## Max allowed diff between replicas
    deterministicOps*: bool       ## Use deterministic ops (slower)
    rngSync*: bool                ## Sync RNG state across workers

  # Failure
  FailureMode* = enum
    fmStrict      ## Fail if any worker fails
    fmRestart     ## Restart failed step
    fmSkip        ## Skip failed contribution

  FailureSemantics* = object
    mode*: FailureMode
    maxRetries*: int
    elasticTraining*: bool        ## Allow worker joins/leaves
    checkpointFrequency*: int     ## Steps between checkpoints

  # Parallelism
  ParallelismKind* = enum
    pkDataParallel      ## Batch split, gradient mean
    pkTensorParallel    ## Weight split across devices
    pkPipelineParallel  ## Layer split across devices
    pkExpertParallel    ## MoE expert split
    pkSequenceParallel  ## Sequence dimension split
    pkFSDP              ## Fully Sharded Data Parallel

  ShardSpec* = object
    totalShards*: int
    shardId*: int
    dimension*: int           ## Which dimension to split
    overlap*: int             ## Halo exchange overlap

  ParallelismSpec* = object
    kind*: ParallelismKind
    worldSize*: int           ## Total number of workers
    localRank*: int           ## This worker's rank
    shardSpec*: ShardSpec

  # Consistency (forward declaration reference)
  ConsistencyKind* = enum
    ckBSP             ## Bulk Synchronous Parallel (strict)
    ckASP             ## Asynchronous Parallel (stale gradients)
    ckSSP             ## Stale Synchronous Parallel (bounded staleness)
    ckLocal           ## Local SGD (periodic sync)

  StalenessPolicy* = object
    maxStaleness*: int        ## Max allowed stale iterations
    staleTolerance*: float    ## Allowed gradient magnitude difference

  ConsistencyModel* = object
    kind*: ConsistencyKind
    staleness*: StalenessPolicy

  # Combined semantics
  DistributedSemantics* = object
    parallelism*: ParallelismSpec
    aggregation*: AggregationSemantics
    consistency*: ConsistencyModel
    numerical*: NumericalPolicy
    failure*: FailureSemantics

# Constructors

proc newAggregationSemantics*(kind: AggregationKind = akMean,
                               syncPoint: SyncPoint = spEveryStep,
                               dtype: DType = dtFloat32,
                               accumulation: int = 1): AggregationSemantics =
  AggregationSemantics(
    kind: kind,
    syncPoint: syncPoint,
    dtype: dtype,
    accumulation: accumulation
  )

proc newNumericalPolicy*(aggregationDtype: DType = dtFloat32,
                         allowedDivergence: float = 1e-5,
                         deterministicOps: bool = false,
                         rngSync: bool = false): NumericalPolicy =
  NumericalPolicy(
    aggregationDtype: aggregationDtype,
    allowedDivergence: allowedDivergence,
    deterministicOps: deterministicOps,
    rngSync: rngSync
  )

proc newFailureSemantics*(mode: FailureMode = fmRestart,
                          maxRetries: int = 3,
                          elasticTraining: bool = false,
                          checkpointFrequency: int = 1000): FailureSemantics =
  FailureSemantics(
    mode: mode,
    maxRetries: maxRetries,
    elasticTraining: elasticTraining,
    checkpointFrequency: checkpointFrequency
  )

proc newShardSpec*(totalShards: int = 1,
                   shardId: int = 0,
                   dimension: int = 0,
                   overlap: int = 0): ShardSpec =
  ShardSpec(
    totalShards: totalShards,
    shardId: shardId,
    dimension: dimension,
    overlap: overlap
  )

proc newParallelismSpec*(kind: ParallelismKind = pkDataParallel,
                         worldSize: int = 1,
                         localRank: int = 0,
                         shardSpec: ShardSpec = newShardSpec()): ParallelismSpec =
  ParallelismSpec(
    kind: kind,
    worldSize: worldSize,
    localRank: localRank,
    shardSpec: shardSpec
  )

proc newStalenessPolicy*(maxStaleness: int = 0,
                         staleTolerance: float = 0.0): StalenessPolicy =
  StalenessPolicy(
    maxStaleness: maxStaleness,
    staleTolerance: staleTolerance
  )

proc newConsistencyModel*(kind: ConsistencyKind = ckBSP,
                          staleness: StalenessPolicy = newStalenessPolicy()): ConsistencyModel =
  ConsistencyModel(
    kind: kind,
    staleness: staleness
  )

# Default configurations

proc defaultDataParallel*(worldSize: int = 1, localRank: int = 0): DistributedSemantics =
  ## Default semantics for data-parallel training
  DistributedSemantics(
    parallelism: newParallelismSpec(pkDataParallel, worldSize, localRank),
    aggregation: newAggregationSemantics(akMean, spEveryStep),
    consistency: newConsistencyModel(ckBSP),
    numerical: newNumericalPolicy(),
    failure: newFailureSemantics()
  )

proc defaultTensorParallel*(worldSize: int = 1, localRank: int = 0): DistributedSemantics =
  ## Default semantics for tensor-parallel training
  DistributedSemantics(
    parallelism: newParallelismSpec(pkTensorParallel, worldSize, localRank),
    aggregation: newAggregationSemantics(akSum, spEveryStep),
    consistency: newConsistencyModel(ckBSP),
    numerical: newNumericalPolicy(deterministicOps = true),
    failure: newFailureSemantics(fmStrict)
  )

proc defaultPipelineParallel*(worldSize: int = 1, localRank: int = 0): DistributedSemantics =
  ## Default semantics for pipeline-parallel training
  DistributedSemantics(
    parallelism: newParallelismSpec(pkPipelineParallel, worldSize, localRank),
    aggregation: newAggregationSemantics(akSum, spEveryStep),
    consistency: newConsistencyModel(ckBSP),
    numerical: newNumericalPolicy(),
    failure: newFailureSemantics(fmStrict)
  )

proc defaultFSDP*(worldSize: int = 1, localRank: int = 0): DistributedSemantics =
  ## Default semantics for Fully Sharded Data Parallel
  DistributedSemantics(
    parallelism: newParallelismSpec(pkFSDP, worldSize, localRank),
    aggregation: newAggregationSemantics(akMean, spEveryStep),
    consistency: newConsistencyModel(ckBSP),
    numerical: newNumericalPolicy(),
    failure: newFailureSemantics()
  )

proc defaultLocalSGD*(worldSize: int = 1, localRank: int = 0,
                      syncFrequency: int = 10): DistributedSemantics =
  ## Default semantics for Local SGD
  DistributedSemantics(
    parallelism: newParallelismSpec(pkDataParallel, worldSize, localRank),
    aggregation: newAggregationSemantics(akMean, spEveryNSteps, accumulation = syncFrequency),
    consistency: newConsistencyModel(ckLocal),
    numerical: newNumericalPolicy(),
    failure: newFailureSemantics()
  )

# Validation

proc validate*(sem: DistributedSemantics): bool =
  ## Validate semantics are consistent
  # Check world size
  if sem.parallelism.worldSize < 1:
    return false

  # Check local rank is valid
  if sem.parallelism.localRank < 0 or
     sem.parallelism.localRank >= sem.parallelism.worldSize:
    return false

  # Check accumulation steps
  if sem.aggregation.accumulation < 1:
    return false

  # Async doesn't make sense with BSP
  if sem.aggregation.syncPoint == spAsync and
     sem.consistency.kind == ckBSP:
    return false

  # Staleness only valid for ASP/SSP
  if sem.consistency.staleness.maxStaleness > 0 and
     sem.consistency.kind notin {ckASP, ckSSP}:
    return false

  true

proc isEquivalentToSingleNode*(sem: DistributedSemantics): bool =
  ## Check if distributed training is mathematically equivalent to single-node
  # BSP with mean aggregation and deterministic ops is equivalent
  sem.consistency.kind == ckBSP and
  sem.aggregation.kind == akMean and
  sem.aggregation.syncPoint == spEveryStep and
  sem.numerical.deterministicOps and
  sem.numerical.rngSync

proc describeEquivalence*(sem: DistributedSemantics): string =
  ## Human-readable description of what changes vs single-node
  var differences: seq[string] = @[]

  if sem.consistency.kind != ckBSP:
    differences.add(fmt"Non-BSP consistency ({sem.consistency.kind}) may cause different convergence")

  if sem.aggregation.kind == akSum:
    differences.add("Sum aggregation requires learning rate scaling")

  if sem.aggregation.syncPoint == spAsync:
    differences.add("Async updates may use stale gradients")

  if sem.aggregation.accumulation > 1:
    differences.add(fmt"Gradient accumulation ({sem.aggregation.accumulation} steps) changes effective batch size")

  if not sem.numerical.deterministicOps:
    differences.add("Non-deterministic ops may cause numerical differences")

  if not sem.numerical.rngSync:
    differences.add("Unsynchronized RNG may cause different augmentations")

  if sem.failure.mode == fmSkip:
    differences.add("Skipping failed workers changes effective batch size")

  if differences.len == 0:
    "Mathematically equivalent to single-node training"
  else:
    "Differences from single-node:\n- " & differences.join("\n- ")

proc summary*(sem: DistributedSemantics): string =
  ## Human-readable summary
  result = fmt"""Distributed Semantics:
  Parallelism: {sem.parallelism.kind} (world={sem.parallelism.worldSize}, rank={sem.parallelism.localRank})
  Aggregation: {sem.aggregation.kind} @ {sem.aggregation.syncPoint}
  Consistency: {sem.consistency.kind}
  Failure Mode: {sem.failure.mode}"""

# Utility functions

proc effectiveBatchMultiplier*(sem: DistributedSemantics): int =
  ## Calculate effective batch size multiplier
  sem.parallelism.worldSize * sem.aggregation.accumulation

proc requiresAllReduce*(sem: DistributedSemantics): bool =
  ## Check if this configuration requires all-reduce
  sem.parallelism.kind in {pkDataParallel, pkFSDP}

proc requiresPointToPoint*(sem: DistributedSemantics): bool =
  ## Check if this configuration requires point-to-point communication
  sem.parallelism.kind in {pkPipelineParallel, pkTensorParallel}
