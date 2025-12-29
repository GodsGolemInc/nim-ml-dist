## Distributed Plan Module
##
## Defines model and data partitioning plans for distributed training.

import std/[options, strformat]
import nimml_core

type
  PlanError* = object of CatchableError

  # Data Parallel Plan
  DataParallelPlan* = object
    batchSize*: int           ## Global batch size
    microBatchSize*: int      ## Per-worker batch size
    gradientAccumulation*: int
    worldSize*: int

  # Tensor Parallel Plan
  TensorParallelPlan* = object
    worldSize*: int
    columnParallel*: seq[string]   ## Layers to split by column
    rowParallel*: seq[string]      ## Layers to split by row
    communicationGroups*: seq[seq[string]]

  # Pipeline Parallel Plan
  PipelineSchedule* = enum
    psGPipe         ## All forward then all backward
    ps1F1B          ## 1 forward 1 backward (memory efficient)
    psInterleaved   ## Interleaved stages

  PipelineStage* = object
    stageId*: int
    layers*: seq[string]
    workers*: seq[string]

  PipelineParallelPlan* = object
    stages*: seq[PipelineStage]
    microBatches*: int
    schedule*: PipelineSchedule
    numStages*: int

  # Hybrid Parallel Plan
  HybridParallelPlan* = object
    dataParallel*: Option[DataParallelPlan]
    tensorParallel*: Option[TensorParallelPlan]
    pipelineParallel*: Option[PipelineParallelPlan]

  # Sharding Plan
  ShardingStrategy* = enum
    ssNone          ## No sharding
    ssRowwise       ## Shard by rows
    ssColumnwise    ## Shard by columns
    ssFull          ## Full sharding (FSDP style)

  ParameterShardPlan* = object
    paramName*: string
    strategy*: ShardingStrategy
    shardDimension*: int
    numShards*: int

  FSDPPlan* = object
    worldSize*: int
    shardFactor*: int         ## How many ways to shard
    wrapLayers*: seq[string]  ## Layers to wrap with FSDP
    paramShards*: seq[ParameterShardPlan]
    mixedPrecision*: bool
    cpuOffload*: bool

# Data Parallel Plan

proc newDataParallelPlan*(batchSize: int, worldSize: int,
                          gradientAccumulation: int = 1): DataParallelPlan =
  ## Create a data parallel plan
  if worldSize <= 0:
    raise newException(PlanError, "worldSize must be positive")
  if batchSize <= 0:
    raise newException(PlanError, "batchSize must be positive")
  if batchSize mod worldSize != 0:
    raise newException(PlanError,
      fmt"batchSize ({batchSize}) must be divisible by worldSize ({worldSize})")

  DataParallelPlan(
    batchSize: batchSize,
    microBatchSize: batchSize div worldSize,
    gradientAccumulation: gradientAccumulation,
    worldSize: worldSize
  )

proc computeLocalBatchSize*(plan: DataParallelPlan, rank: int): int =
  ## Compute batch size for a specific worker
  if rank < 0 or rank >= plan.worldSize:
    raise newException(PlanError, fmt"Invalid rank {rank} for worldSize {plan.worldSize}")
  plan.microBatchSize

proc computeEffectiveBatchSize*(plan: DataParallelPlan): int =
  ## Compute effective batch size (global * accumulation)
  plan.batchSize * plan.gradientAccumulation

proc summary*(plan: DataParallelPlan): string =
  fmt"""DataParallelPlan:
  Global Batch: {plan.batchSize}
  Micro Batch: {plan.microBatchSize}
  Gradient Accumulation: {plan.gradientAccumulation}
  Effective Batch: {plan.computeEffectiveBatchSize()}
  World Size: {plan.worldSize}"""

# Tensor Parallel Plan

proc newTensorParallelPlan*(worldSize: int,
                            columnParallel: seq[string] = @[],
                            rowParallel: seq[string] = @[]): TensorParallelPlan =
  ## Create a tensor parallel plan
  if worldSize <= 0:
    raise newException(PlanError, "worldSize must be positive")

  TensorParallelPlan(
    worldSize: worldSize,
    columnParallel: columnParallel,
    rowParallel: rowParallel,
    communicationGroups: @[]
  )

proc addColumnParallel*(plan: var TensorParallelPlan, layerName: string) =
  ## Add a layer for column-wise parallelism
  if layerName notin plan.columnParallel:
    plan.columnParallel.add(layerName)

proc addRowParallel*(plan: var TensorParallelPlan, layerName: string) =
  ## Add a layer for row-wise parallelism
  if layerName notin plan.rowParallel:
    plan.rowParallel.add(layerName)

proc computeShardSize*(plan: TensorParallelPlan, originalSize: int): int =
  ## Compute shard size for tensor parallelism
  (originalSize + plan.worldSize - 1) div plan.worldSize

proc summary*(plan: TensorParallelPlan): string =
  fmt"""TensorParallelPlan:
  World Size: {plan.worldSize}
  Column Parallel Layers: {plan.columnParallel.len}
  Row Parallel Layers: {plan.rowParallel.len}"""

# Pipeline Parallel Plan

proc newPipelineStage*(stageId: int, layers: seq[string],
                       workers: seq[string] = @[]): PipelineStage =
  PipelineStage(
    stageId: stageId,
    layers: layers,
    workers: workers
  )

proc newPipelineParallelPlan*(numStages: int,
                              microBatches: int = 4,
                              schedule: PipelineSchedule = ps1F1B): PipelineParallelPlan =
  ## Create a pipeline parallel plan
  if numStages <= 0:
    raise newException(PlanError, "numStages must be positive")
  if microBatches <= 0:
    raise newException(PlanError, "microBatches must be positive")

  PipelineParallelPlan(
    stages: @[],
    microBatches: microBatches,
    schedule: schedule,
    numStages: numStages
  )

proc addStage*(plan: var PipelineParallelPlan, stage: PipelineStage) =
  ## Add a stage to the pipeline
  plan.stages.add(stage)

proc getStageForLayer*(plan: PipelineParallelPlan, layerName: string): Option[int] =
  ## Find which stage contains a layer
  for i, stage in plan.stages:
    if layerName in stage.layers:
      return some(i)
  none(int)

proc computeBubbleRatio*(plan: PipelineParallelPlan): float =
  ## Compute pipeline bubble ratio (lower is better)
  ## GPipe has bubble = (p-1) / (p-1+m) where p=stages, m=microbatches
  let p = plan.numStages.float
  let m = plan.microBatches.float
  case plan.schedule
  of psGPipe:
    (p - 1) / (p - 1 + m)
  of ps1F1B:
    (p - 1) / (2 * m + p - 1)  # Approximate
  of psInterleaved:
    (p - 1) / (2 * m * p)      # Better with interleaving

proc summary*(plan: PipelineParallelPlan): string =
  let bubblePercent = plan.computeBubbleRatio() * 100
  fmt"""PipelineParallelPlan:
  Stages: {plan.numStages}
  Micro Batches: {plan.microBatches}
  Schedule: {plan.schedule}
  Bubble Ratio: {bubblePercent:.1f}%"""

# Hybrid Parallel Plan

proc newHybridParallelPlan*(): HybridParallelPlan =
  HybridParallelPlan(
    dataParallel: none(DataParallelPlan),
    tensorParallel: none(TensorParallelPlan),
    pipelineParallel: none(PipelineParallelPlan)
  )

proc setDataParallel*(plan: var HybridParallelPlan, dp: DataParallelPlan) =
  plan.dataParallel = some(dp)

proc setTensorParallel*(plan: var HybridParallelPlan, tp: TensorParallelPlan) =
  plan.tensorParallel = some(tp)

proc setPipelineParallel*(plan: var HybridParallelPlan, pp: PipelineParallelPlan) =
  plan.pipelineParallel = some(pp)

proc totalParallelism*(plan: HybridParallelPlan): int =
  ## Compute total parallelism (DP * TP * PP)
  var total = 1
  if plan.dataParallel.isSome:
    total *= plan.dataParallel.get.worldSize
  if plan.tensorParallel.isSome:
    total *= plan.tensorParallel.get.worldSize
  if plan.pipelineParallel.isSome:
    total *= plan.pipelineParallel.get.numStages
  total

proc summary*(plan: HybridParallelPlan): string =
  result = "HybridParallelPlan:\n"
  if plan.dataParallel.isSome:
    result &= fmt"  DP: {plan.dataParallel.get.worldSize}x\n"
  if plan.tensorParallel.isSome:
    result &= fmt"  TP: {plan.tensorParallel.get.worldSize}x\n"
  if plan.pipelineParallel.isSome:
    result &= fmt"  PP: {plan.pipelineParallel.get.numStages}x\n"
  result &= fmt"  Total: {plan.totalParallelism()}x"

# FSDP Plan

proc newParameterShardPlan*(paramName: string,
                            strategy: ShardingStrategy = ssFull,
                            shardDimension: int = 0,
                            numShards: int = 1): ParameterShardPlan =
  ParameterShardPlan(
    paramName: paramName,
    strategy: strategy,
    shardDimension: shardDimension,
    numShards: numShards
  )

proc newFSDPPlan*(worldSize: int,
                  shardFactor: int = -1,
                  mixedPrecision: bool = false,
                  cpuOffload: bool = false): FSDPPlan =
  ## Create FSDP plan
  ## shardFactor=-1 means full sharding (shard across all workers)
  if worldSize <= 0:
    raise newException(PlanError, "worldSize must be positive")

  let actualShardFactor = if shardFactor < 0: worldSize else: shardFactor

  FSDPPlan(
    worldSize: worldSize,
    shardFactor: actualShardFactor,
    wrapLayers: @[],
    paramShards: @[],
    mixedPrecision: mixedPrecision,
    cpuOffload: cpuOffload
  )

proc addWrapLayer*(plan: var FSDPPlan, layerName: string) =
  ## Add a layer to wrap with FSDP
  if layerName notin plan.wrapLayers:
    plan.wrapLayers.add(layerName)

proc computeMemorySavings*(plan: FSDPPlan): float =
  ## Estimate memory savings ratio
  ## Full sharding: ~1/N of parameter memory
  1.0 - (1.0 / plan.shardFactor.float)

proc summary*(plan: FSDPPlan): string =
  let savingsPercent = plan.computeMemorySavings() * 100
  fmt"""FSDPPlan:
  World Size: {plan.worldSize}
  Shard Factor: {plan.shardFactor}
  Wrapped Layers: {plan.wrapLayers.len}
  Mixed Precision: {plan.mixedPrecision}
  CPU Offload: {plan.cpuOffload}
  Memory Savings: ~{savingsPercent:.0f}%"""

# Sharding utilities

proc shardForWorker*(tensorRef: TensorRef, workerId: int,
                     totalWorkers: int, dimension: int = 0): TensorRef =
  ## Get the shard of tensor for given worker
  let dims = tensorRef.shape.dims
  if dimension < 0 or dimension >= dims.len:
    raise newException(PlanError, fmt"Invalid shard dimension {dimension}")

  let dimSize = dims[dimension]
  let shardSize = (dimSize + totalWorkers - 1) div totalWorkers
  let startIdx = workerId * shardSize
  let endIdx = min(startIdx + shardSize, dimSize)

  # Create new shape with sharded dimension
  var newDims = dims
  newDims[dimension] = endIdx - startIdx

  newTensorRef(newShape(newDims), tensorRef.dtype)

proc computeShardedShape*(shape: Shape, totalWorkers: int,
                          dimension: int = 0): Shape =
  ## Compute shape after sharding
  var dims = shape.dims
  if dimension < 0 or dimension >= dims.len:
    raise newException(PlanError, fmt"Invalid shard dimension {dimension}")

  dims[dimension] = (dims[dimension] + totalWorkers - 1) div totalWorkers
  newShape(dims)

# Rank and group utilities

proc computeRank*(dpRank, tpRank, ppRank: int,
                  dpSize, tpSize, ppSize: int): int =
  ## Compute global rank from individual ranks
  dpRank * tpSize * ppSize + tpRank * ppSize + ppRank

proc decomposeRank*(globalRank: int,
                    dpSize, tpSize, ppSize: int): tuple[dp, tp, pp: int] =
  ## Decompose global rank into individual ranks
  let ppRank = globalRank mod ppSize
  let remainder = globalRank div ppSize
  let tpRank = remainder mod tpSize
  let dpRank = remainder div tpSize
  (dpRank, tpRank, ppRank)

proc createDPGroup*(globalRanks: seq[int], tpSize, ppSize: int): seq[int] =
  ## Create data parallel group from global ranks
  result = @[]
  for rank in globalRanks:
    let (_, tp, pp) = decomposeRank(rank, globalRanks.len div (tpSize * ppSize), tpSize, ppSize)
    if tp == 0 and pp == 0:
      result.add(rank)

proc createTPGroup*(globalRanks: seq[int], dpSize, ppSize: int): seq[int] =
  ## Create tensor parallel group from global ranks
  result = @[]
  for rank in globalRanks:
    let (dp, _, pp) = decomposeRank(rank, dpSize, globalRanks.len div (dpSize * ppSize), ppSize)
    if dp == 0 and pp == 0:
      result.add(rank)
