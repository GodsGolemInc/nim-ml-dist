## Tests for distributed plan module

import unittest
import std/[options, strutils]
import nimml_core
import ../src/nimml_dist/plan

suite "Data Parallel Plan":
  test "create data parallel plan":
    let plan = newDataParallelPlan(batchSize = 128, worldSize = 4)
    check plan.batchSize == 128
    check plan.microBatchSize == 32
    check plan.worldSize == 4

  test "data parallel with accumulation":
    let plan = newDataParallelPlan(128, 4, gradientAccumulation = 2)
    check plan.gradientAccumulation == 2

  test "compute local batch size":
    let plan = newDataParallelPlan(128, 4)
    check plan.computeLocalBatchSize(0) == 32
    check plan.computeLocalBatchSize(3) == 32

  test "compute effective batch size":
    let plan = newDataParallelPlan(128, 4, gradientAccumulation = 2)
    check plan.computeEffectiveBatchSize() == 256

  test "invalid world size":
    expect(PlanError):
      discard newDataParallelPlan(128, 0)

  test "invalid batch size":
    expect(PlanError):
      discard newDataParallelPlan(0, 4)

  test "batch size not divisible":
    expect(PlanError):
      discard newDataParallelPlan(101, 4)  # 101 not divisible by 4

  test "invalid rank":
    let plan = newDataParallelPlan(128, 4)
    expect(PlanError):
      discard plan.computeLocalBatchSize(5)

  test "summary":
    let plan = newDataParallelPlan(128, 4)
    let s = plan.summary()
    check "128" in s
    check "32" in s

suite "Tensor Parallel Plan":
  test "create tensor parallel plan":
    let plan = newTensorParallelPlan(worldSize = 8)
    check plan.worldSize == 8
    check plan.columnParallel.len == 0

  test "add column parallel":
    var plan = newTensorParallelPlan(8)
    plan.addColumnParallel("fc1")
    plan.addColumnParallel("fc2")
    check plan.columnParallel.len == 2
    check "fc1" in plan.columnParallel

  test "add row parallel":
    var plan = newTensorParallelPlan(8)
    plan.addRowParallel("fc1")
    check plan.rowParallel.len == 1

  test "no duplicate layers":
    var plan = newTensorParallelPlan(8)
    plan.addColumnParallel("fc1")
    plan.addColumnParallel("fc1")
    check plan.columnParallel.len == 1

  test "compute shard size":
    let plan = newTensorParallelPlan(4)
    check plan.computeShardSize(100) == 25
    check plan.computeShardSize(101) == 26  # Rounded up

  test "summary":
    var plan = newTensorParallelPlan(8)
    plan.addColumnParallel("fc1")
    let s = plan.summary()
    check "8" in s

suite "Pipeline Parallel Plan":
  test "create pipeline plan":
    let plan = newPipelineParallelPlan(numStages = 4)
    check plan.numStages == 4
    check plan.microBatches == 4
    check plan.schedule == ps1F1B

  test "custom schedule":
    let plan = newPipelineParallelPlan(4, schedule = psGPipe)
    check plan.schedule == psGPipe

  test "add stage":
    var plan = newPipelineParallelPlan(2)
    plan.addStage(newPipelineStage(0, @["layer1", "layer2"]))
    plan.addStage(newPipelineStage(1, @["layer3", "layer4"]))
    check plan.stages.len == 2

  test "get stage for layer":
    var plan = newPipelineParallelPlan(2)
    plan.addStage(newPipelineStage(0, @["layer1", "layer2"]))
    plan.addStage(newPipelineStage(1, @["layer3"]))

    check plan.getStageForLayer("layer1").get == 0
    check plan.getStageForLayer("layer3").get == 1
    check plan.getStageForLayer("unknown").isNone

  test "compute bubble ratio GPipe":
    let plan = newPipelineParallelPlan(4, microBatches = 8, schedule = psGPipe)
    let ratio = plan.computeBubbleRatio()
    check ratio > 0.0
    check ratio < 1.0

  test "compute bubble ratio 1F1B":
    let plan = newPipelineParallelPlan(4, microBatches = 8, schedule = ps1F1B)
    let ratio = plan.computeBubbleRatio()
    check ratio > 0.0
    check ratio < 1.0

  test "invalid num stages":
    expect(PlanError):
      discard newPipelineParallelPlan(0)

  test "summary":
    let plan = newPipelineParallelPlan(4)
    let s = plan.summary()
    check "4" in s

suite "Hybrid Parallel Plan":
  test "create hybrid plan":
    let plan = newHybridParallelPlan()
    check plan.dataParallel.isNone
    check plan.tensorParallel.isNone
    check plan.pipelineParallel.isNone

  test "set data parallel":
    var plan = newHybridParallelPlan()
    plan.setDataParallel(newDataParallelPlan(128, 4))
    check plan.dataParallel.isSome
    check plan.dataParallel.get.worldSize == 4

  test "set tensor parallel":
    var plan = newHybridParallelPlan()
    plan.setTensorParallel(newTensorParallelPlan(8))
    check plan.tensorParallel.isSome

  test "set pipeline parallel":
    var plan = newHybridParallelPlan()
    plan.setPipelineParallel(newPipelineParallelPlan(4))
    check plan.pipelineParallel.isSome

  test "total parallelism":
    var plan = newHybridParallelPlan()
    plan.setDataParallel(newDataParallelPlan(128, 4))
    plan.setTensorParallel(newTensorParallelPlan(2))
    plan.setPipelineParallel(newPipelineParallelPlan(2))
    check plan.totalParallelism() == 16  # 4 * 2 * 2

  test "total parallelism empty":
    let plan = newHybridParallelPlan()
    check plan.totalParallelism() == 1

  test "summary":
    var plan = newHybridParallelPlan()
    plan.setDataParallel(newDataParallelPlan(128, 4))
    let s = plan.summary()
    check "DP: 4x" in s

suite "FSDP Plan":
  test "create FSDP plan":
    let plan = newFSDPPlan(worldSize = 8)
    check plan.worldSize == 8
    check plan.shardFactor == 8  # Full sharding

  test "custom shard factor":
    let plan = newFSDPPlan(worldSize = 8, shardFactor = 4)
    check plan.shardFactor == 4

  test "add wrap layer":
    var plan = newFSDPPlan(8)
    plan.addWrapLayer("transformer_block")
    check plan.wrapLayers.len == 1

  test "no duplicate wrap layers":
    var plan = newFSDPPlan(8)
    plan.addWrapLayer("block1")
    plan.addWrapLayer("block1")
    check plan.wrapLayers.len == 1

  test "mixed precision":
    let plan = newFSDPPlan(8, mixedPrecision = true)
    check plan.mixedPrecision

  test "cpu offload":
    let plan = newFSDPPlan(8, cpuOffload = true)
    check plan.cpuOffload

  test "compute memory savings":
    let plan = newFSDPPlan(8)
    let savings = plan.computeMemorySavings()
    check savings > 0.8  # ~87.5% with 8-way sharding

  test "summary":
    let plan = newFSDPPlan(8)
    let s = plan.summary()
    check "8" in s

suite "Sharding Utilities":
  test "shard for worker":
    let tensor = newTensorRef(newShape(100, 50), dtFloat32)
    let shard = shardForWorker(tensor, 0, 4, dimension = 0)
    check shard.shape.dims[0] == 25

  test "shard for worker last worker":
    let tensor = newTensorRef(newShape(100, 50), dtFloat32)
    let shard = shardForWorker(tensor, 3, 4, dimension = 0)
    check shard.shape.dims[0] == 25

  test "shard dimension 1":
    let tensor = newTensorRef(newShape(100, 64), dtFloat32)
    let shard = shardForWorker(tensor, 0, 4, dimension = 1)
    check shard.shape.dims[1] == 16

  test "compute sharded shape":
    let shape = newShape(100, 50)
    let sharded = computeShardedShape(shape, 4, dimension = 0)
    check sharded.dims[0] == 25
    check sharded.dims[1] == 50

  test "invalid shard dimension":
    let tensor = newTensorRef(newShape(100, 50), dtFloat32)
    expect(PlanError):
      discard shardForWorker(tensor, 0, 4, dimension = 5)

suite "Rank Utilities":
  test "compute rank":
    # 2x DP, 2x TP, 2x PP = 8 total
    check computeRank(0, 0, 0, 2, 2, 2) == 0
    check computeRank(0, 0, 1, 2, 2, 2) == 1
    check computeRank(0, 1, 0, 2, 2, 2) == 2
    check computeRank(1, 0, 0, 2, 2, 2) == 4

  test "decompose rank":
    let (dp, tp, pp) = decomposeRank(5, 2, 2, 2)
    check pp == 1
    check tp == 0
    check dp == 1

  test "round trip rank":
    for globalRank in 0..<8:
      let (dp, tp, pp) = decomposeRank(globalRank, 2, 2, 2)
      check computeRank(dp, tp, pp, 2, 2, 2) == globalRank
