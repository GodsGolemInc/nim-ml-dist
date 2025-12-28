## Tests for distributed semantics

import unittest
import std/[strutils]
import nimml_core
import ../src/nimml_dist/semantics

suite "Aggregation Semantics":
  test "create aggregation semantics":
    let agg = newAggregationSemantics()
    check agg.kind == akMean
    check agg.syncPoint == spEveryStep
    check agg.dtype == dtFloat32
    check agg.accumulation == 1

  test "aggregation with accumulation":
    let agg = newAggregationSemantics(accumulation = 4)
    check agg.accumulation == 4

  test "sum aggregation":
    let agg = newAggregationSemantics(kind = akSum)
    check agg.kind == akSum

suite "Numerical Policy":
  test "create numerical policy":
    let num = newNumericalPolicy()
    check num.aggregationDtype == dtFloat32
    check num.allowedDivergence == 1e-5
    check not num.deterministicOps
    check not num.rngSync

  test "deterministic policy":
    let num = newNumericalPolicy(deterministicOps = true, rngSync = true)
    check num.deterministicOps
    check num.rngSync

suite "Failure Semantics":
  test "create failure semantics":
    let fail = newFailureSemantics()
    check fail.mode == fmRestart
    check fail.maxRetries == 3
    check not fail.elasticTraining

  test "elastic training":
    let fail = newFailureSemantics(elasticTraining = true)
    check fail.elasticTraining

  test "strict mode":
    let fail = newFailureSemantics(mode = fmStrict)
    check fail.mode == fmStrict

suite "Parallelism Spec":
  test "create parallelism spec":
    let par = newParallelismSpec()
    check par.kind == pkDataParallel
    check par.worldSize == 1
    check par.localRank == 0

  test "data parallel 4 workers":
    let par = newParallelismSpec(pkDataParallel, worldSize = 4, localRank = 2)
    check par.worldSize == 4
    check par.localRank == 2

  test "tensor parallel":
    let par = newParallelismSpec(pkTensorParallel, worldSize = 8)
    check par.kind == pkTensorParallel

  test "pipeline parallel":
    let par = newParallelismSpec(pkPipelineParallel, worldSize = 4)
    check par.kind == pkPipelineParallel

suite "Shard Spec":
  test "create shard spec":
    let shard = newShardSpec()
    check shard.totalShards == 1
    check shard.shardId == 0

  test "shard spec with config":
    let shard = newShardSpec(totalShards = 4, shardId = 2, dimension = 1)
    check shard.totalShards == 4
    check shard.shardId == 2
    check shard.dimension == 1

suite "Consistency Model":
  test "create consistency model":
    let cons = newConsistencyModel()
    check cons.kind == ckBSP

  test "async consistency":
    let cons = newConsistencyModel(ckASP, newStalenessPolicy(maxStaleness = 5))
    check cons.kind == ckASP
    check cons.staleness.maxStaleness == 5

  test "local sgd consistency":
    let cons = newConsistencyModel(ckLocal)
    check cons.kind == ckLocal

suite "Default Configurations":
  test "default data parallel":
    let sem = defaultDataParallel(worldSize = 4, localRank = 1)
    check sem.parallelism.kind == pkDataParallel
    check sem.parallelism.worldSize == 4
    check sem.parallelism.localRank == 1
    check sem.aggregation.kind == akMean
    check sem.consistency.kind == ckBSP

  test "default tensor parallel":
    let sem = defaultTensorParallel(worldSize = 8)
    check sem.parallelism.kind == pkTensorParallel
    check sem.aggregation.kind == akSum
    check sem.numerical.deterministicOps

  test "default pipeline parallel":
    let sem = defaultPipelineParallel(worldSize = 4)
    check sem.parallelism.kind == pkPipelineParallel
    check sem.failure.mode == fmStrict

  test "default FSDP":
    let sem = defaultFSDP(worldSize = 8)
    check sem.parallelism.kind == pkFSDP
    check sem.aggregation.kind == akMean

  test "default local SGD":
    let sem = defaultLocalSGD(worldSize = 4, syncFrequency = 20)
    check sem.consistency.kind == ckLocal
    check sem.aggregation.accumulation == 20

suite "Validation":
  test "valid data parallel":
    let sem = defaultDataParallel(worldSize = 4, localRank = 0)
    check sem.validate()

  test "invalid world size":
    var sem = defaultDataParallel()
    sem.parallelism.worldSize = 0
    check not sem.validate()

  test "invalid local rank":
    var sem = defaultDataParallel(worldSize = 4)
    sem.parallelism.localRank = 5  # Out of bounds
    check not sem.validate()

  test "invalid accumulation":
    var sem = defaultDataParallel()
    sem.aggregation.accumulation = 0
    check not sem.validate()

  test "async with BSP invalid":
    var sem = defaultDataParallel()
    sem.aggregation.syncPoint = spAsync
    sem.consistency.kind = ckBSP
    check not sem.validate()

  test "staleness only for ASP/SSP":
    var sem = defaultDataParallel()
    sem.consistency.staleness.maxStaleness = 5
    sem.consistency.kind = ckBSP
    check not sem.validate()

suite "Equivalence":
  test "equivalent to single node":
    var sem = defaultDataParallel()
    sem.numerical.deterministicOps = true
    sem.numerical.rngSync = true
    check sem.isEquivalentToSingleNode()

  test "not equivalent - async":
    var sem = defaultDataParallel()
    sem.aggregation.syncPoint = spAsync
    sem.consistency.kind = ckASP
    check not sem.isEquivalentToSingleNode()

  test "not equivalent - non-deterministic":
    let sem = defaultDataParallel()
    check not sem.isEquivalentToSingleNode()

  test "describe equivalence - equivalent":
    var sem = defaultDataParallel()
    sem.numerical.deterministicOps = true
    sem.numerical.rngSync = true
    let desc = sem.describeEquivalence()
    check "equivalent" in desc.toLower()

  test "describe equivalence - differences":
    let sem = defaultDataParallel()
    let desc = sem.describeEquivalence()
    check "Non-deterministic" in desc

suite "Utility Functions":
  test "effective batch multiplier":
    let sem = defaultDataParallel(worldSize = 4)
    check sem.effectiveBatchMultiplier() == 4

  test "effective batch multiplier with accumulation":
    var sem = defaultDataParallel(worldSize = 4)
    sem.aggregation.accumulation = 2
    check sem.effectiveBatchMultiplier() == 8

  test "requires all reduce - data parallel":
    let sem = defaultDataParallel()
    check sem.requiresAllReduce()

  test "requires all reduce - FSDP":
    let sem = defaultFSDP()
    check sem.requiresAllReduce()

  test "requires point to point - pipeline":
    let sem = defaultPipelineParallel()
    check sem.requiresPointToPoint()

  test "requires point to point - tensor":
    let sem = defaultTensorParallel()
    check sem.requiresPointToPoint()

suite "Summary":
  test "summary output":
    let sem = defaultDataParallel(worldSize = 4, localRank = 1)
    let s = sem.summary()
    check "DataParallel" in s
    check "world=4" in s
    check "rank=1" in s
