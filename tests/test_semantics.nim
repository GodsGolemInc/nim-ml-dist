## Tests for distributed semantics - Refactored with tobari
##
## Reduced redundancy through:
## - Table-driven tests
## - Parameterized test cases
## - Shared validation logic

import unittest
import std/[strutils]
import ml_core
import ../src/ml_dist/semantics

when defined(tobari):
  import tobari
  import test_helper

# ============================================================================
# Aggregation Semantics Tests - Table Driven
# ============================================================================

suite "Aggregation Semantics":
  type AggCase = tuple[name: string, kind: AggregationKind, sync: SyncPoint, acc: int]

  const aggCases: seq[AggCase] = @[
    ("default", akMean, spEveryStep, 1),
    ("sum", akSum, spEveryStep, 1),
    ("with accumulation", akMean, spEveryStep, 4),
    ("async", akMean, spAsync, 1),
    ("every N steps", akMean, spEveryNSteps, 8),
  ]

  for tc in aggCases:
    test "aggregation: " & tc.name:
      let agg = newAggregationSemantics(kind = tc.kind, syncPoint = tc.sync, accumulation = tc.acc)
      check agg.kind == tc.kind
      check agg.syncPoint == tc.sync
      check agg.accumulation == tc.acc
      check agg.dtype == dtFloat32

# ============================================================================
# Numerical Policy Tests - Table Driven
# ============================================================================

suite "Numerical Policy":
  type NumCase = tuple[name: string, det: bool, rng: bool, divergence: float]

  const numCases: seq[NumCase] = @[
    ("default", false, false, 1e-5),
    ("deterministic", true, false, 1e-5),
    ("synced RNG", false, true, 1e-5),
    ("strict", true, true, 1e-7),
  ]

  for tc in numCases:
    test "numerical: " & tc.name:
      let num = newNumericalPolicy(
        deterministicOps = tc.det,
        rngSync = tc.rng,
        allowedDivergence = tc.divergence
      )
      check num.deterministicOps == tc.det
      check num.rngSync == tc.rng
      check num.allowedDivergence == tc.divergence

# ============================================================================
# Failure Semantics Tests - Table Driven
# ============================================================================

suite "Failure Semantics":
  type FailCase = tuple[name: string, mode: FailureMode, retries: int, elastic: bool]

  const failCases: seq[FailCase] = @[
    ("default restart", fmRestart, 3, false),
    ("strict", fmStrict, 3, false),
    ("skip", fmSkip, 3, false),
    ("elastic", fmRestart, 3, true),
    ("high retries", fmRestart, 10, false),
  ]

  for tc in failCases:
    test "failure: " & tc.name:
      let fail = newFailureSemantics(
        mode = tc.mode,
        maxRetries = tc.retries,
        elasticTraining = tc.elastic
      )
      check fail.mode == tc.mode
      check fail.maxRetries == tc.retries
      check fail.elasticTraining == tc.elastic

# ============================================================================
# Parallelism Spec Tests - Table Driven
# ============================================================================

suite "Parallelism Spec":
  type ParCase = tuple[name: string, kind: ParallelismKind, world: int, rank: int]

  const parCases: seq[ParCase] = @[
    ("default", pkDataParallel, 1, 0),
    ("data parallel 4", pkDataParallel, 4, 2),
    ("tensor parallel", pkTensorParallel, 8, 0),
    ("pipeline parallel", pkPipelineParallel, 4, 0),
    ("FSDP", pkFSDP, 8, 3),
    ("expert parallel", pkExpertParallel, 16, 7),
  ]

  for tc in parCases:
    test "parallelism: " & tc.name:
      let par = newParallelismSpec(tc.kind, worldSize = tc.world, localRank = tc.rank)
      check par.kind == tc.kind
      check par.worldSize == tc.world
      check par.localRank == tc.rank

# ============================================================================
# Shard Spec Tests - Compact
# ============================================================================

suite "Shard Spec":
  test "shard spec variations":
    # Default
    let s1 = newShardSpec()
    check s1.totalShards == 1 and s1.shardId == 0

    # Custom
    let s2 = newShardSpec(totalShards = 4, shardId = 2, dimension = 1)
    check s2.totalShards == 4 and s2.shardId == 2 and s2.dimension == 1

    # With overlap
    let s3 = newShardSpec(totalShards = 8, overlap = 2)
    check s3.overlap == 2

# ============================================================================
# Consistency Model Tests - Table Driven
# ============================================================================

suite "Consistency Model":
  type ConsCase = tuple[name: string, kind: ConsistencyKind, staleness: int]

  const consCases: seq[ConsCase] = @[
    ("BSP", ckBSP, 0),
    ("ASP", ckASP, 5),
    ("SSP", ckSSP, 3),
    ("Local SGD", ckLocal, 0),
  ]

  for tc in consCases:
    test "consistency: " & tc.name:
      let cons = newConsistencyModel(tc.kind, newStalenessPolicy(maxStaleness = tc.staleness))
      check cons.kind == tc.kind
      check cons.staleness.maxStaleness == tc.staleness

# ============================================================================
# Default Configurations Tests - Factory Pattern
# ============================================================================

suite "Default Configurations":
  type DefaultCase = tuple[
    name: string,
    factory: proc(world: int, rank: int): DistributedSemantics,
    parKind: ParallelismKind,
    aggKind: AggregationKind,
    consKind: ConsistencyKind
  ]

  let defaultCases: seq[DefaultCase] = @[
    ("data parallel", defaultDataParallel, pkDataParallel, akMean, ckBSP),
    ("tensor parallel", defaultTensorParallel, pkTensorParallel, akSum, ckBSP),
    ("pipeline parallel", defaultPipelineParallel, pkPipelineParallel, akSum, ckBSP),
    ("FSDP", defaultFSDP, pkFSDP, akMean, ckBSP),
  ]

  for tc in defaultCases:
    test "default: " & tc.name:
      let sem = tc.factory(4, 1)
      check sem.parallelism.kind == tc.parKind
      check sem.aggregation.kind == tc.aggKind
      check sem.consistency.kind == tc.consKind
      check sem.parallelism.worldSize == 4
      check sem.parallelism.localRank == 1

  test "default: local SGD":
    let sem = defaultLocalSGD(worldSize = 4, syncFrequency = 20)
    check sem.consistency.kind == ckLocal
    check sem.aggregation.accumulation == 20

# ============================================================================
# Validation Tests - Table Driven
# ============================================================================

suite "Validation":
  type ValCase = tuple[name: string, setup: proc(): DistributedSemantics, valid: bool]

  proc validDataParallel(): DistributedSemantics =
    defaultDataParallel(worldSize = 4, localRank = 0)

  proc invalidWorldSize(): DistributedSemantics =
    var sem = defaultDataParallel()
    sem.parallelism.worldSize = 0
    sem

  proc invalidLocalRank(): DistributedSemantics =
    var sem = defaultDataParallel(worldSize = 4)
    sem.parallelism.localRank = 5
    sem

  proc invalidAccumulation(): DistributedSemantics =
    var sem = defaultDataParallel()
    sem.aggregation.accumulation = 0
    sem

  proc asyncWithBSP(): DistributedSemantics =
    var sem = defaultDataParallel()
    sem.aggregation.syncPoint = spAsync
    sem.consistency.kind = ckBSP
    sem

  proc stalenessWithBSP(): DistributedSemantics =
    var sem = defaultDataParallel()
    sem.consistency.staleness.maxStaleness = 5
    sem.consistency.kind = ckBSP
    sem

  let valCases: seq[ValCase] = @[
    ("valid data parallel", validDataParallel, true),
    ("invalid world size", invalidWorldSize, false),
    ("invalid local rank", invalidLocalRank, false),
    ("invalid accumulation", invalidAccumulation, false),
    ("async with BSP", asyncWithBSP, false),
    ("staleness with BSP", stalenessWithBSP, false),
  ]

  for tc in valCases:
    test "validation: " & tc.name:
      let sem = tc.setup()
      check sem.validate() == tc.valid

# ============================================================================
# Equivalence Tests - Table Driven
# ============================================================================

suite "Equivalence":
  type EquivCase = tuple[name: string, setup: proc(): DistributedSemantics, equiv: bool]

  proc equivalentConfig(): DistributedSemantics =
    var sem = defaultDataParallel()
    sem.numerical.deterministicOps = true
    sem.numerical.rngSync = true
    sem

  proc asyncConfig(): DistributedSemantics =
    var sem = defaultDataParallel()
    sem.aggregation.syncPoint = spAsync
    sem.consistency.kind = ckASP
    sem

  proc nonDeterministicConfig(): DistributedSemantics =
    defaultDataParallel()

  let equivCases: seq[EquivCase] = @[
    ("equivalent", equivalentConfig, true),
    ("async not equivalent", asyncConfig, false),
    ("non-deterministic not equivalent", nonDeterministicConfig, false),
  ]

  for tc in equivCases:
    test "equivalence: " & tc.name:
      let sem = tc.setup()
      check sem.isEquivalentToSingleNode() == tc.equiv

  test "describe equivalence - equivalent":
    let sem = equivalentConfig()
    let desc = sem.describeEquivalence()
    check "equivalent" in desc.toLower()

  test "describe equivalence - differences":
    let sem = nonDeterministicConfig()
    let desc = sem.describeEquivalence()
    check "Non-deterministic" in desc

# ============================================================================
# Utility Functions Tests - Compact
# ============================================================================

suite "Utility Functions":
  test "batch multiplier calculations":
    # Basic
    let sem1 = defaultDataParallel(worldSize = 4)
    check sem1.effectiveBatchMultiplier() == 4

    # With accumulation
    var sem2 = defaultDataParallel(worldSize = 4)
    sem2.aggregation.accumulation = 2
    check sem2.effectiveBatchMultiplier() == 8

  test "communication requirements":
    # All-reduce required
    check defaultDataParallel().requiresAllReduce()
    check defaultFSDP().requiresAllReduce()
    check not defaultPipelineParallel().requiresAllReduce()

    # Point-to-point required
    check defaultPipelineParallel().requiresPointToPoint()
    check defaultTensorParallel().requiresPointToPoint()
    check not defaultDataParallel().requiresPointToPoint()

# ============================================================================
# Summary Tests
# ============================================================================

suite "Summary":
  test "summary output":
    let sem = defaultDataParallel(worldSize = 4, localRank = 1)
    let s = sem.summary()
    check "DataParallel" in s
    check "world=4" in s
    check "rank=1" in s

# ============================================================================
# Coverage Report Generation (when tobari enabled)
# ============================================================================

when defined(tobari) and isMainModule:
  initTobari()
  # Tests run above
  writeCoverageJson("tobari/semantics.cover.json")
