## Tests for worker module

import unittest
import std/[options, times, strutils]
import ../src/nimml_dist/worker

suite "Worker Config":
  test "create worker config":
    let config = newWorkerConfig("worker-0", rank = 0, worldSize = 4)
    check config.workerId == "worker-0"
    check config.rank == 0
    check config.worldSize == 4
    check config.localRank == 0
    check config.localWorldSize == 1

  test "create multi-node config":
    let config = newWorkerConfig("worker-1", rank = 1, worldSize = 8,
                                  localRank = 1, localWorldSize = 4)
    check config.rank == 1
    check config.localRank == 1
    check config.localWorldSize == 4

  test "invalid rank":
    expect(WorkerError):
      discard newWorkerConfig("w", rank = 5, worldSize = 4)

  test "invalid local rank":
    expect(WorkerError):
      discard newWorkerConfig("w", rank = 0, worldSize = 4,
                               localRank = 2, localWorldSize = 2)

  test "is leader":
    let leader = newWorkerConfig("w0", rank = 0, worldSize = 4)
    let worker = newWorkerConfig("w1", rank = 1, worldSize = 4)
    check leader.isLeader()
    check not worker.isLeader()

  test "is local leader":
    let localLeader = newWorkerConfig("w", rank = 0, worldSize = 8,
                                       localRank = 0, localWorldSize = 4)
    let localWorker = newWorkerConfig("w", rank = 1, worldSize = 8,
                                       localRank = 1, localWorldSize = 4)
    check localLeader.isLocalLeader()
    check not localWorker.isLocalLeader()

  test "node id":
    # 8 workers, 4 per node = 2 nodes
    let w0 = newWorkerConfig("w0", rank = 0, worldSize = 8,
                              localRank = 0, localWorldSize = 4)
    let w4 = newWorkerConfig("w4", rank = 4, worldSize = 8,
                              localRank = 0, localWorldSize = 4)
    check w0.nodeId() == 0
    check w4.nodeId() == 1

  test "config summary":
    let config = newWorkerConfig("worker-0", rank = 0, worldSize = 4)
    let s = config.summary()
    check "worker-0" in s
    check "0/4" in s

suite "Worker Metrics":
  test "create metrics":
    let metrics = newWorkerMetrics()
    check metrics.stepsCompleted == 0
    check metrics.samplesProcessed == 0

  test "record step":
    var metrics = newWorkerMetrics()
    metrics.recordStep(initDuration(milliseconds = 100), samples = 32)
    check metrics.stepsCompleted == 1
    check metrics.samplesProcessed == 32
    check metrics.lastStepDuration.inMilliseconds == 100

  test "record multiple steps":
    var metrics = newWorkerMetrics()
    metrics.recordStep(initDuration(milliseconds = 100), samples = 32)
    metrics.recordStep(initDuration(milliseconds = 200), samples = 32)
    check metrics.stepsCompleted == 2
    check metrics.samplesProcessed == 64
    # Average should be 150ms
    check metrics.averageStepDuration.inMilliseconds == 150

  test "record sync":
    var metrics = newWorkerMetrics()
    metrics.recordSync(1024)
    metrics.recordSync(2048)
    check metrics.syncCount == 2
    check metrics.bytesTransferred == 3072

  test "throughput":
    var metrics = newWorkerMetrics()
    # 100ms per step, 32 samples = 320 samples/second
    metrics.recordStep(initDuration(milliseconds = 100), samples = 32)
    let tp = metrics.throughput()
    check tp > 300.0
    check tp < 340.0

  test "throughput zero steps":
    let metrics = newWorkerMetrics()
    check metrics.throughput() == 0.0

suite "Worker Handle":
  test "create handle":
    let config = newWorkerConfig("w0", rank = 0, worldSize = 4)
    let handle = newWorkerHandle(config)
    check handle.state == wsIdle
    check handle.currentStep == 0

  test "set state":
    let config = newWorkerConfig("w0", rank = 0, worldSize = 4)
    var handle = newWorkerHandle(config)
    handle.setState(wsRunning)
    check handle.state == wsRunning

  test "increment step":
    let config = newWorkerConfig("w0", rank = 0, worldSize = 4)
    var handle = newWorkerHandle(config)
    handle.incrementStep()
    handle.incrementStep()
    check handle.currentStep == 2

  test "is healthy":
    let config = newWorkerConfig("w0", rank = 0, worldSize = 4)
    var handle = newWorkerHandle(config)
    check handle.isHealthy()
    handle.setState(wsFailed)
    check not handle.isHealthy()

  test "metadata":
    let config = newWorkerConfig("w0", rank = 0, worldSize = 4)
    var handle = newWorkerHandle(config)
    handle.setMetadata("gpu", "A100")
    check handle.getMetadata("gpu").get == "A100"
    check handle.getMetadata("missing").isNone

  test "handle summary":
    let config = newWorkerConfig("w0", rank = 0, worldSize = 4)
    let handle = newWorkerHandle(config)
    let s = handle.summary()
    check "w0" in s
    check "Idle" in s

suite "Worker Group":
  test "create group":
    let group = newWorkerGroup("test")
    check group.size() == 0
    check group.groupName == "test"

  test "add workers":
    var group = newWorkerGroup()
    let c0 = newWorkerConfig("w0", rank = 0, worldSize = 2)
    let c1 = newWorkerConfig("w1", rank = 1, worldSize = 2)
    group.addWorker(newWorkerHandle(c0))
    group.addWorker(newWorkerHandle(c1))
    check group.size() == 2

  test "first worker becomes leader":
    var group = newWorkerGroup()
    let c0 = newWorkerConfig("w0", rank = 0, worldSize = 2)
    let c1 = newWorkerConfig("w1", rank = 1, worldSize = 2)
    group.addWorker(newWorkerHandle(c0))
    group.addWorker(newWorkerHandle(c1))
    check group.leaderId == "w0"

  test "get worker":
    var group = newWorkerGroup()
    let c0 = newWorkerConfig("w0", rank = 0, worldSize = 2)
    group.addWorker(newWorkerHandle(c0))
    check group.getWorker("w0").isSome
    check group.getWorker("unknown").isNone

  test "get leader":
    var group = newWorkerGroup()
    let c0 = newWorkerConfig("w0", rank = 0, worldSize = 2)
    group.addWorker(newWorkerHandle(c0))
    let leader = group.getLeader()
    check leader.isSome
    check leader.get.config.workerId == "w0"

  test "remove worker":
    var group = newWorkerGroup()
    let c0 = newWorkerConfig("w0", rank = 0, worldSize = 2)
    let c1 = newWorkerConfig("w1", rank = 1, worldSize = 2)
    group.addWorker(newWorkerHandle(c0))
    group.addWorker(newWorkerHandle(c1))
    group.removeWorker("w0")
    check group.size() == 1
    check group.leaderId == "w1"  # New leader elected

  test "healthy count":
    var group = createWorkerGroup(4)
    check group.healthyCount() == 4
    check group.allHealthy()

  test "min max step":
    var group = newWorkerGroup()
    for i in 0..<3:
      let c = newWorkerConfig("w" & $i, rank = i, worldSize = 3)
      var h = newWorkerHandle(c)
      for _ in 0..i:
        h.incrementStep()
      group.addWorker(h)
    check group.minStep() == 1
    check group.maxStep() == 3

  test "staleness":
    var group = newWorkerGroup()
    for i in 0..<3:
      let c = newWorkerConfig("w" & $i, rank = i, worldSize = 3)
      var h = newWorkerHandle(c)
      for _ in 0..<(i * 2):
        h.incrementStep()
      group.addWorker(h)
    # Steps: 0, 2, 4 -> staleness = 4
    check group.staleness() == 4

  test "group summary":
    let group = createWorkerGroup(4)
    let s = group.summary()
    check "size=4" in s
    check "healthy=4" in s

suite "Factory Functions":
  test "create worker group":
    let group = createWorkerGroup(4)
    check group.size() == 4
    check group.getWorker("worker-0").isSome
    check group.getWorker("worker-3").isSome

  test "create worker group custom prefix":
    let group = createWorkerGroup(2, prefix = "gpu")
    check group.getWorker("gpu-0").isSome
    check group.getWorker("gpu-1").isSome

  test "create local worker group":
    let group = createLocalWorkerGroup(worldSize = 8, localWorldSize = 4, nodeId = 1)
    check group.size() == 4
    check group.groupName == "node-1"
    # Node 1 has ranks 4-7
    let w = group.getWorker("worker-4")
    check w.isSome
    check w.get.config.rank == 4
    check w.get.config.localRank == 0

