## Tests for communication module

import unittest
import std/[options, tables, strutils]
import nimml_core
import ../src/nimml_dist/communication

suite "Message":
  test "create message":
    let msg = newMessage(mkGradient, "worker-0")
    check msg.kind == mkGradient
    check msg.source == "worker-0"
    check msg.priority == mpNormal

  test "message with destination":
    let msg = newMessage(mkParameter, "w0", "w1")
    check msg.source == "w0"
    check msg.destination == "w1"
    check not msg.isBroadcast()

  test "broadcast message":
    let msg = newMessage(mkGradient, "w0")
    check msg.isBroadcast()

  test "message priority":
    let msg = newMessage(mkControl, "w0", priority = mpUrgent)
    check msg.priority == mpUrgent

  test "unique message ids":
    let m1 = newMessage(mkGradient, "w0")
    let m2 = newMessage(mkGradient, "w0")
    check m1.id != m2.id

  test "sequential sequence numbers":
    let m1 = newMessage(mkGradient, "w0")
    let m2 = newMessage(mkGradient, "w0")
    check m2.seqNum > m1.seqNum

  test "gradient message":
    let tensor = newTensorRef(newShape(100, 100), dtFloat32)
    let msg = newGradientMessage("w0", tensor)
    check msg.kind == mkGradient
    check msg.priority == mpHigh
    check "dtype" in msg.metadata
    check "shape" in msg.metadata

  test "activation message":
    let msg = newActivationMessage("stage-0", "stage-1", stageId = 0, microBatchId = 3)
    check msg.kind == mkActivation
    check msg.metadata["stage_id"] == "0"
    check msg.metadata["microbatch_id"] == "3"

  test "control message":
    let msg = newControlMessage("leader", "worker-1", "shutdown")
    check msg.kind == mkControl
    check msg.priority == mpUrgent
    check msg.metadata["command"] == "shutdown"

  test "heartbeat message":
    let msg = newHeartbeatMessage("worker-0")
    check msg.kind == mkHeartbeat

  test "barrier message":
    let msg = newBarrierMessage("w0", "barrier-1")
    check msg.kind == mkBarrier
    check msg.metadata["barrier_id"] == "barrier-1"

  test "set payload":
    var msg = newMessage(mkGradient, "w0")
    msg.setPayload(@[1'u8, 2, 3, 4])
    check msg.payload.len == 4

  test "add metadata":
    var msg = newMessage(mkGradient, "w0")
    msg.addMetadata("key", "value")
    check msg.metadata["key"] == "value"

  test "message summary":
    let msg = newMessage(mkGradient, "w0", "w1")
    let s = msg.summary()
    check "Gradient" in s
    check "w0->w1" in s

suite "Communication Operations":
  test "create comm op":
    let op = newCommOp(cpPointToPoint, "w0", @["w1"])
    check op.pattern == cpPointToPoint
    check op.source.get == "w0"
    check op.destinations == @["w1"]

  test "all reduce op":
    let workers = @["w0", "w1", "w2", "w3"]
    let op = newAllReduceOp(workers, tensorSize = 1000)
    check op.pattern == cpAllReduce
    check op.collective.isSome
    check op.tensorSize == 1000

  test "broadcast op":
    let op = newBroadcastOp("w0", @["w0", "w1", "w2", "w3"], 1000)
    check op.pattern == cpBroadcast
    check op.source.get == "w0"

  test "estimate cost point to point":
    let op = newCommOp(cpPointToPoint, "w0", @["w1"], tensorSize = 1_000_000)
    let cost = op.estimateCost(bandwidthGBps = 100.0)
    # 1M elements * 4 bytes / 100 GB/s
    check cost > 0.0
    check cost < 1.0  # Should be fast

  test "estimate cost all reduce":
    let workers = @["w0", "w1", "w2", "w3"]
    let op = newAllReduceOp(workers, tensorSize = 1_000_000)
    let cost = op.estimateCost(bandwidthGBps = 100.0)
    check cost > 0.0

  test "estimate cost ring all reduce":
    let op = CommOp(pattern: cpRingAllReduce, destinations: @["w0", "w1", "w2", "w3"],
                    tensorSize: 1_000_000, dtype: dtFloat32)
    let cost = op.estimateCost(bandwidthGBps = 100.0)
    check cost > 0.0

  test "op summary":
    let op = newCommOp(cpAllReduce, tensorSize = 1000)
    let s = op.summary()
    check "AllReduce" in s
    check "1000" in s

suite "Communication Schedule":
  test "create schedule":
    let schedule = newCommSchedule()
    check schedule.ops.len == 0
    check schedule.overlapWithCompute

  test "add ops":
    var schedule = newCommSchedule()
    schedule.addOp(newCommOp(cpPointToPoint))
    schedule.addOp(newCommOp(cpAllReduce))
    check schedule.ops.len == 2

  test "total cost":
    var schedule = newCommSchedule()
    schedule.addOp(newCommOp(cpPointToPoint, tensorSize = 1000))
    schedule.addOp(newCommOp(cpPointToPoint, tensorSize = 2000))
    let cost = schedule.totalCost()
    check cost > 0.0

  test "can overlap":
    var schedule = newCommSchedule(overlapWithCompute = true)
    schedule.addOp(newCommOp(cpAllReduce))
    check schedule.canOverlap()

  test "cannot overlap empty":
    let schedule = newCommSchedule(overlapWithCompute = true)
    check not schedule.canOverlap()  # No ops

  test "schedule summary":
    var schedule = newCommSchedule()
    schedule.addOp(newCommOp(cpAllReduce, tensorSize = 1000))
    let s = schedule.summary()
    check "1 ops" in s

suite "Network Topology":
  test "create ring topology":
    let nodes = @["n0", "n1", "n2", "n3"]
    let topo = newNetworkTopology(tkRing, nodes)
    check topo.kind == tkRing
    check topo.nodes.len == 4
    check topo.isConnected("n0", "n1")
    check topo.isConnected("n3", "n0")  # Ring wraps

  test "create full mesh":
    let nodes = @["n0", "n1", "n2"]
    let topo = newNetworkTopology(tkFullMesh, nodes)
    check topo.isConnected("n0", "n1")
    check topo.isConnected("n0", "n2")
    check topo.isConnected("n1", "n2")

  test "create tree topology":
    let nodes = @["n0", "n1", "n2", "n3", "n4"]
    let topo = newNetworkTopology(tkTree, nodes)
    # Root n0 should connect to children n1, n2
    check topo.isConnected("n0", "n1")
    check topo.isConnected("n0", "n2")

  test "node degree ring":
    let nodes = @["n0", "n1", "n2", "n3"]
    let topo = newNetworkTopology(tkRing, nodes)
    check topo.degree("n0") == 1  # Only forward in ring

  test "node degree full mesh":
    let nodes = @["n0", "n1", "n2", "n3"]
    let topo = newNetworkTopology(tkFullMesh, nodes)
    check topo.degree("n0") == 3  # Connected to all others

  test "set bandwidth":
    var topo = newNetworkTopology(tkFullMesh, @["n0", "n1"])
    topo.setEdgeBandwidth("n0", "n1", 200.0)
    check topo.getEdgeBandwidth("n0", "n1") == 200.0

  test "set latency":
    var topo = newNetworkTopology(tkFullMesh, @["n0", "n1"])
    topo.setEdgeLatency("n0", "n1", 0.5)
    check topo.getEdgeLatency("n0", "n1") == 0.5

  test "default bandwidth":
    let topo = newNetworkTopology(tkFullMesh, @["n0", "n1"])
    check topo.getEdgeBandwidth("n0", "n1") == 100.0  # Default

  test "topology summary":
    let topo = newNetworkTopology(tkRing, @["n0", "n1", "n2"])
    let s = topo.summary()
    check "Ring" in s
    check "3" in s

suite "Communication Planning":
  test "plan data parallel comm":
    let schedule = planDataParallelComm(worldSize = 4, tensorSizes = @[1000, 2000])
    check schedule.ops.len == 2
    check schedule.ops[0].pattern == cpAllReduce

  test "plan pipeline comm":
    let schedule = planPipelineComm(stages = 4, microBatches = 2)
    check schedule.ops.len > 0
    check schedule.overlapWithCompute

  test "data parallel with different dtypes":
    let schedule = planDataParallelComm(worldSize = 2, tensorSizes = @[1000],
                                         dtype = dtFloat16)
    check schedule.ops[0].dtype == dtFloat16

