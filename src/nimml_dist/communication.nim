## Communication Module
##
## Defines communication patterns and message types for distributed training.

import std/[options, tables, strformat, times, math]
import nimml_core
import collective

type
  CommunicationError* = object of CatchableError

  # Message types
  MessageKind* = enum
    mkGradient        ## Gradient update
    mkParameter       ## Parameter sync
    mkActivation      ## Forward activation (pipeline)
    mkGradientAct     ## Backward gradient (pipeline)
    mkControl         ## Control message
    mkHeartbeat       ## Heartbeat/health check
    mkBarrier         ## Barrier synchronization

  MessagePriority* = enum
    mpLow
    mpNormal
    mpHigh
    mpUrgent

  Message* = object
    id*: string
    kind*: MessageKind
    priority*: MessagePriority
    source*: string
    destination*: string     ## Empty for broadcast
    payload*: seq[byte]
    timestamp*: Time
    seqNum*: int
    metadata*: Table[string, string]

  # Communication patterns
  CommPattern* = enum
    cpPointToPoint    ## Direct P2P
    cpBroadcast       ## One to all
    cpAllReduce       ## All to all reduction
    cpAllGather       ## All to all gather
    cpScatter         ## One to many (partitioned)
    cpGather          ## Many to one
    cpRingAllReduce   ## Ring-based all-reduce
    cpTreeReduce      ## Tree-based reduction
    cpPipelineSend    ## Pipeline forward
    cpPipelineRecv    ## Pipeline backward

  # Communication schedule
  CommOp* = object
    pattern*: CommPattern
    collective*: Option[CollectiveSpec]
    source*: Option[string]
    destinations*: seq[string]
    tensorSize*: int
    dtype*: DType

  CommSchedule* = object
    ops*: seq[CommOp]
    overlapWithCompute*: bool
    bucketSize*: int          ## For gradient bucketing

  # Topology
  TopologyKind* = enum
    tkRing            ## Ring topology
    tkTree            ## Tree topology
    tkFullMesh        ## Full mesh
    tkHierarchical    ## Hierarchical (e.g., NVLink + IB)

  NetworkTopology* = object
    kind*: TopologyKind
    nodes*: seq[string]
    edges*: Table[string, seq[string]]  ## adjacency list
    bandwidth*: Table[string, float]    ## bandwidth per edge (GB/s)
    latency*: Table[string, float]      ## latency per edge (us)

# Message constructors

var messageIdCounter {.global.} = 0
var seqNumCounter {.global.} = 0

proc generateMessageId(): string =
  inc messageIdCounter
  "msg-" & $messageIdCounter

proc newMessage*(kind: MessageKind,
                 source: string,
                 destination: string = "",
                 priority: MessagePriority = mpNormal): Message =
  inc seqNumCounter
  Message(
    id: generateMessageId(),
    kind: kind,
    priority: priority,
    source: source,
    destination: destination,
    payload: @[],
    timestamp: getTime(),
    seqNum: seqNumCounter,
    metadata: initTable[string, string]()
  )

proc newGradientMessage*(source: string, tensorRef: TensorRef): Message =
  result = newMessage(mkGradient, source, priority = mpHigh)
  # Payload would be serialized tensor data
  result.metadata["dtype"] = $tensorRef.dtype
  result.metadata["shape"] = $tensorRef.shape.dims

proc newParameterMessage*(source: string, destination: string): Message =
  newMessage(mkParameter, source, destination)

proc newActivationMessage*(source: string, destination: string,
                           stageId: int, microBatchId: int): Message =
  result = newMessage(mkActivation, source, destination, mpHigh)
  result.metadata["stage_id"] = $stageId
  result.metadata["microbatch_id"] = $microBatchId

proc newControlMessage*(source: string, destination: string,
                        command: string): Message =
  result = newMessage(mkControl, source, destination, mpUrgent)
  result.metadata["command"] = command

proc newHeartbeatMessage*(source: string): Message =
  newMessage(mkHeartbeat, source)

proc newBarrierMessage*(source: string, barrierId: string): Message =
  result = newMessage(mkBarrier, source, priority = mpHigh)
  result.metadata["barrier_id"] = barrierId

proc isBroadcast*(msg: Message): bool =
  msg.destination.len == 0

proc setPayload*(msg: var Message, data: seq[byte]) =
  msg.payload = data

proc addMetadata*(msg: var Message, key, value: string) =
  msg.metadata[key] = value

# Communication operations

proc newCommOp*(pattern: CommPattern,
                source: string = "",
                destinations: seq[string] = @[],
                tensorSize: int = 0,
                dtype: DType = dtFloat32): CommOp =
  CommOp(
    pattern: pattern,
    collective: none(CollectiveSpec),
    source: if source.len > 0: some(source) else: none(string),
    destinations: destinations,
    tensorSize: tensorSize,
    dtype: dtype
  )

proc newAllReduceOp*(participants: seq[string],
                     tensorSize: int,
                     dtype: DType = dtFloat32): CommOp =
  let spec = newAllReduceSum(participants, dtype = dtype)
  CommOp(
    pattern: cpAllReduce,
    collective: some(spec),
    source: none(string),
    destinations: participants,
    tensorSize: tensorSize,
    dtype: dtype
  )

proc newBroadcastOp*(source: string,
                     destinations: seq[string],
                     tensorSize: int): CommOp =
  let spec = newBroadcast(source, destinations)
  CommOp(
    pattern: cpBroadcast,
    collective: some(spec),
    source: some(source),
    destinations: destinations,
    tensorSize: tensorSize,
    dtype: dtFloat32
  )

proc estimateCost*(op: CommOp, bandwidthGBps: float = 100.0): float =
  ## Estimate communication cost in milliseconds
  let bytesPerElement = case op.dtype
    of dtFloat32: 4
    of dtFloat16, dtBFloat16: 2
    of dtFloat64: 8
    of dtInt32: 4
    of dtInt64: 8
    else: 4

  let totalBytes = op.tensorSize * bytesPerElement
  let bytesPerMs = bandwidthGBps * 1e6  # GB/s to bytes/ms

  case op.pattern
  of cpPointToPoint:
    totalBytes.float / bytesPerMs
  of cpBroadcast:
    # Assuming tree broadcast: log2(N) steps
    let steps = if op.destinations.len > 0:
      max(1, (op.destinations.len.float).log2.int)
    else: 1
    totalBytes.float * steps.float / bytesPerMs
  of cpAllReduce, cpRingAllReduce:
    # Ring all-reduce: 2 * (N-1) / N * data
    let n = op.destinations.len.float
    if n <= 1: 0.0
    else: 2.0 * (n - 1) / n * totalBytes.float / bytesPerMs
  of cpAllGather:
    # All gather: (N-1) * data
    let n = op.destinations.len.float
    (n - 1) * totalBytes.float / bytesPerMs
  of cpScatter, cpGather:
    totalBytes.float / bytesPerMs
  of cpTreeReduce:
    # Tree reduce: log2(N) steps
    let steps = if op.destinations.len > 0:
      max(1, (op.destinations.len.float).log2.int)
    else: 1
    totalBytes.float * steps.float / bytesPerMs
  of cpPipelineSend, cpPipelineRecv:
    totalBytes.float / bytesPerMs

# Communication Schedule

proc newCommSchedule*(overlapWithCompute: bool = true,
                      bucketSize: int = 25_000_000): CommSchedule =
  CommSchedule(
    ops: @[],
    overlapWithCompute: overlapWithCompute,
    bucketSize: bucketSize
  )

proc addOp*(schedule: var CommSchedule, op: CommOp) =
  schedule.ops.add(op)

proc totalCost*(schedule: CommSchedule, bandwidthGBps: float = 100.0): float =
  ## Estimate total communication cost
  result = 0.0
  for op in schedule.ops:
    result += op.estimateCost(bandwidthGBps)

proc canOverlap*(schedule: CommSchedule): bool =
  ## Check if communication can overlap with computation
  schedule.overlapWithCompute and schedule.ops.len > 0

# Network Topology

proc newNetworkTopology*(kind: TopologyKind, nodes: seq[string]): NetworkTopology =
  result = NetworkTopology(
    kind: kind,
    nodes: nodes,
    edges: initTable[string, seq[string]](),
    bandwidth: initTable[string, float](),
    latency: initTable[string, float]()
  )

  # Build default edges based on topology
  case kind
  of tkRing:
    for i, node in nodes:
      let nextIdx = (i + 1) mod nodes.len
      result.edges[node] = @[nodes[nextIdx]]
  of tkFullMesh:
    for i, node in nodes:
      var neighbors: seq[string] = @[]
      for j, other in nodes:
        if i != j:
          neighbors.add(other)
      result.edges[node] = neighbors
  of tkTree:
    # Binary tree
    for i, node in nodes:
      var neighbors: seq[string] = @[]
      let left = 2 * i + 1
      let right = 2 * i + 2
      if left < nodes.len:
        neighbors.add(nodes[left])
      if right < nodes.len:
        neighbors.add(nodes[right])
      if i > 0:
        neighbors.add(nodes[(i - 1) div 2])  # parent
      result.edges[node] = neighbors
  of tkHierarchical:
    # Default to full mesh for hierarchical (would need more config)
    for i, node in nodes:
      var neighbors: seq[string] = @[]
      for j, other in nodes:
        if i != j:
          neighbors.add(other)
      result.edges[node] = neighbors

proc setEdgeBandwidth*(topo: var NetworkTopology, src, dst: string, bw: float) =
  let key = src & "->" & dst
  topo.bandwidth[key] = bw

proc setEdgeLatency*(topo: var NetworkTopology, src, dst: string, lat: float) =
  let key = src & "->" & dst
  topo.latency[key] = lat

proc getEdgeBandwidth*(topo: NetworkTopology, src, dst: string): float =
  let key = src & "->" & dst
  topo.bandwidth.getOrDefault(key, 100.0)  # Default 100 GB/s

proc getEdgeLatency*(topo: NetworkTopology, src, dst: string): float =
  let key = src & "->" & dst
  topo.latency.getOrDefault(key, 1.0)  # Default 1 us

proc degree*(topo: NetworkTopology, node: string): int =
  ## Get node degree (number of neighbors)
  if node in topo.edges:
    topo.edges[node].len
  else:
    0

proc isConnected*(topo: NetworkTopology, src, dst: string): bool =
  ## Check if two nodes are directly connected
  if src in topo.edges:
    dst in topo.edges[src]
  else:
    false

# Utility functions for common patterns

proc planDataParallelComm*(worldSize: int, tensorSizes: seq[int],
                           dtype: DType = dtFloat32): CommSchedule =
  ## Plan communication for data parallel training
  result = newCommSchedule()
  var workers: seq[string] = @[]
  for i in 0..<worldSize:
    workers.add("worker-" & $i)

  for size in tensorSizes:
    result.addOp(newAllReduceOp(workers, size, dtype))

proc planPipelineComm*(stages: int, microBatches: int): CommSchedule =
  ## Plan communication for pipeline parallel training
  result = newCommSchedule(overlapWithCompute = true)

  for mb in 0..<microBatches:
    # Forward pass: stage i -> stage i+1
    for stage in 0..<stages-1:
      let src = "stage-" & $stage
      let dst = "stage-" & $(stage + 1)
      result.addOp(newCommOp(cpPipelineSend, src, @[dst]))

    # Backward pass: stage i+1 -> stage i
    for stage in countdown(stages-1, 1):
      let src = "stage-" & $stage
      let dst = "stage-" & $(stage - 1)
      result.addOp(newCommOp(cpPipelineRecv, src, @[dst]))

# Summary

proc summary*(msg: Message): string =
  fmt"Message[{msg.kind}] {msg.source}->{msg.destination} seq={msg.seqNum}"

proc summary*(op: CommOp): string =
  fmt"CommOp[{op.pattern}] size={op.tensorSize}"

proc summary*(schedule: CommSchedule): string =
  let cost = schedule.totalCost()
  fmt"CommSchedule: {schedule.ops.len} ops, est_cost={cost:.2f}ms"

proc summary*(topo: NetworkTopology): string =
  fmt"NetworkTopology[{topo.kind}] nodes={topo.nodes.len}"

