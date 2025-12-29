## Worker Module
##
## Defines worker abstractions for distributed training.

import std/[options, tables, strformat, times]

type
  WorkerError* = object of CatchableError

  WorkerState* = enum
    wsIdle            ## Worker is idle
    wsRunning         ## Worker is running
    wsSyncing         ## Worker is synchronizing
    wsPaused          ## Worker is paused
    wsFailed          ## Worker has failed

  WorkerConfig* = object
    workerId*: string
    rank*: int
    localRank*: int
    worldSize*: int
    localWorldSize*: int
    deviceId*: int
    memoryLimit*: int        ## Memory limit in bytes (0 = unlimited)

  WorkerMetrics* = object
    stepsCompleted*: int
    samplesProcessed*: int
    bytesTransferred*: int
    syncCount*: int
    lastStepDuration*: Duration
    averageStepDuration*: Duration
    idleTime*: Duration

  WorkerHandle* = object
    config*: WorkerConfig
    state*: WorkerState
    metrics*: WorkerMetrics
    currentStep*: int
    lastHeartbeat*: Time
    metadata*: Table[string, string]

  WorkerGroup* = object
    workers*: seq[WorkerHandle]
    leaderId*: string
    groupName*: string

# Worker Config

proc newWorkerConfig*(workerId: string,
                      rank: int,
                      worldSize: int,
                      localRank: int = 0,
                      localWorldSize: int = 1,
                      deviceId: int = 0,
                      memoryLimit: int = 0): WorkerConfig =
  if rank < 0 or rank >= worldSize:
    raise newException(WorkerError, fmt"Invalid rank {rank} for worldSize {worldSize}")
  if localRank < 0 or localRank >= localWorldSize:
    raise newException(WorkerError, fmt"Invalid localRank {localRank}")

  WorkerConfig(
    workerId: workerId,
    rank: rank,
    localRank: localRank,
    worldSize: worldSize,
    localWorldSize: localWorldSize,
    deviceId: deviceId,
    memoryLimit: memoryLimit
  )

proc isLeader*(config: WorkerConfig): bool =
  ## Check if this worker is the global leader (rank 0)
  config.rank == 0

proc isLocalLeader*(config: WorkerConfig): bool =
  ## Check if this worker is the local leader (local rank 0)
  config.localRank == 0

proc nodeId*(config: WorkerConfig): int =
  ## Get node ID based on ranks
  config.rank div config.localWorldSize

# Worker Metrics

proc newWorkerMetrics*(): WorkerMetrics =
  WorkerMetrics(
    stepsCompleted: 0,
    samplesProcessed: 0,
    bytesTransferred: 0,
    syncCount: 0,
    lastStepDuration: initDuration(),
    averageStepDuration: initDuration(),
    idleTime: initDuration()
  )

proc recordStep*(metrics: var WorkerMetrics, duration: Duration, samples: int) =
  ## Record a completed step
  metrics.stepsCompleted += 1
  metrics.samplesProcessed += samples
  metrics.lastStepDuration = duration

  # Update running average
  let totalDuration = metrics.averageStepDuration.inNanoseconds * (metrics.stepsCompleted - 1) +
                      duration.inNanoseconds
  metrics.averageStepDuration = initDuration(nanoseconds = totalDuration div metrics.stepsCompleted)

proc recordSync*(metrics: var WorkerMetrics, bytesTransferred: int) =
  ## Record a sync operation
  metrics.syncCount += 1
  metrics.bytesTransferred += bytesTransferred

proc throughput*(metrics: WorkerMetrics): float =
  ## Compute samples per second
  if metrics.averageStepDuration.inNanoseconds == 0:
    return 0.0
  let samplesPerStep = metrics.samplesProcessed.float / metrics.stepsCompleted.float
  let secondsPerStep = metrics.averageStepDuration.inNanoseconds.float / 1e9
  samplesPerStep / secondsPerStep

# Worker Handle

proc newWorkerHandle*(config: WorkerConfig): WorkerHandle =
  WorkerHandle(
    config: config,
    state: wsIdle,
    metrics: newWorkerMetrics(),
    currentStep: 0,
    lastHeartbeat: getTime(),
    metadata: initTable[string, string]()
  )

proc updateHeartbeat*(handle: var WorkerHandle) =
  ## Update last heartbeat time
  handle.lastHeartbeat = getTime()

proc setState*(handle: var WorkerHandle, state: WorkerState) =
  ## Set worker state
  handle.state = state
  handle.updateHeartbeat()

proc incrementStep*(handle: var WorkerHandle) =
  ## Increment current step
  handle.currentStep += 1
  handle.updateHeartbeat()

proc timeSinceHeartbeat*(handle: WorkerHandle): Duration =
  ## Time since last heartbeat
  getTime() - handle.lastHeartbeat

proc isHealthy*(handle: WorkerHandle, timeout: Duration = initDuration(seconds = 60)): bool =
  ## Check if worker is healthy (not failed and responsive)
  handle.state != wsFailed and handle.timeSinceHeartbeat() < timeout

proc setMetadata*(handle: var WorkerHandle, key, value: string) =
  handle.metadata[key] = value

proc getMetadata*(handle: WorkerHandle, key: string): Option[string] =
  if key in handle.metadata:
    some(handle.metadata[key])
  else:
    none(string)

# Worker Group

proc newWorkerGroup*(name: string = "default"): WorkerGroup =
  WorkerGroup(
    workers: @[],
    leaderId: "",
    groupName: name
  )

proc addWorker*(group: var WorkerGroup, handle: WorkerHandle) =
  ## Add a worker to the group
  group.workers.add(handle)
  # First worker becomes leader
  if group.workers.len == 1:
    group.leaderId = handle.config.workerId

proc removeWorker*(group: var WorkerGroup, workerId: string) =
  ## Remove a worker from the group
  var idx = -1
  for i, w in group.workers:
    if w.config.workerId == workerId:
      idx = i
      break
  if idx >= 0:
    group.workers.delete(idx)
    # If leader was removed, elect new leader
    if group.leaderId == workerId and group.workers.len > 0:
      group.leaderId = group.workers[0].config.workerId

proc getWorker*(group: WorkerGroup, workerId: string): Option[WorkerHandle] =
  ## Get a worker by ID
  for w in group.workers:
    if w.config.workerId == workerId:
      return some(w)
  none(WorkerHandle)

proc getLeader*(group: WorkerGroup): Option[WorkerHandle] =
  group.getWorker(group.leaderId)

proc size*(group: WorkerGroup): int =
  group.workers.len

proc healthyCount*(group: WorkerGroup): int =
  ## Count healthy workers
  result = 0
  for w in group.workers:
    if w.isHealthy():
      result += 1

proc allHealthy*(group: WorkerGroup): bool =
  ## Check if all workers are healthy
  group.healthyCount() == group.size()

proc minStep*(group: WorkerGroup): int =
  ## Get minimum step across all workers
  result = high(int)
  for w in group.workers:
    if w.currentStep < result:
      result = w.currentStep

proc maxStep*(group: WorkerGroup): int =
  ## Get maximum step across all workers
  result = 0
  for w in group.workers:
    if w.currentStep > result:
      result = w.currentStep

proc staleness*(group: WorkerGroup): int =
  ## Get current staleness (max - min step)
  group.maxStep() - group.minStep()

proc totalSamplesProcessed*(group: WorkerGroup): int =
  ## Total samples processed by all workers
  result = 0
  for w in group.workers:
    result += w.metrics.samplesProcessed

proc averageThroughput*(group: WorkerGroup): float =
  ## Average throughput across all workers
  if group.workers.len == 0:
    return 0.0
  var total = 0.0
  for w in group.workers:
    total += w.metrics.throughput()
  total / group.workers.len.float

# Factory functions for common setups

proc createWorkerGroup*(worldSize: int, prefix: string = "worker"): WorkerGroup =
  ## Create a worker group with given world size
  result = newWorkerGroup()
  for i in 0..<worldSize:
    let config = newWorkerConfig(
      workerId = fmt"{prefix}-{i}",
      rank = i,
      worldSize = worldSize
    )
    result.addWorker(newWorkerHandle(config))

proc createLocalWorkerGroup*(worldSize, localWorldSize: int,
                             nodeId: int = 0,
                             prefix: string = "worker"): WorkerGroup =
  ## Create a worker group for a single node in multi-node setup
  result = newWorkerGroup(fmt"node-{nodeId}")
  let startRank = nodeId * localWorldSize
  for i in 0..<localWorldSize:
    let config = newWorkerConfig(
      workerId = fmt"{prefix}-{startRank + i}",
      rank = startRank + i,
      worldSize = worldSize,
      localRank = i,
      localWorldSize = localWorldSize,
      deviceId = i
    )
    result.addWorker(newWorkerHandle(config))

# Summary

proc summary*(config: WorkerConfig): string =
  fmt"Worker[{config.workerId}] rank={config.rank}/{config.worldSize} local={config.localRank}/{config.localWorldSize}"

proc summary*(handle: WorkerHandle): string =
  fmt"WorkerHandle[{handle.config.workerId}] state={handle.state} step={handle.currentStep}"

proc summary*(group: WorkerGroup): string =
  let healthy = group.healthyCount()
  fmt"WorkerGroup[{group.groupName}] size={group.size()} healthy={healthy} staleness={group.staleness()}"

