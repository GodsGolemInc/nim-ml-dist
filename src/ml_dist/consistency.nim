## Consistency Module
##
## Defines consistency models for distributed training.

import std/[options, tables, times, strformat, json]

type
  ConsistencyError* = object of CatchableError

  # Reexport from semantics for convenience
  ConsistencyKind* = enum
    ckBSP             ## Bulk Synchronous Parallel (strict)
    ckASP             ## Asynchronous Parallel (stale gradients)
    ckSSP             ## Stale Synchronous Parallel (bounded staleness)
    ckLocal           ## Local SGD (periodic sync)

  StalenessPolicy* = object
    maxStaleness*: int        ## Max allowed stale iterations
    staleTolerance*: float    ## Allowed gradient magnitude difference

  CheckpointPolicy* = object
    frequency*: int           ## Checkpoint every N steps
    keepLast*: int            ## Number of checkpoints to keep
    async*: bool              ## Async checkpointing
    location*: string         ## Checkpoint storage path

  ConsistencyModel* = object
    kind*: ConsistencyKind
    staleness*: StalenessPolicy
    checkpointPolicy*: Option[CheckpointPolicy]

  SyncState* = object
    globalStep*: int
    participants*: seq[string]
    participantSteps*: Table[string, int]
    syncBarrier*: string

  Checkpoint* = object
    step*: int
    timestamp*: Time
    modelStateJson*: JsonNode
    optimizerStateJson*: JsonNode
    rngState*: seq[byte]
    metadata*: Table[string, string]

# Staleness Policy

proc newStalenessPolicy*(maxStaleness: int = 0,
                         staleTolerance: float = 0.0): StalenessPolicy =
  StalenessPolicy(
    maxStaleness: maxStaleness,
    staleTolerance: staleTolerance
  )

# Checkpoint Policy

proc newCheckpointPolicy*(frequency: int = 1000,
                          keepLast: int = 3,
                          async: bool = true,
                          location: string = "./checkpoints"): CheckpointPolicy =
  CheckpointPolicy(
    frequency: frequency,
    keepLast: keepLast,
    async: async,
    location: location
  )

# Consistency Model

proc newConsistencyModel*(kind: ConsistencyKind = ckBSP,
                          staleness: StalenessPolicy = newStalenessPolicy(),
                          checkpointPolicy: Option[CheckpointPolicy] = none(CheckpointPolicy)): ConsistencyModel =
  ConsistencyModel(
    kind: kind,
    staleness: staleness,
    checkpointPolicy: checkpointPolicy
  )

proc defaultBSP*(): ConsistencyModel =
  ## Strict bulk synchronous parallel
  newConsistencyModel(ckBSP)

proc defaultASP*(maxStaleness: int = 10): ConsistencyModel =
  ## Async with bounded staleness
  newConsistencyModel(ckASP, newStalenessPolicy(maxStaleness))

proc defaultSSP*(maxStaleness: int = 5): ConsistencyModel =
  ## Stale synchronous parallel
  newConsistencyModel(ckSSP, newStalenessPolicy(maxStaleness))

proc defaultLocalSGD*(syncFrequency: int = 10): ConsistencyModel =
  ## Local SGD with periodic sync
  newConsistencyModel(ckLocal)

# Sync State

proc newSyncState*(participants: seq[string]): SyncState =
  var steps = initTable[string, int]()
  for p in participants:
    steps[p] = 0

  SyncState(
    globalStep: 0,
    participants: participants,
    participantSteps: steps,
    syncBarrier: ""
  )

proc updateStep*(state: var SyncState, workerId: string, step: int) =
  if workerId in state.participantSteps:
    state.participantSteps[workerId] = step

proc minStep*(state: SyncState): int =
  ## Get minimum step across all participants
  result = high(int)
  for step in state.participantSteps.values:
    if step < result:
      result = step

proc maxStep*(state: SyncState): int =
  ## Get maximum step across all participants
  result = 0
  for step in state.participantSteps.values:
    if step > result:
      result = step

proc staleness*(state: SyncState): int =
  ## Get current staleness (max - min step)
  state.maxStep() - state.minStep()

proc validateStep*(model: ConsistencyModel, state: SyncState,
                   workerId: string, proposedStep: int): bool =
  ## Check if worker can proceed with its step
  case model.kind
  of ckBSP:
    # All workers must be at the same step
    state.staleness() == 0

  of ckASP:
    # Any step allowed within staleness bound
    let newStaleness = proposedStep - state.minStep()
    newStaleness <= model.staleness.maxStaleness

  of ckSSP:
    # Bounded staleness
    let newStaleness = proposedStep - state.minStep()
    newStaleness <= model.staleness.maxStaleness

  of ckLocal:
    # Always allowed in local SGD
    true

proc shouldSync*(model: ConsistencyModel, state: SyncState): bool =
  ## Check if synchronization is needed
  case model.kind
  of ckBSP:
    true  # Always sync
  of ckASP, ckSSP:
    state.staleness() >= model.staleness.maxStaleness
  of ckLocal:
    false  # Sync handled separately

# Checkpoint

proc newCheckpoint*(step: int): Checkpoint =
  Checkpoint(
    step: step,
    timestamp: getTime(),
    modelStateJson: newJObject(),
    optimizerStateJson: newJObject(),
    rngState: @[],
    metadata: initTable[string, string]()
  )

proc addMetadata*(cp: var Checkpoint, key, value: string) =
  cp.metadata[key] = value

proc toJson*(cp: Checkpoint): JsonNode =
  ## Serialize checkpoint to JSON
  result = newJObject()
  result["step"] = newJInt(cp.step)
  result["timestamp"] = newJString($cp.timestamp.toUnix())
  result["model_state"] = cp.modelStateJson
  result["optimizer_state"] = cp.optimizerStateJson

  var metaJson = newJObject()
  for k, v in cp.metadata:
    metaJson[k] = newJString(v)
  result["metadata"] = metaJson

proc checkpointPath*(policy: CheckpointPolicy, step: int): string =
  ## Generate checkpoint file path
  fmt"{policy.location}/checkpoint_{step}.json"

proc shouldCheckpoint*(policy: CheckpointPolicy, step: int): bool =
  ## Check if we should save checkpoint at this step
  step > 0 and step mod policy.frequency == 0

# Summary

proc summary*(model: ConsistencyModel): string =
  result = fmt"ConsistencyModel: {model.kind}"
  if model.staleness.maxStaleness > 0:
    result &= fmt" (max_staleness={model.staleness.maxStaleness})"

proc summary*(state: SyncState): string =
  fmt"SyncState: step={state.globalStep}, staleness={state.staleness()}, participants={state.participants.len}"
