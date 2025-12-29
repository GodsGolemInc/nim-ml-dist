## Collective Specification Module
##
## Defines collective operation specifications for distributed training.

import std/[options, tables, times, strformat]
import nimml_core

type
  CollectiveKind* = enum
    ckAllReduceSum
    ckAllReduceMean
    ckAllGather
    ckReduceScatter
    ckBroadcast
    ckAllToAll

  SyncMode* = enum
    smStrict          ## All must participate
    smElastic         ## Allow participant changes
    smBestEffort      ## No guarantees

  GroupType* = enum
    gtWorld           ## All workers
    gtDataParallel    ## DP group
    gtTensorParallel  ## TP group
    gtPipeline        ## PP group

  CollectiveGroup* = object
    groupId*: string
    members*: seq[string]
    groupType*: GroupType

  CollectiveSpec* = object
    id*: string
    kind*: CollectiveKind
    participants*: seq[string]
    inputRefs*: seq[TensorRef]
    outputRef*: Option[TensorRef]
    dtype*: DType
    syncMode*: SyncMode
    timeout*: Duration

  CollectivePlan* = object
    steps*: seq[CollectiveSpec]
    dependencies*: Table[string, seq[string]]

# ID generation
var collectiveIdCounter {.global.} = 0

proc generateId(): string =
  inc collectiveIdCounter
  "collective-" & $collectiveIdCounter

# Collective Spec constructors

proc newCollectiveSpec*(kind: CollectiveKind,
                        participants: seq[string],
                        dtype: DType = dtFloat32,
                        syncMode: SyncMode = smStrict,
                        timeout: Duration = initDuration(seconds = 60)): CollectiveSpec =
  CollectiveSpec(
    id: generateId(),
    kind: kind,
    participants: participants,
    inputRefs: @[],
    outputRef: none(TensorRef),
    dtype: dtype,
    syncMode: syncMode,
    timeout: timeout
  )

proc newAllReduceSum*(participants: seq[string],
                      inputRefs: seq[TensorRef] = @[],
                      dtype: DType = dtFloat32,
                      syncMode: SyncMode = smStrict): CollectiveSpec =
  result = newCollectiveSpec(ckAllReduceSum, participants, dtype, syncMode)
  result.inputRefs = inputRefs

proc newAllReduceMean*(participants: seq[string],
                       inputRefs: seq[TensorRef] = @[],
                       dtype: DType = dtFloat32,
                       syncMode: SyncMode = smStrict): CollectiveSpec =
  result = newCollectiveSpec(ckAllReduceMean, participants, dtype, syncMode)
  result.inputRefs = inputRefs

proc newAllGather*(participants: seq[string],
                   inputRefs: seq[TensorRef] = @[]): CollectiveSpec =
  result = newCollectiveSpec(ckAllGather, participants)
  result.inputRefs = inputRefs

proc newReduceScatter*(participants: seq[string],
                       inputRefs: seq[TensorRef] = @[]): CollectiveSpec =
  result = newCollectiveSpec(ckReduceScatter, participants)
  result.inputRefs = inputRefs

proc newBroadcast*(root: string, participants: seq[string],
                   inputRef: TensorRef = nil): CollectiveSpec =
  result = newCollectiveSpec(ckBroadcast, participants)
  if not inputRef.isNil:
    result.inputRefs = @[inputRef]

proc newAllToAll*(participants: seq[string],
                  inputRefs: seq[TensorRef] = @[]): CollectiveSpec =
  result = newCollectiveSpec(ckAllToAll, participants)
  result.inputRefs = inputRefs

# Group management

proc createGroup*(members: seq[string],
                  groupType: GroupType = gtWorld): CollectiveGroup =
  CollectiveGroup(
    groupId: "group-" & $members.len & "-" & $groupType,
    members: members,
    groupType: groupType
  )

proc splitWorld*(worldSize: int, dpSize, tpSize, ppSize: int): seq[CollectiveGroup] =
  ## Split world into DP, TP, PP groups
  result = @[]

  # Create DP groups
  for dpId in 0..<dpSize:
    var members: seq[string] = @[]
    for rank in 0..<worldSize:
      let dpRank = rank div (tpSize * ppSize)
      if dpRank == dpId:
        members.add("worker-" & $rank)
    result.add(createGroup(members, gtDataParallel))

  # Create TP groups
  for tpId in 0..<tpSize:
    var members: seq[string] = @[]
    for rank in 0..<worldSize:
      let tpRank = (rank div ppSize) mod tpSize
      if tpRank == tpId:
        members.add("worker-" & $rank)
    result.add(createGroup(members, gtTensorParallel))

# Collective Plan

proc newCollectivePlan*(): CollectivePlan =
  CollectivePlan(
    steps: @[],
    dependencies: initTable[string, seq[string]]()
  )

proc addStep*(plan: var CollectivePlan, spec: CollectiveSpec,
              dependsOn: seq[string] = @[]) =
  plan.steps.add(spec)
  if dependsOn.len > 0:
    plan.dependencies[spec.id] = dependsOn

proc planAllReduce*(participants: seq[string],
                    tensorRefs: seq[TensorRef]): CollectivePlan =
  ## Plan all-reduce operations for a training step
  result = newCollectivePlan()
  for tensorRef in tensorRefs:
    let spec = newAllReduceMean(participants, @[tensorRef])
    result.addStep(spec)

proc optimize*(plan: CollectivePlan): CollectivePlan =
  ## Optimize collective plan (fusion, overlap with compute)
  # Placeholder - would implement fusion of small collectives
  plan

proc summary*(spec: CollectiveSpec): string =
  fmt"Collective[{spec.kind}] id={spec.id} participants={spec.participants.len}"

proc summary*(plan: CollectivePlan): string =
  fmt"CollectivePlan: {plan.steps.len} steps"
