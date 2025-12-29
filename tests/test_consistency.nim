## Tests for consistency module

import unittest
import std/[options, tables, json, strutils]
import ../src/nimml_dist/consistency

suite "Staleness Policy":
  test "create default staleness policy":
    let policy = newStalenessPolicy()
    check policy.maxStaleness == 0
    check policy.staleTolerance == 0.0

  test "create custom staleness policy":
    let policy = newStalenessPolicy(maxStaleness = 5, staleTolerance = 0.1)
    check policy.maxStaleness == 5
    check policy.staleTolerance == 0.1

suite "Checkpoint Policy":
  test "create default checkpoint policy":
    let policy = newCheckpointPolicy()
    check policy.frequency == 1000
    check policy.keepLast == 3
    check policy.async == true
    check policy.location == "./checkpoints"

  test "create custom checkpoint policy":
    let policy = newCheckpointPolicy(
      frequency = 500,
      keepLast = 5,
      async = false,
      location = "/data/checkpoints"
    )
    check policy.frequency == 500
    check policy.keepLast == 5
    check policy.async == false
    check policy.location == "/data/checkpoints"

  test "checkpoint path":
    let policy = newCheckpointPolicy(location = "./ckpt")
    check policy.checkpointPath(100) == "./ckpt/checkpoint_100.json"

  test "should checkpoint":
    let policy = newCheckpointPolicy(frequency = 100)
    check not policy.shouldCheckpoint(0)
    check not policy.shouldCheckpoint(50)
    check policy.shouldCheckpoint(100)
    check policy.shouldCheckpoint(200)
    check not policy.shouldCheckpoint(150)

suite "Consistency Model":
  test "create default BSP model":
    let model = newConsistencyModel()
    check model.kind == ckBSP
    check model.staleness.maxStaleness == 0
    check model.checkpointPolicy.isNone

  test "create ASP model":
    let model = newConsistencyModel(ckASP, newStalenessPolicy(10))
    check model.kind == ckASP
    check model.staleness.maxStaleness == 10

  test "create SSP model":
    let model = newConsistencyModel(ckSSP, newStalenessPolicy(5))
    check model.kind == ckSSP
    check model.staleness.maxStaleness == 5

  test "create Local model":
    let model = newConsistencyModel(ckLocal)
    check model.kind == ckLocal

  test "with checkpoint policy":
    let cp = newCheckpointPolicy()
    let model = newConsistencyModel(ckBSP, checkpointPolicy = some(cp))
    check model.checkpointPolicy.isSome
    check model.checkpointPolicy.get.frequency == 1000

  test "default BSP factory":
    let model = defaultBSP()
    check model.kind == ckBSP

  test "default ASP factory":
    let model = defaultASP(maxStaleness = 15)
    check model.kind == ckASP
    check model.staleness.maxStaleness == 15

  test "default SSP factory":
    let model = defaultSSP(maxStaleness = 3)
    check model.kind == ckSSP
    check model.staleness.maxStaleness == 3

  test "default Local SGD factory":
    let model = defaultLocalSGD(syncFrequency = 20)
    check model.kind == ckLocal

  test "summary":
    let model = defaultASP(10)
    let s = model.summary()
    check "ASP" in s
    check "10" in s

suite "Sync State":
  test "create sync state":
    let state = newSyncState(@["w0", "w1", "w2", "w3"])
    check state.globalStep == 0
    check state.participants.len == 4
    check state.participantSteps.len == 4

  test "initial steps are zero":
    let state = newSyncState(@["w0", "w1"])
    check state.participantSteps["w0"] == 0
    check state.participantSteps["w1"] == 0

  test "update step":
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w0", 5)
    check state.participantSteps["w0"] == 5
    check state.participantSteps["w1"] == 0

  test "update unknown worker":
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("unknown", 5)  # Should not crash
    check "unknown" notin state.participantSteps

  test "min step":
    var state = newSyncState(@["w0", "w1", "w2"])
    state.updateStep("w0", 10)
    state.updateStep("w1", 5)
    state.updateStep("w2", 8)
    check state.minStep() == 5

  test "max step":
    var state = newSyncState(@["w0", "w1", "w2"])
    state.updateStep("w0", 10)
    state.updateStep("w1", 5)
    state.updateStep("w2", 8)
    check state.maxStep() == 10

  test "staleness":
    var state = newSyncState(@["w0", "w1", "w2"])
    state.updateStep("w0", 10)
    state.updateStep("w1", 5)
    state.updateStep("w2", 8)
    check state.staleness() == 5  # 10 - 5

  test "summary":
    let state = newSyncState(@["w0", "w1"])
    let s = state.summary()
    check "step=0" in s
    check "participants=2" in s

suite "Consistency Validation":
  test "BSP validates same step":
    let model = defaultBSP()
    var state = newSyncState(@["w0", "w1"])
    # All at step 0, staleness is 0
    check model.validateStep(state, "w0", 1)

  test "BSP rejects different steps":
    let model = defaultBSP()
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w0", 5)
    state.updateStep("w1", 3)
    # Staleness is 2, not 0
    check not model.validateStep(state, "w0", 6)

  test "ASP allows within staleness":
    let model = defaultASP(maxStaleness = 5)
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w0", 0)
    state.updateStep("w1", 2)
    # Proposed step 5, min is 0, staleness would be 5
    check model.validateStep(state, "w0", 5)

  test "ASP rejects exceeding staleness":
    let model = defaultASP(maxStaleness = 5)
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w0", 0)
    state.updateStep("w1", 2)
    # Proposed step 6, min is 0, staleness would be 6 > 5
    check not model.validateStep(state, "w0", 6)

  test "SSP bounded staleness":
    let model = defaultSSP(maxStaleness = 3)
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w1", 5)
    # Proposed step 8, min is 0 (w0), staleness would be 8 > 3
    check not model.validateStep(state, "w0", 8)

  test "Local always allows":
    let model = defaultLocalSGD()
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w0", 100)
    state.updateStep("w1", 5)
    # Any staleness is allowed
    check model.validateStep(state, "w1", 200)

suite "Should Sync":
  test "BSP always syncs":
    let model = defaultBSP()
    let state = newSyncState(@["w0", "w1"])
    check model.shouldSync(state)

  test "ASP syncs at staleness threshold":
    let model = defaultASP(maxStaleness = 5)
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w0", 10)
    state.updateStep("w1", 5)
    # Staleness is 5, should sync
    check model.shouldSync(state)

  test "ASP no sync under threshold":
    let model = defaultASP(maxStaleness = 5)
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w0", 8)
    state.updateStep("w1", 5)
    # Staleness is 3 < 5
    check not model.shouldSync(state)

  test "Local never syncs through this":
    let model = defaultLocalSGD()
    var state = newSyncState(@["w0", "w1"])
    state.updateStep("w0", 100)
    state.updateStep("w1", 5)
    # Local SGD syncs via different mechanism
    check not model.shouldSync(state)

suite "Checkpoint":
  test "create checkpoint":
    let cp = newCheckpoint(100)
    check cp.step == 100
    check cp.modelStateJson.kind == JObject
    check cp.optimizerStateJson.kind == JObject

  test "add metadata":
    var cp = newCheckpoint(100)
    cp.addMetadata("model_name", "transformer")
    cp.addMetadata("version", "1.0")
    check cp.metadata["model_name"] == "transformer"
    check cp.metadata["version"] == "1.0"

  test "to json":
    var cp = newCheckpoint(100)
    cp.addMetadata("key", "value")
    let j = cp.toJson()
    check j["step"].getInt() == 100
    check j.hasKey("timestamp")
    check j.hasKey("model_state")
    check j.hasKey("optimizer_state")
    check j["metadata"]["key"].getStr() == "value"

