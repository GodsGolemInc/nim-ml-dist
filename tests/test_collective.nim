## Tests for collective specification module

import unittest
import std/[strutils, tables]
import nimml_core
import ../src/nimml_dist/collective

suite "Collective Spec":
  test "create all reduce sum":
    let spec = newAllReduceSum(@["w0", "w1", "w2", "w3"])
    check spec.kind == ckAllReduceSum
    check spec.participants.len == 4

  test "create all reduce mean":
    let spec = newAllReduceMean(@["w0", "w1"])
    check spec.kind == ckAllReduceMean

  test "all reduce with inputs":
    let inputs = @[newTensorRef(newShape(100), dtFloat32)]
    let spec = newAllReduceMean(@["w0", "w1"], inputs)
    check spec.inputRefs.len == 1

  test "create all gather":
    let spec = newAllGather(@["w0", "w1", "w2"])
    check spec.kind == ckAllGather

  test "create reduce scatter":
    let spec = newReduceScatter(@["w0", "w1"])
    check spec.kind == ckReduceScatter

  test "create broadcast":
    let spec = newBroadcast("w0", @["w0", "w1", "w2", "w3"])
    check spec.kind == ckBroadcast

  test "create all to all":
    let spec = newAllToAll(@["w0", "w1", "w2", "w3"])
    check spec.kind == ckAllToAll

  test "spec has unique id":
    let spec1 = newAllReduceSum(@["w0", "w1"])
    let spec2 = newAllReduceSum(@["w0", "w1"])
    check spec1.id != spec2.id

  test "sync mode strict":
    let spec = newCollectiveSpec(ckAllReduceSum, @["w0"], syncMode = smStrict)
    check spec.syncMode == smStrict

  test "sync mode elastic":
    let spec = newCollectiveSpec(ckAllReduceSum, @["w0"], syncMode = smElastic)
    check spec.syncMode == smElastic

  test "summary":
    let spec = newAllReduceMean(@["w0", "w1", "w2"])
    let s = spec.summary()
    check "AllReduceMean" in s

suite "Collective Group":
  test "create group":
    let group = createGroup(@["w0", "w1", "w2"])
    check group.members.len == 3
    check group.groupType == gtWorld

  test "create DP group":
    let group = createGroup(@["w0", "w1"], gtDataParallel)
    check group.groupType == gtDataParallel

  test "create TP group":
    let group = createGroup(@["w0", "w1"], gtTensorParallel)
    check group.groupType == gtTensorParallel

  test "create PP group":
    let group = createGroup(@["w0", "w1"], gtPipeline)
    check group.groupType == gtPipeline

  test "split world":
    let groups = splitWorld(8, dpSize = 2, tpSize = 2, ppSize = 2)
    check groups.len > 0

suite "Collective Plan":
  test "create plan":
    let plan = newCollectivePlan()
    check plan.steps.len == 0

  test "add step":
    var plan = newCollectivePlan()
    let spec = newAllReduceMean(@["w0", "w1"])
    plan.addStep(spec)
    check plan.steps.len == 1

  test "add step with dependency":
    var plan = newCollectivePlan()
    let spec1 = newAllReduceMean(@["w0", "w1"])
    let spec2 = newAllGather(@["w0", "w1"])
    plan.addStep(spec1)
    plan.addStep(spec2, dependsOn = @[spec1.id])
    check plan.dependencies[spec2.id].len == 1

  test "plan all reduce":
    let tensors = @[newTensorRef(newShape(100), dtFloat32)]
    let plan = planAllReduce(@["w0", "w1"], tensors)
    check plan.steps.len == 1

  test "optimize plan":
    var plan = newCollectivePlan()
    plan.addStep(newAllReduceMean(@["w0", "w1"]))
    let optimized = plan.optimize()
    check optimized.steps.len == 1

  test "plan summary":
    var plan = newCollectivePlan()
    plan.addStep(newAllReduceMean(@["w0", "w1"]))
    let s = plan.summary()
    check "1 steps" in s
