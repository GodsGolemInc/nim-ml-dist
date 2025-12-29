# Package

version       = "0.0.4"
author        = "jasagiri"
description   = "Distributed ML semantics, plans, and consistency models"
license       = "MIT"
srcDir        = "src"

# Dependencies

requires "nim >= 2.0.0"
requires "nimml_core >= 0.0.4"

# Tasks
task test, "Run tests":
  exec "nim c -r --path:../nim-ml-core/src tests/test_semantics.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_plan.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_collective.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_consistency.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_worker.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_communication.nim"
