# Package

version       = "0.0.4"
author        = "jasagiri"
description   = "Distributed ML semantics, plans, and consistency models"
license       = "Apache-2.0"
srcDir        = "src"

# Dependencies

requires "nim >= 2.0.0"
requires "ml_core >= 0.0.4"

# Tasks
task test, "Run tests":
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_semantics.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_plan.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_collective.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_consistency.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_worker.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_communication.nim"

task testall, "Run all tests with summary":
  echo "Running all tests..."
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_semantics.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_plan.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_collective.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_consistency.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_worker.nim"
  exec "nim c -r --path:../_release/nim-ml-core/src tests/test_communication.nim"
  echo "All tests completed"
