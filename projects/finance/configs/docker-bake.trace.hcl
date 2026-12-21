# Load alongside docker-bake.hcl via BUILDX_BAKE_FILE (see ../docs/trace-observations.md).
# Isolate the finance_agent observability build from the default Gym and RL images.
# Source branch: NVIDIA-NeMo/Gym wchai/finance-tool-error-and-token-metrics.
variable "FINANCE_TRACE_GYM_COMMIT" {
  default = "9428d9e5e5494bd632866f165e858eb06c01b0e2"
}

target "finance-trace-gym-base" {
  inherits = ["nemo-gym-base"]
  context  = "https://github.com/NVIDIA-NeMo/Gym.git#${FINANCE_TRACE_GYM_COMMIT}"
  args = {
    GYM_GIT_REF     = FINANCE_TRACE_GYM_COMMIT
    NEMO_GYM_COMMIT = FINANCE_TRACE_GYM_COMMIT
  }
}

target "finance-trace-gym" {
  inherits = ["nemo-gym"]
  contexts = {
    nemo-gym-base = "target:finance-trace-gym-base"
  }
  args = {
    NEMO_GYM_COMMIT = FINANCE_TRACE_GYM_COMMIT
  }
  tags = ["${REGISTRY}/nvflow-finance-trace-gym:${substr(FINANCE_TRACE_GYM_COMMIT, 0, 7)}"]
}

# Only the trace analysis worker needs the optional Arena dependencies.
target "finance-trace-arena" {
  inherits   = ["_multiarch"]
  context    = "."
  dockerfile = "projects/finance/configs/Dockerfile.trace-arena"
  contexts = {
    trace-worker = "target:finance-trace-gym"
  }
  tags = ["${REGISTRY}/nvflow-finance-trace-arena:${substr(FINANCE_TRACE_GYM_COMMIT, 0, 7)}"]
}
