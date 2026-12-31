variable "REGISTRY" {
}

variable "NVFLOW_TAG" {
  default = "v1.2.0"
}

variable "VLLM_0320_COMMIT" {
  default = "5df63a7203cdb9328d824a27b682e77c7b9928be"
}

# NeMo-RL and NeMo-Gym publish no images for these main commits, so
# nemo-rl-base and nemo-gym-base build them from GitHub with each project's
# own Dockerfile.
variable "NEMO_RL_COMMIT" {
  default = "e96fe9e4eac6f58497b75c3657aa35cbe64c9cbb"
}

variable "NEMO_GYM_COMMIT" {
  default = "0696332a70bef6c33c8d99777fb04706b9b0cdf6"
}

variable "PYTHON_VERSION" {
  default = "3.13.14"
}

variable "RAY_VERSION" {
  default = "2.58.0"
}

variable "CUPY_VERSION" {
  default = "14.0.1"
}

group "v1_2" {
  targets = ["nemo-skills", "nemo-rl", "nemo-gym", "sglang-0-5-17", "vllm-0-32-0", "nvflow-worker", "nvflow-client"]
}

group "workers" {
  targets = ["nemo-skills", "nemo-rl", "nemo-gym", "sglang-0-5-17", "vllm-0-32-0", "nvflow-worker"]
}

group "vllm" {
  targets = ["vllm-0-32-0"]
}

target "_multiarch" {
  platforms = ["linux/amd64", "linux/arm64"]
}

target "nemo-skills" {
  inherits   = ["_multiarch"]
  context    = "."
  dockerfile = "dockerfiles/Dockerfile.nemo-skills"
  tags       = ["${REGISTRY}/nvflow-nemo-skills:v1.2.0"]
  no-cache   = true
}

# The vLLM target installs vLLM's CUDA 13 wheel for the pinned commit; the
# SHA-256 values are for https://wheels.vllm.ai/<commit>/vllm-<version>-cp38-abi3-manylinux_2_28_<arch>.whl.
target "vllm-0-32-0" {
  inherits   = ["_multiarch"]
  context    = "."
  dockerfile = "dockerfiles/Dockerfile.vllm"
  args = {
    VLLM_VERSION            = "0.32.0"
    VLLM_COMMIT             = VLLM_0320_COMMIT
    VLLM_WHEEL_SHA256_AMD64 = "5e2ecdc5b0baf72921c288486417ca82778456a448e4fe60b62ee43c0dfc8611"
    VLLM_WHEEL_SHA256_ARM64 = "d0620dbdf99528bcfebe551a8906347a229921fb1602f887bd1286a920da2d44"
    FLASHINFER_VERSION      = "0.7.0.post1"
    PYTHON_VERSION          = PYTHON_VERSION
    RAY_VERSION             = RAY_VERSION
    CUPY_VERSION            = CUPY_VERSION
  }
  tags = ["${REGISTRY}/nvflow-vllm:v0.32.0"]
}

target "sglang-0-5-17" {
  inherits   = ["_multiarch"]
  context    = "."
  dockerfile = "dockerfiles/Dockerfile.sglang"
  args = {
    SGLANG_VERSION = "0.5.17"
    PYTHON_VERSION = PYTHON_VERSION
    RAY_VERSION    = RAY_VERSION
  }
  tags = ["${REGISTRY}/nvflow-sglang:v0.5.17-ray2.58.0"]
}

# NeMo-Gym's release image at NEMO_GYM_COMMIT, as NeMo-Gym's docker/Dockerfile
# builds it.
target "nemo-gym-base" {
  inherits   = ["_multiarch"]
  context    = "https://github.com/NVIDIA-NeMo/Gym.git#${NEMO_GYM_COMMIT}"
  dockerfile = "docker/Dockerfile"
  target     = "release"
  args = {
    GYM_GIT_REF     = NEMO_GYM_COMMIT
    NEMO_GYM_COMMIT = NEMO_GYM_COMMIT
  }
}

# NeMo-RL's release image at NEMO_RL_COMMIT, as NeMo-RL's docker/Dockerfile
# builds it.
target "nemo-rl-base" {
  inherits   = ["_multiarch"]
  context    = "https://github.com/NVIDIA-NeMo/RL.git#${NEMO_RL_COMMIT}"
  dockerfile = "docker/Dockerfile"
  target     = "release"
  args = {
    NRL_GIT_REF = NEMO_RL_COMMIT
  }
}

# NeMo-Gym at NEMO_GYM_COMMIT with the Gym component environments NVFlow's
# workflows use built in, so Gym jobs install nothing at runtime.
target "nemo-gym" {
  inherits   = ["_multiarch"]
  context    = "."
  dockerfile = "dockerfiles/Dockerfile.nemo-gym"
  contexts = {
    nemo-gym-base = "target:nemo-gym-base"
  }
  args = {
    NEMO_GYM_COMMIT = NEMO_GYM_COMMIT
  }
  tags = ["${REGISTRY}/nvflow-nemo-gym:${substr(NEMO_GYM_COMMIT, 0, 7)}"]
}

# NeMo-RL at NEMO_RL_COMMIT, running the NeMo-Gym the nemo-gym image builds,
# with the Gym component environments NVFlow's GRPO workflows train with built
# in, so training installs nothing at runtime.
target "nemo-rl" {
  inherits   = ["_multiarch"]
  context    = "."
  dockerfile = "dockerfiles/Dockerfile.nemo-rl"
  contexts = {
    nemo-rl-base = "target:nemo-rl-base"
  }
  args = {
    NEMO_RL_COMMIT  = NEMO_RL_COMMIT
    NEMO_GYM_COMMIT = NEMO_GYM_COMMIT
  }
  tags = ["${REGISTRY}/nvflow-nemo-rl:${substr(NEMO_RL_COMMIT, 0, 7)}"]
}

target "nvflow-client" {
  inherits   = ["_multiarch"]
  context    = "."
  dockerfile = "dockerfiles/Dockerfile.nvflow"
  tags       = ["${REGISTRY}/nvflow-client:${NVFLOW_TAG}"]
}

target "nvflow-worker" {
  inherits   = ["_multiarch"]
  context    = "."
  dockerfile = "dockerfiles/Dockerfile.nvflow"
  target     = "nvflow-worker"
  tags       = ["${REGISTRY}/nvflow-worker:${NVFLOW_TAG}"]
}
