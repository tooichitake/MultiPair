"""The real worker serve loop with ``FakeLLM`` injected (``python -m fakes.vllm_worker``)."""

from caption_curation.vlm import worker
from fakes.llm import FakeLLM

worker.build_llm = lambda kwargs: FakeLLM()
worker.make_sampling_params = dict
worker.gpu_memory_observation = lambda phase: {"phase": phase, "error": "no GPU in tests"}

if __name__ == "__main__":
    worker.main()
