"""Text-to-image generation: pinned recipes (``recipes``), the requests and their identities
(``request``), the slot ledger (``ledger``), JPEG publication (``publish``), the pipeline backends
(``backends``, ``tensorrt``, ``flux2_pipeline``, ``flux2_quantized``) and the resumable batch
runner (``runner``).

Importing this package loads no model and no Torch; ``flux2_quantized`` (which registers custom
operators) is imported only when a quantized FLUX.2 transformer is requested.
"""
