"""Frozen, pinned encoders: SigLIP2 (retrieval and loss weights, ``siglip``), OpenAI CLIP ViT-B/32
(PCM-Net inputs, ``clip``, ``clip_vision``) and all-MiniLM-L6-v2 (round-trip scores, ``sbert``).

Every encoder writes its rows through ``ChunkedArrayWriter`` (data fsync, then cursor), so an
interrupted encoding resumes after its last committed row. Outputs are cached in
``data/interim/features/<key>/`` (``ready.json`` lists the arrays) where the key is the scientific
identity of a job (model, revision, ordered input digests): ``cache`` holds the job, the cache
lookup and the shared row writer.
"""
