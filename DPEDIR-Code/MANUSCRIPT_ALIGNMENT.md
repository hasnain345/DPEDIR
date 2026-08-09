# Manuscript-to-Code Alignment

This file maps the main DPEDIR manuscript components to implementation files.

| Manuscript element | Implementation |
|---|---|
| Randomized JPEG-domain encryption | `Encryption_algorithm/jpeg_domain.py` |
| Standard/Alternative/Held-out Huffman profiles | `Encryption_algorithm/entropy_profiles.py` |
| VLI code-length tokens | `Feature_extraction/local_length_sequency.py` |
| Three-component TZCPB | `Feature_extraction/zero_count_extractor.py` |
| 522-D Huffman-frequency descriptor | `Feature_extraction/global_huffman_code_frequency.py` |
| Complete descriptor assembly | `Feature_extraction/All_feature.py` |
| Global L2 clipping and Gaussian perturbation | `Privacy/dp_mechanism.py` |
| Distinct-release privacy ledger | `Privacy/accountant.py` |
| Canon(Q) and session-keyed HMAC cache | `Privacy/query_cache.py` |
| 256-D, 6-layer, 8-head ViT default | `Retrieval_model/backbone.py`, `config/default.yaml` |
| Supervised + contrastive objective | `Retrieval_model/train.py`, `Retrieval_model/losses.py` |
| Fixed two-view training | `Retrieval_model/dataset.py` |
| Single-view inference | `Retrieval_model/dataset.py`, `Retrieval_model/evaluate.py` |
| Database enrollment / index construction | `scripts/enroll_database.py` |
| Protected query processing / exact reuse | `scripts/protected_query.py` |
| Key-drift evaluation | `Experiments/key_drift.py` |
| Privacy sweep | `Experiments/privacy_sweep.py` |
| MIA utilities | `Experiments/mia.py` |
| Visual-security metrics | `Experiments/visual_security.py` |
| Scalability | `Experiments/scalability.py` |
