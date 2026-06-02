# Experiment Results Summary

The local deterministic suite is complete for the CIKM short-paper package.

Core result: adaptive hybrid consensus reaches 0.7550 accuracy and 0.0831 false acceptance rate on the main DeCivClaim-450 simulation, improving over human-only, AI-only, evidence-only, and majority-hybrid baselines. Fixed hybrid is close at 0.7534 accuracy and 0.0885 false acceptance rate.

Additional archived checks:

- FEVER held-out: fixed/adaptive hybrid accuracy 0.7846/0.7830 with FAR 0.0754 for both.
- TruthfulQA holdout: fixed hybrid accuracy 0.7679 and FAR 0.0743; adaptive hybrid accuracy 0.7588 and FAR 0.0797.
- Randomized evidence reliability: evidence-only accuracy drops to 0.5918.
- Masked evidence metadata: evidence-only accuracy drops to 0.6413 when source dataset, reliability, and ambiguity are masked to constants.
- Correlated-AI stress: adaptive hybrid accuracy declines to 0.7404 under higher AI error correlation while FAR remains 0.0769.
- Human Validation v2: human majority accuracy 0.9800 on the corrected packet.
- Four-model diagnostic: non-tie majority accuracy 0.9780 with 0.0000 FAR on 91 cases.

These results support the paper's modest conclusion: De-Civ Lite is a reproducible verification-layer design pattern under declared simulation assumptions, not a deployed truth oracle.
