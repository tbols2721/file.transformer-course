# Serving experiment profile

Question: What complete deployment meets the workload's quality and latency requirements?

- Host/date/surface: example-gpu-host, Linux aarch64; record restricted executor versus host access.
- Physical memory: Linux reports 121 GiB; unified CPU/GPU pool.
- GPU/driver: GB10 / 595.91.07, verified 2026-10-06.
- Weight repository/revision: fill exact ID and immutable revision.
- Image/source/patch: pin digest or commit; preserve baseline.
- API model alias, origin and wire protocol: record all three.
- Context / active sequences / scheduled tokens: explicit values.
- Weight, activation and state precision: separate fields.
- Speculation and depth: explicit, including disabled baseline.
- Cache condition: cold/warm compilation; fresh/reused prompt prefixes.
- Input set: benchmark's three saved prompts; record any changes.
- Output budget: 256 for large-model matched runs; 32 for the small demonstration.
- Sampler: engine modes reproduce seed 1234, greedy, thinking off and explicit source controls.
- Metric: completion_tokens / full HTTP request seconds; median first nonempty content.
- Success: [DONE], finish reason, content and usage; fixed budget where requested.
- GPU ownership: flock .gpu.lock across complete lifecycle; timeout <=600 seconds.
- Exposure: host loopback only. vLLM utilization <=0.5.
- Stop condition: eight-minute load cutoff or session deadline; cleanup on all exits.
- Cleanup evidence: docker ps -a, user-unit inventory, NVIDIA compute processes, free -g.
- Quality evidence: separate task-level eval; speed alone does not rank quality.
- Raw evidence path: runs/56/; personal portfolio: work/chapters/ch56/.

Done when a reader can reconstruct the measurement boundary, identify all artifacts,
and locate both the successful responses and the failed cases without a conversation.
