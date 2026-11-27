# Data and checkpoints

`portfolio/evidence.zip` supports portable evidence review without external packages. It excludes datasets, weights, and environment state. Live execution also needs upstream model artifacts, the MLflow registry snapshot, and recorded Docker images. Follow `REPRODUCE.md`; the archive is not a serving backup. `step4_config.json` records source paths and artifact digests.
