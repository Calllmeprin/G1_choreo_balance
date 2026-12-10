# env_lock notes (2026-12-10)
- gvhmr: ultralytics 8.2.42 -> 8.4.231 (torch 2.7.1+cu128, numpy 1.23.5 pinned via constraints), + yacs 0.1.8.
  Rollback: uv pip install --python ~/src/GVHMR/.venv/bin/python -r gvhmr_requirements_before_ultralytics.txt
- GVHMR final side-by-side merge needs system ffmpeg (sudo apt install ffmpeg); outputs before that step are written.
- GMR gvhmr_to_robot needs SMPLX_*.npz (not only .pkl) in assets/body_models/smplx.
