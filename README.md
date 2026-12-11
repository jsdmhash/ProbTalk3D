# ProbTalk3D Studio (Team 10)

**Jyothi Masina and Shruti Deulgaonkar** · ITCS 6166, UNC Charlotte · Fall 2026

ProbTalk3D Studio turns a voice recording into a talking 3D face with the emotion you choose, and gives a slightly different take every time you press Generate. We took the ProbTalk3D model (Wu, Haque and Yumak, ACM SIGGRAPH MIG 2024), got it running on today's software (Milestone 2), and built a full application around it (Milestone 3): an inference engine, our own HD face renderer, a web studio with an API, a Python client, a phone app, a cloud deployment, a streaming ground-truth evaluation, a temperature study and a 25-person user study.

**All code written by our team is in [`ours/`](ours/)** (about 1,850 lines of Python in 20 files), plus our Colab notebook, our patches to the upstream code and the project documents. The rest of the repository is the authors' original code, which our app imports and does not change, apart from three small compatibility patches listed below.

| | Link |
|---|---|
| Showcase page (demo video, HD faces, results) | https://jsdmhash.github.io/ProbTalk3D/ |
| Step-by-step run instructions | [`HOW_TO_RUN.md`](HOW_TO_RUN.md) |
| Final report (challenges and solutions) | [`docs/final/ProbTalk3D_Report.pdf`](docs/final/ProbTalk3D_Report.pdf) |
| Final slides | [`docs/final/ProbTalk3D_Final_Presentation.pptx`](docs/final/ProbTalk3D_Final_Presentation.pptx) |
| Demo video | [`docs/final/demo_recording.mp4`](docs/final/demo_recording.mp4) |
| Milestone 1 and 2 decks and scripts | [`docs/`](docs/) |
| Original paper | https://doi.org/10.1145/3677388.3696320 |
| Authors' original README | [`docs/ORIGINAL_README.md`](docs/ORIGINAL_README.md) |

---

## 1. What we built

```
 voice .wav ──► Engine (ours/app/engine.py) ──► 53 FLAME values per frame ──► Renderer (ours/face_render.py) ──► MP4 with audio
 style: speaker, emotion,      loads the authors' model once,                 NumPy FLAME mesh (ours/flame_np.py),
 intensity, temperature,       <1 s per request on CPU                       eyes, brows, lips, hair, all CPU cores
 number of takes
        ▲                                                                                                       │
        │                       Gradio studio + /generate API (ours/app/app.py)                                  │
        └──── browser · phone (installable web app) · Python client (ours/app/client.py) ◄─────────────────────┘

 Deployment: Hugging Face Space (ours/space/) clones this repo, downloads the weights from a private model repo, serves the studio.
 Evaluation: ours/eval/eval_stream.py (ground truth) → ours/tools/make_matrix.py (temperature matrix)
 Analysis:   ours/make_comparisons.py (emotion grid, heatmaps, takes) · ours/survey/ (user study clips and charts)
```

## 2. Our code, file by file

### Application (Milestone 3)
| File | Lines | What it does |
|---|---:|---|
| [`ours/app/engine.py`](ours/app/engine.py) | 115 | Inference engine. Loads the authors' pretrained model once and answers requests (audio + speaker + emotion + intensity + temperature + takes) without restarting Python. Follows `generation.py` step by step (config merge, checkpoint load, denormalisation) without Hydra's command-line runner, so it can live inside a web server. |
| [`ours/app/app.py`](ours/app/app.py) | 317 | Gradio application: landing page with our logo, three-step studio (voice, style, variation), up to three takes side by side, run statistics, `.npy` download, "How it works" and "About" tabs, and the `/generate` API. Installable on a phone (PWA). |
| [`ours/app/client.py`](ours/app/client.py) | 53 | Command-line client that calls the app (local or the Hugging Face Space) over the network and saves the video and FLAME parameters. |
| [`ours/app/smoke_test.py`](ours/app/smoke_test.py) | 39 | Proves our engine's output is identical to the authors' `generation.py` in deterministic mode (max difference 0.000). |
| [`ours/app/upload_weights.py`](ours/app/upload_weights.py) | 19 | Uploads the weights and FLAME files to a private Hugging Face model repo. |
| [`ours/app/assets/icon.png`](ours/app/assets/icon.png) | – | App icon (drawn by `ours/tools/draw_icon.py`). |

### Renderer (replaces the authors' Blender pipeline)
| File | Lines | What it does |
|---|---:|---|
| [`ours/flame_np.py`](ours/flame_np.py) | 112 | The FLAME head model in pure NumPy (5,023 vertices), so rendering needs no torch, smplx or chumpy. |
| [`ours/face_render.py`](ours/face_render.py) | 337 | HD renderer: eyes with iris and pupil, brows and eyelids placed from FLAME landmarks, coloured lips, dark mouth interior, stylised hair, fixed camera, light or dark background. Draws frames in parallel on all CPU cores (`RENDER_WORKERS`), muxes the audio into H.264, and can render several takes side by side or a single frame. |

### Deployment
| File | Lines | What it does |
|---|---:|---|
| [`ours/space/app.py`](ours/space/app.py) | 30 | Hugging Face Space entry point: clones this repo, downloads weights + FLAME from the private model repo with `HF_TOKEN`, starts `ours/app/app.py`. |
| [`ours/space/Dockerfile`](ours/space/Dockerfile) | 13 | Docker image for the Space (Python 3.13, ffmpeg, git, libsndfile). |
| [`ours/space/requirements.txt`](ours/space/requirements.txt) | 26 | Pinned CPU dependencies (torch 2.11 CPU, transformers 5.20, gradio, …). |
| [`ours/space/deploy_space.py`](ours/space/deploy_space.py) | 15 | Creates and uploads the Space. |

### Evaluation and analysis
| File | Lines | What it does |
|---|---:|---|
| [`ours/eval/eval_stream.py`](ours/eval/eval_stream.py) | 149 | Memory-safe version of the authors' `evaluation.py`: same model calls, seed and metric formulas, but accumulates MVE/LVE as running sums. The original kept every mesh in RAM (tens of GB) and was killed on our 15 GB laptop. Also writes per-sequence CSVs. |
| [`ours/eval/run_eval.py`](ours/eval/run_eval.py) | 16 | Runs the authors' `evaluation.py` unchanged after the Python 3.13 / NumPy 2 shims. |
| [`ours/tools/make_matrix.py`](ours/tools/make_matrix.py) | 50 | Builds the temperature matrix table and the error-vs-diversity chart from the evaluation results. |
| [`ours/make_comparisons.py`](ours/make_comparisons.py) | 400 | Controlled comparisons: emotion grid, intensity row, per-emotion displacement heatmaps (+ CSV), and three stochastic takes. |
| [`ours/tools/get_mead_audio.py`](ours/tools/get_mead_audio.py) | 25 | Downloads only the MEAD audio of the 32 test speakers (skips hundreds of GB of video). |
| [`ours/tools/check_audio_labels.py`](ours/tools/check_audio_labels.py) | 26 | Proves every MEAD audio clip is paired with the right 3DMEAD sequence ("ALL LABELS CORRECT"). |
| [`ours/survey/make_emotion_clips.py`](ours/survey/make_emotion_clips.py) | 22 | Renders the silent emotion clips used in the user study. |
| [`ours/survey/analyze_survey.py`](ours/survey/analyze_survey.py) | 90 | Turns the Google Form CSV export into the survey charts and `survey_summary.json`. |
| [`ours/tools/draw_icon.py`](ours/tools/draw_icon.py) | 36 | Draws the app icon. |
| [`scripts/render_all_emotions.py`](scripts/render_all_emotions.py) | 54 | Renders one clip per emotion (Milestone 2). |

### Milestone 2 (replication)
| File | What it is |
|---|---|
| [`notebooks/ProbTalk.ipynb`](notebooks/ProbTalk.ipynb) | Our Colab notebook (T4 GPU): install, download weights, patch, generate, verify non-determinism and temperature control. |
| [`requirements_colab.txt`](requirements_colab.txt) | Our trimmed dependency list: 38 packages instead of the authors' 182. |
| [`render_preview.py`](render_preview.py) | Our quick matplotlib preview renderer with Python 3.13 / NumPy 2 shims. |

### Outputs and evidence
| Path | What it is |
|---|---|
| [`ours/results/`](ours/results/) | Ground-truth summaries and per-sequence CSVs for every temperature, the temperature matrix, survey results (25 people) and clips, emotion heatmaps, comparison images, demo videos. |
| [`ours/logs/`](ours/logs/) | Logs of every run: setup steps, smoke test, app and client runs, evaluation runs, data preparation. |
| [`docs/report/`](docs/report/) | LaTeX source and figures of our report. |
| Branch [`gh-pages`](https://github.com/jsdmhash/ProbTalk3D/tree/gh-pages) | Source of the showcase page. |

---

## 3. Run it yourself

Full details are in [`HOW_TO_RUN.md`](HOW_TO_RUN.md). In short:

```bash
# 1. Code and environment (Python 3.11+, we used 3.13)
git clone https://github.com/jsdmhash/ProbTalk3D.git
cd ProbTalk3D
python3 -m venv .venv && source .venv/bin/activate
pip install -r ours/space/requirements.txt          # also needs ffmpeg on the system

# 2. Model files (not in the repo for licence reasons)
#    - ProbTalk3D weights from the authors' link (docs/ORIGINAL_README.md) -> model_weights/ProbTalk3D/
#    - FLAME 2020 + landmark embeddings from https://flame.is.tue.mpg.de ->
#      deps/flame/model/generic_model.pkl, flame_static_embedding.pkl, flame_dynamic_embedding.npy

# 3. Start the studio
python ours/app/app.py                               # open http://127.0.0.1:7860

# 4. Call it from code (with the app running)
python ours/app/client.py --server http://127.0.0.1:7860 \
    --wav results/generation/test_audio/happy.wav --emotion happy --intensity high --takes 3
```

Environment variables for the app: `HOST` (default 127.0.0.1), `PORT` (7860), `RENDER_SIZE` (720), `RENDER_WORKERS` (CPU cores used for drawing), `FLAME_MODEL_PATH` (optional).

Render any generated `.npy` to video:
```bash
python ours/face_render.py results/generation/vqvae_pred/stage_2/0.2/<file>.npy out.mp4 \
    --wav results/generation/test_audio/<clip>.wav
```

## 4. Reproduce our results

| Result | Command |
|---|---|
| Engine = authors' `generation.py` (max diff 0.000) | `python ours/app/smoke_test.py results/generation/vqvae_pred/stage_2/none/happy_M009_happy_high.npy` (see the file header for the matching `generation.py` call) |
| M2: non-determinism and temperature control | run [`notebooks/ProbTalk.ipynb`](notebooks/ProbTalk.ipynb) in Colab |
| Ground-truth metrics at T = 0.2 | `python ours/eval/eval_stream.py folder=model_weights/ProbTalk3D/stage_2 number_of_samples=10 temperature=0.2` |
| Other temperatures | same command with `temperature=0.05`, `0.5`, `1.0` |
| Sampling off (deterministic) | same command with `sample=false` |
| Temperature matrix and chart | `cd ours/results/matrix && python ../../tools/make_matrix.py` |
| Emotion grid, heatmaps, three takes | `python ours/make_comparisons.py` |
| Survey charts | `python ours/survey/analyze_survey.py <responses.csv>` (raw responses are not published) |

Ground-truth data: run `python ours/tools/get_mead_audio.py`, follow the authors' 3DMEAD preprocessing (`docs/ORIGINAL_README.md`), then `python ours/tools/check_audio_labels.py`. Our saved outputs are already in `ours/results/` and the run logs in `ours/logs/`.

### Results at a glance

Ground truth (478 3DMEAD test sequences, 57,715 frames, 8 of 32 test speakers, 10 samples each, T = 0.2, paper scaling):

| Metric | Paper | Ours | Diff |
|---|---:|---:|---:|
| MVE ↓ | 0.7243 | 0.7056 | −2.6% |
| LVE ↓ | 0.6040 | 0.6417 | +6.2% |
| MEE ↓ | 0.5549 | 0.5918 | +6.7% |
| CE ↓ | 0.5227 | 0.5688 | +8.8% |
| FDD ↓ | 0.0415 | 0.0537 | +29% |
| Diversity ↑ | 0.3274 | 0.3116 | −4.8% |

Temperature matrix: sampling off gives the lowest error (MVE 0.6955) and zero diversity; T = 0.2 costs about 1.5% error for real variety; T = 1.0 gives 2.5× the variety of 0.2 but 1.8× the deterministic error.

User study (25 people): lip-sync 3.91/5, naturalness 3.50/5, emotion recognised from silent clips 39% (chance 12.5%), 15 of 25 saw sampled takes differ.

Speed: model under 1 s per request on CPU; drawing frames is the slow step (11.3 s for a 5.8 s clip on an 8-thread laptop, 23–28 s on the Space's CPU).

## 5. Deploying to a Hugging Face Space

1. Upload the weights and FLAME files to a private model repo: `python ours/app/upload_weights.py <user>/probtalk3d-weights`
2. Create the Space from `ours/space/`: `python ours/space/deploy_space.py <user>/probtalk3d <user>/probtalk3d-weights`
3. In the Space settings add the secret `HF_TOKEN` (read access to the weights repo) and the variables `WEIGHTS_REPO` and `RENDER_WORKERS`.
4. On start-up the Space clones this repo, downloads the weights and runs `ours/app/app.py`. A `git push` here followed by a Space restart deploys new code.

Note: Docker/Gradio Spaces need a paid Hugging Face plan; the showcase page above is the always-on demo.

## 6. What we changed from upstream

The repository started as a copy of the authors' code ([uuembodiedsocialai/ProbTalk3D](https://github.com/uuembodiedsocialai/ProbTalk3D)). We did not change the network or its maths. Changes to upstream files:

| File | Change | Why |
|---|---|---|
| `framework/model/feature_extractor/hubert.py` | import `HubertModel` from `transformers` (`# PATCH`) | the bundled HuBERT imported a module that no longer exists |
| `framework/model/utils/tools.py` | `torch.load(..., weights_only=False)` (`# PATCH`) | PyTorch ≥ 2.6 changed the default and refused the checkpoint |
| `framework/model/utils/tools.py` | rename weight-norm keys `weight_g/weight_v` → `original0/original1` (`# PATCH`) | parametrised weight norm in current PyTorch uses new names |
| `requirements_colab.txt`, `ours/space/requirements.txt` | new dependency lists for Python 3.13 / torch 2.11 | the original pinned Python 3.9 and 182 packages |
| `.gitignore` | ignore FLAME model files, local data, survey answer key | FLAME is licensed; raw data stays private |
| `README.md` | this file; the authors' README is in `docs/ORIGINAL_README.md` | |

Everything else we wrote is new and lives in `ours/`, `notebooks/`, `scripts/`, `render_preview.py`, `HOW_TO_RUN.md` and `docs/`.

## 7. Challenges and how we solved them

| Challenge | Solution |
|---|---|
| Released code pinned to Python 3.9 and 182 packages; broken HuBERT import; checkpoint refused by PyTorch 2.6+ | 38-package environment and three marked patches; network unchanged |
| Rendering required Blender | Our own NumPy FLAME + multi-core HD renderer (`ours/flame_np.py`, `ours/face_render.py`) |
| Authors' evaluation needed tens of GB of RAM and was killed on a 15 GB laptop | Streaming evaluation with identical formulas (`ours/eval/eval_stream.py`) |
| Getting ground truth without downloading hundreds of GB of MEAD video | Audio-only download + automatic label check (`ours/tools/`) |
| Model reloaded on every run with Hydra's CLI | Engine that loads once and serves requests in under a second (`ours/app/engine.py`) |
| Weights and licensed FLAME files cannot be public | Private Hugging Face model repo + `HF_TOKEN` secret in the Space |
| Slow CPU rendering on the Space | Parallel frame drawing across cores (`RENDER_WORKERS`) |
| Campus network blocked `*.hf.space` | Always-on showcase page on GitHub Pages |

The report ([`docs/final/ProbTalk3D_Report.pdf`](docs/final/ProbTalk3D_Report.pdf)) covers these in detail.

## 8. Credits and licence

- Model, paper and original code: Sichun Wu, Kazi Injamamul Haque and Zerrin Yumak (Utrecht University), released under CC-BY-NC-4.0 ([`LICENSE.txt`](LICENSE.txt)). Our additions follow the same non-commercial licence.
- FLAME is licensed separately and is not included. Register at https://flame.is.tue.mpg.de.
- MEAD / 3DMEAD datasets belong to their authors.
- We used Claude (Anthropic) and the Antigravity coding agent as assistants for planning, code drafting, debugging and writing. We ran every step and checked every number ourselves.
