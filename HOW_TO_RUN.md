# How to run ProbTalk3D Studio and reproduce our results

Repository: https://github.com/jsdmhash/ProbTalk3D (branch `colab-inference-fixes`)
Showcase page (demo video, results): https://jsdmhash.github.io/ProbTalk3D/

## 1. Get the code
    git clone https://github.com/jsdmhash/ProbTalk3D.git
    cd ProbTalk3D
    git checkout colab-inference-fixes

## 2. Create an environment (Python 3.11+; we used 3.13)
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r ours/space/requirements.txt

## 3. Get the model files (not in the repo for licence reasons)
- ProbTalk3D weights: download from the authors' link in docs/ORIGINAL_README.md and place them in `model_weights/ProbTalk3D/`.
- FLAME: register at https://flame.is.tue.mpg.de, download FLAME 2020 and the landmark embeddings, and place `generic_model.pkl`, `flame_static_embedding.pkl` and `flame_dynamic_embedding.npy` in `deps/flame/model/`.

## 4. Run the web studio (the app shown in our demo)
    python ours/app/app.py
Open http://127.0.0.1:7860. Upload a .wav (or use an example), choose speaker, emotion, intensity and temperature, press Generate. Set takes = 3 to see three different takes side by side.

Command-line client (with the app running):
    python ours/app/client.py --server http://127.0.0.1:7860 --takes 3

## 5. Reproduce our results
- Engine matches the authors' generation.py (max difference 0.000):
      python ours/app/smoke_test.py results/generation/vqvae_pred/stage_2/none/happy_M009_happy_high.npy   (see the file header for the generation.py call that makes this file)
- Ground-truth metrics and temperature matrix (needs MEAD audio + 3DMEAD; see ours/README.md):
      python ours/eval/eval_stream.py folder=model_weights/ProbTalk3D/stage_2 number_of_samples=10 temperature=0.2
      (repeat with temperature=0.05, 0.5, 1.0, and with sample=false for deterministic)
      cd ours/results/matrix && python ../../tools/make_matrix.py
- Survey charts from a Google Form CSV export:
      python ours/survey/analyze_survey.py <responses.csv>
- Saved results are already in `ours/results/` and logs in `ours/logs/`.

## 6. Colab (Milestone 2)
Open `notebooks/ProbTalk.ipynb` in Google Colab (T4 GPU) and run the cells top to bottom.

Overview of all our code: the top-level `README.md`. More detail: `ours/README.md` and the report `docs/final/ProbTalk3D_Report.pdf`.
