# Image steganography & steganalysis: RNN track

Part of a two-person DL + CV project. This repository holds **Kaoutar's half** (RNN track):
the shared dataset builder, splits and metrics, statistical CV analysis (pair histograms,
chi-square attack, block heatmaps), block features, LSTM / GRU detectors with an MLP
control, the block-order experiment, and the robustness study. The CNN track (residuals,
classical residual detector, CNN A0-A2, localization) lives in Aya's repository.

**Live demos:** [RNN track](https://appapppy-fzye79rncrk8qugws945nx.streamlit.app) · [CNN track](https://stego-cnn.streamlit.app)  
**Train on Colab:** [notebooks/train_colab.ipynb](https://colab.research.google.com/github/K40ut4r/stego-rnn/blob/main/notebooks/train_colab.ipynb)

| Research question | Answered here by |
|---|---|
| Q1. Detection at 100 / 50 / 10 % payload | `src/cv/chisquare.py`, `src/train_rnn.py` |
| Where is the hidden data? | `src/cv/sample_pairs.py` (sliding window) |
| Q3. Does block order matter to an LSTM/GRU? | ordered vs `shuffle_order: true` vs MLP control |
| **The duel:** can a hider use what the detector looks for? | `src/adaptive.py`, `src/duel.py`, [PREDICTIONS.md](PREDICTIONS.md) |
| Q4. Do deep models beat classical steganalysis? | chi-square vs LSTM/GRU here; the stronger classical baseline (residuals + logistic regression) is in Aya's repository |
| Q5. Noise, blur, resize, JPEG | `src/robustness.py` (detection AUC and decoding success, separately) |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Pipeline without BOSSbase (synthetic images, CPU, a couple of minutes):

```bash
python -m src.build_dataset --config configs/smoke.yaml --synthetic 40
python -m src.train_rnn --config configs/rnn_smoke.yaml --test
python -m src.robustness --config configs/robustness_smoke.yaml
```

Real run (BOSSbase 1.01 PGMs in `data/raw/`; check its terms of use first):

```bash
python -m src.build_dataset    --config configs/dataset.yaml
python -m src.cv.chisquare     --config configs/chisquare.yaml
python -m src.cv.sample_pairs  --config configs/sample_pairs.yaml     # then sample_pairs_duel
python -m src.cv.block_features --splits data/splits.csv --out data/features.npz
python -m src.train_rnn --config configs/rnn_lstm.yaml --test        # rnn_gru, rnn_mlp
python -m src.train_rnn --config configs/rnn_lstm_shuffled.yaml --test
python -m src.train_rnn --config configs/rnn_lstm_sequential.yaml --test
python -m src.train_rnn --config configs/rnn_lstm_sequential_shuffled.yaml --test
python -m src.analysis compare --a results/rnn_lstm_sequential_s0 --b results/rnn_lstm_sequential_shuffled_s0
python -m src.adaptive                                              # texture-adaptive twins
python -m src.duel --config configs/duel.yaml
python -m src.robustness --config configs/robustness.yaml
python -m src.robustness --config configs/robustness.yaml --rnn results/rnn_lstm_s0/model_p100.pt
python -m src.analysis figures --splits data/splits.csv
python -m src.analysis table --runs results/*_s* --out results/main_table.csv
python -m src.analysis order --runs results/rnn_lstm_s[0-9]* results/rnn_lstm_shuffled_s* results/rnn_mlp_s*
streamlit run app/streamlit_app.py
```

## Architecture

```
src/
  stego.py          shared: LSB replacement encode/decode (frozen spec)          [Aya]
  filters.py        shared: KV + SRM high-pass bank                              [Aya]
  build_dataset.py  shared: crop, PNG, split by source, stego at 10/50/100 %     [Kaoutar]
  metrics.py        shared: AUC, TPR@5%FPR, threshold on val; pixel F1/MCC/IoU   [Kaoutar]
  utils.py          shared: config, seeds, run folders, checks against mixed runs
  demo.py           shared: random-data examples for the demo
  adaptive.py       shared: texture-adaptive placement (extension, same bit format)
  duel.py           chi-square hunter against adaptive hiding
  cv/chisquare.py   pairs-of-values chi-square, block heatmap, Westfeld cumulative curve
  cv/sample_pairs.py  shared: Sample Pairs Analysis and its map of the hidden data  [Kaoutar]
  cv/stat_figures.py  figures for the vision report
  cv/block_features.py  9 features per 16x16 block -> (256, 9) sequence; train-only normaliser
  models/rnn.py     bidirectional LSTM / GRU (mean over 256 steps), MeanMLP control
  train_rnn.py      curriculum, early stopping on val AUC, shuffled-order mode, error logs
  robustness.py     noise, salt-and-pepper, median/Gaussian blur, resize, JPEG
  analysis.py       heatmaps, feature distributions, tables, order and robustness summaries
app/                  demo site: examples, maps, hide, reveal, analyze, live explainer, short report
  i18n.py             French and English texts of the site
  results.json        the numbers shown on the site (a test compares them with this README)
models/               checkpoint used by the demo and its facts (card.json)
```

The files marked *shared* are identical in both repositories so each runs on its own.

### Block features (one row per 16×16 block, raster order)
LSB ones fraction · LSB horizontal flips · LSB vertical flips · mean |neighbour diff| ·
variance · entropy · chi-square statistic / dof · mean |KV residual| · KV residual std.

### Design choices
* The RNNs average outputs over all 256 steps; the MLP averages the features over the same
  steps. If the MLP matches the RNN, sequence modelling adds nothing. If the RNN wins, that does
  not prove that order helps: only the shuffled runs test order.
* Shuffled order gives every sequence its own random block order, in train, validation and test. Training
  draws new orders at every epoch; validation and test keep fixed ones.
* Sequential placement is reported separately. A high AUC there does not prove that the RNN
  uses block order, so the same task is repeated with shuffled blocks (`PREDICTIONS.md`, P6, P7).
* Robustness: transformations hit cover and stego alike, no retraining; detection AUC and
  decoding success are separate columns. The LSTM trained at 100 % scores every payload there,
  so its rows at 50 % and 10 % differ from the main table.

## Tradeoffs and limitations
* The RNN sees hand-made features; Aya's CNN sees pixels. The comparison is between two
  *pipelines*.
* The chi-square attack is strong at 100 % and weak on small payloads. The whole-image score
  ignores position, so sequential placement does not make it stronger. Its p-value is a
  suspicion score, not the probability of a message. Very noisy clean regions can also score near 1 (see `clean_scores.csv`).
* LSB replacement only. LSB matching (±1) defeats the pairs-of-values test by design; it is
  listed as an extension.
* The data are the first 2,000 BOSSbase files in name order, not a random sample, and
  neighbouring files can fall in train and test. We did not check for similar shots.
* The test images were already scored by short check runs. No design choice may be made from
  those scores.
* Sample Pairs Analysis beats all our trained detectors. It is made for LSB replacement and is not
  reliable on very textured photos. RS analysis, from the same family, was not tested.
* Synthetic images in CI only check that the code runs end to end.

## Results

Test AUC on 300 BOSSbase images and their stego versions, random placement.

| Model | 100 % | 50 % | 10 % | Status |
|---|---|---|---|---|
| **Sample Pairs Analysis (2003), no training** | **1.000** | **1.000** | **0.953** | no training |
| Chi-square, whole image | 0.995 | 0.776 | 0.548 | no training |
| MLP on block features | 0.955 | 0.746 | 0.540 | **preliminary** |
| LSTM | 0.980 | 0.798 | 0.567 | **preliminary** |
| GRU | 0.995 | 0.873 | 0.587 | **preliminary** |

*Preliminary* = one seed, few epochs. The full runs (3 seeds, mean ± std) will replace these rows.
In Aya's repository, residual histograms with logistic regression reach 0.788 at 10 %, above
every *trained* model here.

**The strongest detector is not one of our networks.** Sample Pairs Analysis (Dumitrescu et al., 2003)
is a formula made for LSB replacement. It needs no training and reaches 0.953 [0.935, 0.971] at 10 %,
far above everything we trained (best: 0.788). We added it after the other results, when a review
asked for it. When the hiding rule is known, the right statistic beats learning here. It says nothing
about other rules, such as LSB matching, that this formula was not made for.

### Finding where the data is

Test photos with random bits in one rectangle (a quarter of the photos stay clean). Threshold and
window were chosen on validation.

| Method | Pixel F1 | MCC | Clean pixels wrongly marked | Status |
|---|---|---|---|---|
| Sample Pairs Analysis in a sliding window (ours) | **0.833** | 0.793 | 1.6 % | no training |
| FalsUNetLite (Aya's track) | 0.604 | 0.504 | 16.4 % | **preliminary**, 3 epochs |
| DilatedLocalizer (Aya's track) | 0.494 | 0.360 | 27.5 % | **preliminary**, 3 epochs |

Marking every pixel would give an F1 of about 0.32.

**Shuffle test (preliminary, one seed), LSTM on sequential messages.** Shuffling the blocks lowers
the AUC at 10 % from 0.917 to 0.562. This suggests that the LSTM uses block order or position; seeds
1 and 2 must confirm it.

### The duel, chi-square hunter at 10 % payload

| Round | Test AUC |
|---|---|
| 1. Random hiding, whole image | 0.547 |
| 2. Hiding in texture, whole image | 0.522 |
| 4. Hiding in texture, most textured quarter only | 0.707 |
| Control: round 4 hunter on random hiding | 0.548 |

P4 and P5 are confirmed (intervals in [PREDICTIONS.md](PREDICTIONS.md)). Hiding in texture lowers an
AUC that was already near chance, but it packs the changes together: a hunter that knows where to
look gains +0.159 [+0.138, +0.181] over the same hunter on random hiding.

### The duel again, with Sample Pairs Analysis (exploratory, run after the predictions)

| Hunter at 10 % payload | Random hiding | Hiding in texture |
|---|---|---|
| Whole image | 0.953 | 0.815 |
| Textured quarter only | 0.658 | 0.910 |

The story survives a much stronger hunter: texture hides the message (-0.138 [-0.156, -0.117]), and
knowing the map recovers most of the loss. Best against best, texture is still a little safer:
-0.044 [-0.069, -0.018].

## Deploying the demo
Live at https://appapppy-fzye79rncrk8qugws945nx.streamlit.app (French first, `?lang=en` for English). Streamlit Community Cloud (free): new app → this repository → `app/streamlit_app.py`.
The score comes from `models/rnn.pt`, a **preliminary** GRU described in `models/card.json`; set
`STEGO_RNN_CKPT` to try another checkpoint. The three photos in `app/examples/` are CC0 crops from
scikit-image, not BOSSbase images.

## Credits
* Westfeld & Pfitzmann (1999), *Attacks on Steganographic Systems* (chi-square attack).
* Dumitrescu, Wu & Wang (2003), *Detection of LSB steganography via sample pair analysis*.
* Fridrich, Goljan & Du (2001, RS analysis); Fridrich & Kodovsky (2012, SRM).
* El Biach, Iala, Laanaya, Minaoui (2021), https://doi.org/10.1007/s11042-020-10158-3
  (metrics and the localization comparison used in Aya's track).
* Dataset: BOSSbase 1.01 (not redistributed here).
