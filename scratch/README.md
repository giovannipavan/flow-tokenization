# scratch/

Exploratory notebooks written during the project. They are **not part of the
pipeline** in `src/flowtok/`, which produces every result of the final report
(see the main README). Their text and comments are mostly in Italian, the
working language of the team; the code they call is the package in `src/`.

| File | What it contains | Used in the report |
|---|---|---|
| `DataAnalysis.ipynb`, `Preparation.ipynb`, `Questions.ipynb` | Exploratory data analysis: RTT distribution, zero readings, FNAL, address and prefix counts | Section II (Data), Ethical risks |
| `baselineB3.ipynb`, `baselineB3PC2.ipynb` | Preliminary search for the B3 MLP (learning rate, depth, width, vector size), run on two machines | Section III, Table V (appendix) |
| `b3_results*.csv`, `b3_histories*.pkl`, `b3_final_validation.csv` | Saved outputs of the two notebooks above | Section III |
| `notebook_tokenization.ipynb` | Binning of the initial RTT and one token per frequent combination with back-off | Section IV, Table III, Fig. 1c |
| `tokenizer_start_rtt_mlp.ipynb` | B3 with the initial RTT given as a token (bins) instead of a number | Table III |
| `vq_tokenizer.ipynb` | First VQ-VAE tokenizer (task-specific and generic tokens, codebook size) | Table III, Fig. 1c |

The tokenizer notebooks were run on tuning data with an earlier version of the
data preparation (before the fixes for issues #26 and #27), as stated in the
report. Output cells that showed network addresses were cleared.
