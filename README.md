# Convolutional and recurrent regression

![Ising configurations, the temperatures they were sampled at, seven weeks of sensor traces, and the PM2.5 forecast](gif.gif)

**You pick the architecture from the shape of the data, not from the field it came out
of.** Two PyTorch notebooks that test that, on two subjects deliberately as far apart as
they can be.

| | Notebook | What the signal lives in | Architecture |
|---|---|---|---|
| **01** | [Ising temperatures](notebooks/01_ising_cnn_temperature_regression.ipynb) | the **spatial texture** of magnetic domains, 28×28 | 2-D CNN |
| **02** | [PM2.5 forecasting](notebooks/02_airquality_lstm_forecasting.ipynb) | the **temporal order** of 6 sensors, 36,720 steps | LSTM |

Magnetism and air pollution have nothing to do with each other, and that is the point. If
the rule only held inside physics it would prove nothing. Apply the same reasoning to two
unrelated worlds and it holds in both: a convolution reads texture, a recurrence reads
order.

### Regression, but two different jobs

Both models end in a single neuron trained with MSE, which is what makes them regressions
— the output is a continuous number rather than a label. That is the only thing they
share, and it is the word in the repository name.

The *tasks*, though, are not the same kind of thing at all, and the two words answer
different questions:

| | task — what is being predicted | output — what shape it takes |
|---|---|---|
| **01** | **inference**: read a temperature off a single frozen snapshot, no future involved | regression |
| **02** | **forecasting**: 60 minutes ahead | regression |

Forecasting is not the opposite of regression. It is a task whose answer happens to be a
number, so it is *solved* as a regression. Ask "will it rain tomorrow?" instead and the
same forecast becomes a classification.

Both datasets are available — the Ising one downloads from CERN on first run, the air
quality one ships in this repository. Both notebooks run end to end from a clean checkout.

---

## 01 — Reading temperature off an Ising configuration

A 2-D Ising model is simulated across a range of temperatures and each sampled spin
configuration is stored as a 28×28 lattice. The task is the **inverse problem**: given one
configuration, recover the temperature it was sampled at.

This is a real physics question rather than a synthetic benchmark. Near the critical
temperature the correlation length diverges and configurations develop structure at every
scale; far from it they are either frozen into one domain or uncorrelated noise. So the
temperature is encoded in the *spatial texture* of the magnetic domains — which is exactly
what a convolutional network is built to read, and what no single spin can tell you.

**Setup.** 25,000 configurations split 20,000 / 2,500 / 2,500 into train / validation /
test. `Conv2d` 1→64→128→64 with max-pooling between blocks, then a 1600→128→64→1 MLP head.
MSE loss, Adam at 1e-3, 10 epochs, batch size 100.

**Result.** Validation MSE falls from 0.707 to 0.093 over 10 epochs:

| epoch | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| train loss | 0.707 | 0.347 | 0.307 | 0.264 | 0.249 | 0.214 |
| validation loss | 0.249 | 0.136 | 0.108 | 0.212 | 0.146 | 0.093 |

The validation curve is noisy because it is evaluated on 2,500 samples with no smoothing,
but the trend is clear. The final scatter of predicted against true temperature clusters
around the diagonal, with the spread widening near the critical region — which is the
physically expected failure mode, since configurations at nearby temperatures look most
alike exactly where fluctuations are largest.

**Data.** `ising_conf.dat` (25000 × 784 spins) and `ising_label.dat` (25000 temperatures),
fetched from `giagu.web.cern.ch` by the first cell, ~3 MB. Nothing to set up by hand.

---

## 02 — Forecasting PM2.5 with an LSTM

Six air-quality sensors across Texas — McAllen, Midlothian, Midland, Houston, Austin and
Del Rio — reporting PM2.5 every two minutes from 2021-09-01 to 2021-10-21. 36,720
timesteps.

**The task is set up to be non-trivial on purpose.** Predict the Austin reading 60 minutes
ahead, using the previous 60 minutes from the *other five* sensors only. Austin's own
history is excluded from the inputs, so the model cannot simply extrapolate the series it
is being asked about — it has to pick up something about how pollution moves between
cities.

**Setup.** Single-layer LSTM, 16 hidden units, taking a 30-step window (30 × 2 min = 60
minutes) of 5 features and regressing one scalar from the final hidden state. MSE loss,
Adam at 1e-5, 5 epochs, batch size 5.

The split is **by date, not at random**: everything before 2021-10-10 trains, everything
after tests — a 76.5 / 23.5 split. Random splitting would put test windows between
training windows and leak the answer through temporal autocorrelation, which is the
standard way to accidentally report an excellent forecasting model.

Windowing is handled by a small `Dataset` subclass. Rows earlier than `sequence_length`
are left-padded by repeating the first observation, so no rows are discarded.

**Result.**

| | value |
|---|---|
| Train MSE (normalised), epoch 1 → 5 | 0.942 → 0.446 |
| Test MSE (normalised), epoch 1 → 5 | 0.795 → 0.433 |
| Correlation, predicted vs true | **0.735** |
| True PM2.5, mean / std | 10.64 / 7.29 µg/m³ |
| Predicted PM2.5, mean / std | 10.59 / 4.93 µg/m³ |

Correlation 0.735 with only five epochs at `lr = 1e-5` and 16 hidden units is a reasonable
result for a deliberately small model, and the mean is tracked almost exactly.

The interesting failure is in the second moment: predicted standard deviation is 4.93
against a true 7.29, and the predicted range (4.6 – 23.7) is far narrower than the true one
(-0.6 – 86.1). The model is regressing toward the mean, hedging instead of committing to
the spikes. That is the expected behaviour of an under-trained MSE regressor — MSE rewards
hedging — and it is why correlation alone is a misleading summary here. Longer training,
a higher learning rate or more hidden units would all attack it; so would a loss that
penalises under-dispersion.

---

## Running

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

Both notebooks also open in Colab unchanged. Notebook 01 downloads its data on first run;
notebook 02 uses `data/processed_pm25.csv` if it is there and downloads it if not, so it
works either way.

A GPU helps but is not needed. Notebook 02 takes about 45 s per epoch on a Colab GPU.

## Porting notes

Both notebooks were written and run on Colab in 2022. Getting them to run again, outside
Colab and against a current PyTorch, surfaced the following.

- **`02` did not run at all.** The imports cell read `imporimportt numpy as np`. The
  notebook had not been re-executed since, so the committed outputs predate the typo.
- **The "validation" loop in `02` iterated over `train_dl`.** The reported validation loss
  was a second pass over the training set. It now uses `test_dl`, which is what the
  variable name and the plot legend claimed all along.
- **De-normalisation in `02` used whole-dataset statistics** while normalisation used
  train-only statistics, so predictions came back in slightly wrong units. Both now use
  the train set.
- **`.detach().numpy()` on a CUDA tensor** raises. It is now `.detach().cpu().numpy()`.
- The Google Drive download in `02` was a `wget` cookie-scraping one-liner that breaks
  whenever Google changes its confirmation flow. The CSV is committed instead, with a
  plain `urllib` fallback for Colab.
- Comments and printed labels translated from Italian.

## Known limitations

- Notebook 02 trains for 5 epochs at `lr = 1e-5`, which is not enough to converge — see
  the variance discussion above. It is left as submitted.
- Neither notebook seeds its RNG, so splits and initialisation vary between runs.
- Notebook 01's `random_split` gives a different train/validation/test partition each run,
  so the per-epoch losses will not reproduce exactly.

## Layout

```
notebooks/
  01_ising_cnn_temperature_regression.ipynb
  02_airquality_lstm_forecasting.ipynb
data/
  processed_pm25.csv     6 sensors, 2-minute PM2.5, Sept-Oct 2021 (2 MB)
  README.md
```

## License

MIT — see [LICENSE](LICENSE).
