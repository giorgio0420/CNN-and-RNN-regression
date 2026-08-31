# Data

## `processed_pm25.csv` — committed here

PM2.5 concentration in µg/m³ from six Texas air-quality sensors, sampled every two
minutes from 2021-09-01 00:00 UTC to 2021-10-21 23:58 UTC. 36,720 rows, 2 MB.

```
created_at,McAllen,Midlothian,Midland,Houston,Austin,Del Rio
2021-09-01 00:00:00+00:00,23.39,4.79,7.57,7.6,8.32,5.37
```

`created_at` is a timezone-aware UTC timestamp and is used as the dataframe index, which
is what makes the date-based train/test split possible.

Notebook 02 reads `../data/processed_pm25.csv`. On Colab, where only the notebook is
uploaded, it falls back to downloading the same file and continues.

## Ising configurations — downloaded on first run

Notebook 01 fetches two files from `https://giagu.web.cern.ch/giagu/CERN/`, about 3 MB
compressed:

| File | Contents |
|---|---|
| `ising_conf.dat` | 25,000 × 784 spin values, reshaped to 25,000 × 28 × 28 |
| `ising_label.dat` | 25,000 temperatures, one per configuration |

They are not committed here — they decompress to a much larger plain-text form, and the
source is stable. The download cell skips the fetch if the files are already present, so
re-running is cheap. Both are git-ignored.
