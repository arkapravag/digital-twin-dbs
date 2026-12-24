# BGT digital twins of real Parkinson's patients

Tunes the basal ganglia-thalamic (BGT) model of `BGT-Model-Optimization` until its **p_beta** matches a
given patient's STN recording, OFF and ON medication, and then lets you stimulate the result in closed loop.

![p_beta match](figures/pbeta_match.png)

## Use it

```bash
pip install -r requirements.txt            # also needs gcc
python3 fit_patient.py --off off.csv --on on.csv --fs 1000 --out twin.json   # ~2 min, any amplitude unit
```
```python
from pdtwin.closedloop import TwinPatient
twin = TwinPatient.from_json("twin.json", seed=1)                  # or .from_fit("results/fit_main.pkl", "iDpl28-L")
obs = twin.step(freq=130, amp=1000, med=0.0)                      # one 1 s control interval
obs["p_beta"], obs["i_rms"], obs["rates_hz"]                      # med: 0 = OFF ... 1 = recorded ON state
```

## Data

OpenNeuro **ds004998** (Rassoulou et al., Sci Data 2024, doi:10.1038/s41597-024-03768-1): externalised STN
electrodes, 20 usable patients / 40 hemispheres, OFF and ON levodopa. `01_fetch_lfp.py` streams the 174 GB
of MEG files and keeps only the resting LFP. Hold/Rest-task rest is used for fitting; the separate Move-task
rest is **held out** (36 OFF and 33 ON recordings).

## Method

1. **Model.** `pdtwin/bgt.c` is a C port of `bgn_init.m`/`bgn_step.m`. Replaying the two MATLAB runs stored in
   the source repositories gives the same p_beta (38336, 62397); see `tests/`.
2. **Same metric on both sides.** p_beta is `calculate_pb_new`: sum of |FFT|, 13-35 Hz, 0.95 s windows.
   The patient LFP is whitened by its own OFF-state 1/f background, which removes electrode gain, and scaled
   by one constant for everybody: *no beta above background* = p_beta of the unmodified model at `pd = 0`
   (107,520). The first 500 ms of each simulation are dropped, because random initial conditions start
   the network synchronised and inflate p_beta.
3. **Tuned per hemisphere (12):** three applied currents, five synaptic conductances, two STN burst currents,
   and an added fluctuating input to STN (size, shared fraction). The last two are an extension.
4. **`med` in [0, 1] (3 more):** reduces the model's own `pd` (moving its three currents), STN-GPe coupling,
   and the fluctuating input. OFF and ON are fitted jointly. Negative effects are allowed because some
   patients have more beta ON.
5. **Fitting.** 9,216 simulations train a neural emulator; gradients through it propose parameters, every
   proposal is run in the real model, and the emulator is retrained on the results. Loss: p_beta, spectral
   shape, window-to-window variability, plausible firing rates.

## Results

p_beta error = |log ratio|, median over hemispheres, simulated with seeds not used for selection.

| Test | OFF | ON |
|---|---|---|
| Recording used for fitting (40 hemispheres) | 3.2 % | 4.8 % |
| **Same patients, second recording never seen** | **5.7 %** | **5.4 %** |
| - for scale: patient's own two recordings differ by | 5.8 % | 3.3 % |
| - for scale: predicting the cohort mean | 23.4 % | 14.1 % |
| **New cohort, other centre, frozen tool** (13 patients, zenodo 10078352; error on the fitted recording) | **2.5 %** | **3.4 %** |

Re-running the validation with a different random stream moved these medians by up to 2 points.

| Variant (error on unseen recording) | OFF | ON | spectrum corr. |
|---|---|---|---|
| Emulator-guided (released) | 5.7 % | 5.4 % | 0.80 |
| Released twins polished with CMA-ES on the simulator | 6.1 % | 5.4 % | 0.76 |
| CMA-ES on the simulator from scratch, first 20 hemispheres only | 11.0 % | 9.2 % | 0.28 |
| Original noise-free network | 6.4 % | 4.4 % | 0.69 |
| No `med` effect (ON = OFF parameters) | 9.5 % | 10.6 % | 0.73 |

On the same 20 hemispheres the emulator route beat direct search in 19 (720 simulations per hemisphere for direct
search; about 70 plus a shared bank of 9,216 for the emulator).

![spectra](figures/spectra.png)

### DBS: not realistic yet

![DBS](figures/dbs_response.png)

In 30 hemispheres recorded with and without clinical DBS (zenodo 19371521) p_beta falls by a median of **12 %** (IQR 2-23 %).
At 130 Hz and 1000 uA/cm2 the twins fall by about **85 %** (GPi). Independent fits of the same patient also disagree on the DBS
effect (correlation near 0), so the size of the response is not patient-specific.

## Limits - read before using the twins

- **Parameters are not identifiable.** Two independent fits of the same patient are as far apart as fits of
  two different patients (mean distance 0.33 in both cases). Do not interpret individual values as physiology.
- **DBS response is far stronger than in patients and not patient-specific** (above). It is also a switch: p_beta *rises*
  near 300 uA/cm2 and collapses at 500, when STN locks to the pulses. A controller trained here can exploit that. Calibrate the
  stimulation coupling before drawing closed-loop conclusions.
- **Observable mismatch.** Patients are recorded in STN; the twin's p_beta is from GPi voltage, as in the original code.
- **Twins are less bursty** than patients (window CV 0.12 vs 0.20).
- **6m9kB5** has tremor harmonics in the beta band; its "beta" is mostly tremor and its fits are the worst.
- The contact pair with the strongest OFF beta peak was used in each hemisphere, chosen on the fitting recording.

## Reproduce

`scripts/01` to `11` in order; `run_rest2.sh` and `run_controls.sh` show the exact control runs. `results/fit_main.pkl` holds the released twins.
