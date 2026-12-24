# BGT digital twins of real Parkinson's patients

Tunes the basal ganglia-thalamic (BGT) model of `BGT-Model-Optimization` until its **p_beta** matches a
given patient's STN recording, OFF and ON medication, and then lets you stimulate the result in closed loop.

![p_beta match](figures/pbeta_match.png)

## Use it

```bash
pip install -r requirements.txt            # also needs gcc
python3 fit_patient.py --off off.csv --on on.csv --fs 1000 [--dbs-ratio 0.8] --out twin.json   # ~2 min, any amplitude unit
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

### DBS response, calibrated on real patients

![DBS](figures/dbs_response.png)

In 30 hemispheres recorded with and without clinical DBS (zenodo 19371521) p_beta falls by a median of **12 %**. The original model
gives every STN cell the same current, so all lock to the pulses at once and p_beta collapses by 75-85 %. Twins now have a
**coverage** (fraction of STN cells reached, default 0.25) and a **spread** of strength among them (default 0.7).

| p_beta with DBS / without | median | IQR |
|---|---|---|
| Real patients | 0.88 | 0.77-0.98 |
| Twins of the same hemispheres, coverage 0.2-0.3 | 0.86-0.88 | 0.74-1.02 |
| Same twins, original coupling | 0.25 | 0.14-0.33 |

- Coverage chosen on half of the patients gives the group median of the other half within 0.05-0.07.
- **A patient's DBS response cannot be predicted from the OFF recording alone** (no better than guessing the average). Give the tool one
  measured value (`--dbs-ratio`) and it can: error 7.1 % vs 11.6 % for the average, r = 0.80 with fresh seeds
  (`14_check_dbs.py`). The tool's own finer search missed by 0-17 % in five spot checks: some twins respond steeply and differ between
  random network realisations. It prints the ratio re-measured on independent seeds and warns above 10 %.
- `TwinPatient(..., coverage=1, spread=0)` restores the original coupling.

## Limits - read before using the twins

- **Parameters are not identifiable.** Two independent fits of the same patient are as far apart as fits of
  two different patients (mean distance 0.33 in both cases). Do not interpret individual values as physiology.
- **DBS calibration rests on one clinical setting per patient**, whose amplitude in model units is unknown (1000 uA/cm2 at 130 Hz assumed;
  the response is nearly flat above that). The dose curve, `spread`, and the frequency response are model predictions, not validated.
- **One 1 s window is noisier than the DBS effect** (window CV 0.12-0.20 vs a 12 % drop), so controllers need to average over several windows.
- **Observable mismatch.** Patients are recorded in STN; the twin's p_beta is from GPi voltage, as in the original code.
- **Twins are less bursty** than patients (window CV 0.12 vs 0.20).
- **6m9kB5** has tremor harmonics in the beta band; its "beta" is mostly tremor and its fits are the worst.
- The contact pair with the strongest OFF beta peak was used in each hemisphere, chosen on the fitting recording.

## Reproduce

`scripts/01` to `14` in order; `run_rest2.sh` and `run_controls.sh` show the exact control runs. `results/fit_main.pkl` holds the released twins.
