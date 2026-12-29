# BGT digital twins of real Parkinson's patients

Give it a patient's STN recordings, one per condition (rest, movement, ON medication, DBS...). It returns **one brain**, a tuned version of the
basal ganglia-thalamic (BGT) model of `BGT-Model-Optimization`, whose **p_beta** follows that patient in every condition, drifts over time
as the patient's did, and responds to DBS, so it can be used in closed loop.

![twins vs patients](figures/brains.png)

## Use it

```bash
pip install -r requirements.txt            # also needs gcc
python3 make_twin.py --id P01 --fs 1000 --rec off_rest=off.csv --rec on_rest=on.csv --rec off_walk=walk.csv \
                     --dbs off_rest=off_stim.csv --out P01.json                                   # 10-15 min on 4 cores
python3 simulate_twin.py P01.json "60:off_rest, 60:off_rest@130/1000, 60:0.5*on_rest, 60:on_rest+off_walk" --out run1
```
One bipolar channel per file (.csv/.txt/.npy, >= 55 s, any unit, same contacts throughout); the first `--rec` is the reference. The last 30 % of each
recording is held out and the tool prints twin vs patient on it. `--dbs` is optional but matters: without it the twin gets the average patient's DBS response.

```python
from pdtwin.brain import Brain
b = Brain.load("P01.json"); s = b.session(seed=1)
o = s.step(1000, mode="off_rest", freq=130, amp=1000)              # 1 s; state carries over, change anything at each step
o["p_beta"], o["i_rms"], o["rates_hz"]                             # b.lfp(o["vgi"]) = 13-35 Hz signal in the patient's units (use longer pieces)
s.step(1000, mode={"on_rest": .5})                                 # half-way to ON;  {"on_rest": 1, "off_walk": 1} adds two shifts
```

**Testing a controller?** Add `--ensemble 8`. Many different brains fit one patient equally well, so this also writes 8 different twins that all fit
(`P01_e1.json`...). A result that holds on only one of them is a result about that twin, not about the patient.

**Looking for a good DBS setting?** `find_setting.py` starts from what worked in the other patients' twins and picks each next trial from what it has learned so far.
On twins, 200 one-second trials matched the 1358-trial controller (see "A short search").
```bash
python3 find_setting.py --twin P01.json --trials 200 --out search.csv                 # whole search on a twin, under 1 min
python3 find_setting.py --log trials.csv --baseline 1.03 --max-amp 1000               # from readings (freq,amp,p_beta): best so far and what to try next
```
`--exclude PD1-L` leaves a patient out of the starting belief (do this when testing on that patient's twins). `--max-amp` and `--freqs` limit what it may suggest. The noise of one
trial is learned from repeated trials. On a twin the final choice is then measured in separate 20 s runs; trust that gain, not the search's own estimate, which can be much too high. **Research only:** amplitudes are the model's uA/cm2 with no validated conversion to mA or V, and the
starting belief is simulated (`pdtwin/dbs_prior.json`, written by `scripts/58_make_prior.py`). It has never been tested on a patient.

## How a twin is built

- **The brain:** 12 circuit parameters, fixed random wiring, and a fixed electrode (which STN cells DBS reaches, and how many). Never changes between modes.
- **A mode** is a small, penalised shift of the 12 parameters. Shifts scale and add. A mode the shared brain misses by more than 15 % gets its own file, `<out>_<mode>.json`.
- **Time:** a slow state with the amplitude and persistence measured in the patient moves the circuit along its "beta axis".
  `simulate(..., p_beta_course=(t, p_beta))` replays a recorded course instead.
- **Fluctuation:** a second, fast state (`jitter`) adds what the circuit's own noise lacks. Both strengths are set per mode so that 1 s p_beta varies as in the
  recording (`fit_fluctuations`), and the small rise in mean p_beta that they cause is taken out.
- **Beta bursts:** a short rhythmic input to STN at the patient's beta peak, switched on in bursts whose strength, length and spacing are fitted to the
  recording's own bursts (`fit_bursts`; needs 1.5 min of signal in the fitted part, shorter modes get the bursts of the first recording that is long enough).
  Mean p_beta is kept. `--no-bursts` skips it, `Brain(d, bursts=False)` leaves it out of a run. Twins made earlier have none and run exactly as before.
- **DBS:** the measured drop in p_beta helps pick the circuit; the measured change of the whole beta spectrum then sets the electrode. Last, the response to other
  settings is set from published recordings and the coverage matched again (`fit_response`). The effect outlasts the stimulation by some seconds, as published.

## Results on data the twins never saw

Median |log error| of p_beta. 20 patients (ds004998), fitted on the first half of five recordings.

| Condition | Twin | Patient's own fitted recording |
|---|---|---|
| Rest / hold / move, OFF | 4.4 / 6.4 / 5.3 % | 3.0 / 4.7 / 4.3 % |
| Rest / hold, ON | 3.8 / 6.1 % | 2.3 / 2.7 % |
| Separate later rest, OFF / ON | 11.3 / 6.0 % | 8.8 / 5.2 % |
| Moving ON, **never fitted**, made by adding two shifts | 6.8 % | 11.6 % if movement is ignored |

Changes from OFF rest correlate r = 0.84 with the patient's. Spectrum shape r = 0.74-0.82 (patient's own halves 0.96-0.97, another patient about 0).
Replaying a time course: r = 0.85 (5 s smoothing). Holding is so close to rest that assuming OFF rest (4.3 %) beats the fitted mode.

**Fluctuation**, 20 patients, 94 patient-conditions, set on the fitted half and compared with the unseen half (`scripts/38_fluctuations.py`; the table above
was made before this step):

| | Before | With `fit_fluctuations` | Patient's own fitted half |
|---|---|---|---|
| SD of log p_beta, 1 s windows (patients 0.182) | 0.151, error 21 % | 0.167, error 11 % | 0.171, error 11 % |
| Same after 5 s smoothing (patients 0.090) | 0.069, error 28 % | 0.073, error 22 % | 0.092, error 19 % |
| Mean p_beta, bias / median error | +4.6 / 5.2 % | +1.6 / 4.1 % | +0.7 / 3.3 % |

The 1 s gain is clear (mean log error -0.10, 95 % CI -0.14 to -0.06); those in slow swings (-0.034, CI -0.070 to +0.001) and mean p_beta (-0.008,
CI -0.020 to +0.003) are not certain. Spectrum shape is unchanged.

*Correction and new rule* (`scripts/59_slow_swings.py`). The table above used the same few noise seeds for every twin, and those happen to swing about 20 % less than normal, so
it made the twins look too steady. With separate seeds per twin, on the twins with bursts, against the unseen half (size relative to the patient, 95 % CI over patients):

| | Old rule | New rule | Patient's own fitted half |
|---|---|---|---|
| 1 s SD | x0.92 (0.86 to 0.97) | x0.96 (0.90 to 1.02) | x0.94 |
| After 5 s smoothing | x0.84 (0.77 to 0.90) | x0.94 (0.85 to 1.03) | x0.95 |
| After 10 s smoothing | x0.81 (0.75 to 0.87) | x0.93 (0.84 to 1.01) | x0.94 |
| Autocorrelation after 1 / 2 / 3 s (patients 0.34 / 0.16 / 0.09) | 0.20 / 0.09 / 0.03 | 0.28 / 0.16 / 0.06 | 0.32 / 0.18 / 0.07 |

The old rule guessed how long the swings last from one lag of each short recording, and set them to zero in 27 % of cases. The new one shares that memory between patients (0.7 per 0.95 s) and
fits only the strengths, over 8 s. The twins are now right **on average**; the error for a single patient is unchanged (5 s: 20 % before and after, patient's own halves 19 %).
Mean p_beta, spectrum and bursts (`scripts/60_bursts_fair.py`) do not change clearly. `make_twin.py` uses it from now on; the controller and adaptive tests below were first made with the old rule and then
repeated with the new one (`scripts/62_swings_mab.py`); both results are given.

**DBS**, 30 hemispheres of 15 patients (zenodo 19371521), fitted while seated. Error of log p_beta(DBS)/p_beta(no DBS):

| | Standing (unseen), median | Walking (unseen), median | Both, mean |
|---|---|---|---|
| **Twin** | 8.7 % (r = 0.80) | 7.7 % (r = 0.83) | **9.0 %** |
| Twin without the spectrum-based electrode step | 10.4 % | 7.1 % | 12.3 % |
| Copy the patient's seated effect | 7.1 % | 6.2 % | 9.6 % |
| Average patient | 12.2 % | 15.2 % | 17.0 % |
| Assume no effect | 10.0 % | 11.7 % | 16.8 % |

PD30 standing is left out (28 hemispheres standing, 30 walking): in the published files its DBS and OFF spectra are the same recording.

The mean gain over the average patient (-8.1 points, 95 % CI -12.9 to -3.6) and from the electrode step (-3.3, CI -6.8 to -0.3) is supported; the twin
**ties** with copying the seated effect (-0.6, CI -2.7 to +1.4). `scripts/27_dbs_stats.py`, bootstrap over patients.

**Beta bursts** (`scripts/42_bursts.py`, `43_bursts_dbs.py`). A burst is a stretch of at least 0.1 s of the beta-peak envelope above its own 75th percentile, a
long one lasts at least 0.5 s. 20 patients at rest, fitted on the first half, compared with the **unseen half**:

| | Patients | Twins before | Twins with bursts |
|---|---|---|---|
| Long bursts per minute, OFF / ON | 3.1 / 2.4 | 1.9 / 1.8 | 3.2 / 2.8 |
| Mean burst duration, OFF / ON | 240 / 222 ms | 213 / 209 ms | 234 / 227 ms |
| Correlation with the patient's own duration, OFF / ON | - | 0.50 / 0.47 | 0.79 / 0.73 |
| p_beta error, median, 94 patient-conditions | - | 4.1 % | 4.2 % (mean +0.6 points, CI -0.6 to +2.0) |
| Beta spectrum, median r | - | 0.78 | 0.82 (mean +0.04, CI +0.01 to +0.08) |

How many long bursts a patient has depends on the exact band: centred on the peak of the recording itself instead of the fitted one, whole OFF recordings give
3.4 per minute, twins 1.9 before and 3.0 with bursts. Mean p_beta is now 3.2 % too high on average (1.6 % before). One patient (i4oK0F) needed no burst input. On the 30 DBS hemispheres the published data do not show the
patients' own bursts, so each gets the statistics of a random patient of the other cohort:

| | Without bursts | With bursts | Difference (95 % CI) |
|---|---|---|---|
| DBS effect while standing and walking (unseen), mean error | 8.7 % | 9.1 % | +0.5 points (-0.3 to +1.4) |
| p_beta without DBS, mean error, seated (fitted) | 2.2 % | 0.9 % | -1.4 points (-2.1 to -0.8) |
| Beta spectrum without DBS, r | 0.76 | 0.83 | +0.07 (+0.03 to +0.11) |

So the DBS fit holds, though a small loss cannot be excluded. Retuning the electrode afterwards does not help (9.6 %). DBS shortens the twins' bursts a little (3.5 to 2.9 long
ones per minute); whether it does so in these patients is not in the data.

**Should the twin's STN signal be matched instead?** (`scripts/41_stn_site.py`). Patients are recorded in STN, but the twins match their GPi voltage to
them. Refitting every twin on its STN voltage, same recordings and procedure, does **not** clearly help, so GPi stays the default (`site="vsn"` selects STN):

| STN twins vs GPi twins | STN | GPi | Difference (95 % CI) |
|---|---|---|---|
| DBS effect while standing and walking, mean error | 10.7 % | **9.0 %** | +1.7 points (0.0 to +3.6) |
| Shape of the change DBS makes to the spectrum, median r standing / walking | **0.49 / 0.38** | 0.10 / 0.22 | mean +0.22 (+0.03 to +0.41) |
| p_beta on unseen recordings, 20 patients | | | -0.8 points (-1.4 to -0.2), STN better |
| Beta spectrum on unseen recordings, 20 patients | | | mean r -0.14 (-0.28 to -0.02), GPi better |

An STN twin's GPi output, which the closed-loop controller reads, is not constrained by the fit (without DBS it is off by 46 %, median).

## Several twins per patient, and a real controller on them

**Ensembles.** 10 patients, 8 twins each, fitted while seated. The real DBS effect fell inside the range of the 8 twins in 70 / 67 / 70 % of cases
seated / standing / walking (78 % expected if the range were perfect), so the range is slightly too narrow. It misses mostly when DBS *raised* beta or
when posture changed the effect. The average of the 8 is somewhat closer than a single member (5.4 / 9.5 / 7.2 % vs 6.4 / 10.1 / 8.4 %) but no better
than copying the seated effect (9.6 / 9.3 % standing / walking).

**Controller.** The unmodified hierarchical bandit of `hierarchical-mab-for-dbs` (`pdtwin/fake_matlab.py` stands in for its MATLAB engine),
8 patients x 4 twins, about 1350 one-second trials per run, its choice then re-measured with fresh seeds. Differences are in its own reward:

| | Default settings | 0 uA removed from its options |
|---|---|---|
| Runs that chose no stimulation | 22 of 32 | not possible |
| Minus clinical 130 Hz / 1000 uA/cm2, twin it learned on | - | +0.029 (95 % CI +0.008 to +0.055) |
| Minus low dose 130 Hz / 250 uA/cm2, twin it learned on | - | +0.049 (CI -0.000 to +0.113) |
| Minus the best of 24 coarse settings, twin it learned on | - | -0.008 (CI -0.013 to -0.004) |
| Minus clinical, on the patient's **other** twins | - | +0.004 (CI -0.005 to +0.015) |

- It picks "off" because the reward's pulse-gap term pays +0.2 at 0 uA and almost nothing at any real setting, while a typical real drop in p_beta
  (about 12 %) is worth 0.04-0.07. It stimulated on all twins of only the two strongest responders.
- Without 0 uA the gain also comes mostly from those two patients. For the other six the average differences are at most 0.05.
- **The gain over clinical does not carry over to other twins of the same patient:** what it learned is mostly specific to one twin.

**Two changes to that test.** (1) No pulse-gap bonus at 0 uA, which stays an option. (2) Each trial goes to the next of 4 twins, so the controller learns on
several at once, with the same number of trials. 10 patients, each patient's 8 twins split in two halves; every choice is scored on the 4 twins of the
half it did **not** learn on. Reward gain over no DBS, patients as the unit:

| Setting chosen by | Gain on unseen twins (95 % CI) | p_beta vs no DBS |
|---|---|---|
| Controller, learning on 4 twins | +0.063 (+0.019 to +0.115) | 0.87 |
| Controller, learning on 1 twin | +0.068 (+0.022 to +0.124) | 0.87 |
| Coarse grid (24 settings or off) on the same 4 twins, 8 x 10 s each | +0.077 (+0.030 to +0.134) | 0.87 |
| One setting for everybody, 180 Hz / 500, picked on the other patients | +0.074 (+0.026 to +0.130) | 0.87 |
| Clinical 130 Hz / 1000 | +0.064 (+0.020 to +0.114) | 0.88 |
| Low dose 130 Hz / 250 | +0.049 (+0.026 to +0.079) | 0.92 |

- With the new reward the controller never chose 0 uA (0 of 80 runs).
- Learning on several twins did **not** help: -0.005 vs one twin (CI -0.010 to -0.001). Neither version differs clearly from clinical.
- The 4-twin version is behind one setting for everybody (-0.011, CI -0.021 to -0.003) and behind the coarse grid (-0.014, CI -0.023 to -0.006; the grid used
  about 1.5 times as much simulated time).
- Reason, tested next: one trial has a noise SD of about 0.08, good settings differ by about 0.01, and the controller spreads 1000 of its trials one per setting.
- The coarse grid beats one setting for everybody by only 0.003: in these twins there is little to gain from personalising frequency and amplitude.

**Fewer settings, more repeats.** Same 1358 trials, twins and scoring; only the configuration differs: 50 settings (10 frequencies x 0, 510, 1020, 2041,
4082 uA) x 20 repeats, then 358 greedy trials (`scripts/37_few_settings.py`).

| | 2500 settings, 1000 tried once | 50 settings x 20 | Difference (95 % CI) |
|---|---|---|---|
| Learning on 4 twins | +0.063 | **+0.075** | +0.012 (+0.006 to +0.020), better in 10 of 10 patients |
| Learning on 1 twin | +0.068 | +0.072 | +0.004 (-0.002 to +0.011) |

- It now matches the coarse grid (-0.002, CI -0.006 to +0.002) and, on 4 twins, beats clinical (+0.011, CI +0.004 to +0.019). It mostly uses about 510 uA.
- With the noise reduced, learning on 4 twins is slightly better than on 1 (+0.003, CI +0.000 to +0.005).
- It only **ties** with one setting for everybody (+0.001, CI -0.004 to +0.006): still no evidence that personalising pays in these twins.
- It chose 0 uA in 8 of 80 runs, 7 of them in the patients whose twins hardly respond to DBS (PD1, PD3, PD12); the one in PD30 was a mistake.
- Fewer settings and a smaller zoom changed together with the repeats, so their separate effects are not known.

**The same on twins that fluctuate like patients** (`scripts/39_few_fluct.py`). The DBS recordings do not show how beta fluctuates, so the twins above were
steadier than real brains. Here each patient's twins get the fluctuation of one randomly drawn patient of the other cohort (seated, OFF). One trial is then
noisier (SD 0.10-0.11 instead of 0.06-0.07). Same 50 settings x 20, trials and scoring:

| Setting chosen by | Steady twins | Fluctuating twins | Fluctuating: minus clinical (95 % CI) |
|---|---|---|---|
| Controller, learning on 4 twins | +0.075 | +0.069 | +0.005 (-0.003 to +0.013) |
| Controller, learning on 1 twin | +0.072 | +0.068 | +0.005 (-0.001 to +0.011) |

- **The advantage over clinical is no longer certain.** Learning on 4 twins lost 0.006 (CI 0.002 to 0.011), about half of its lead.
- Learning on 4 twins is no better than on 1 any more (0.000, CI -0.006 to +0.006), but it never chose 0 uA; learning on 1 twin did in 8 of 40 runs.
- The coarse grid is now ahead of the controller on 4 twins (+0.010, CI +0.006 to +0.015, in 10 of 10 patients), with about 1.5 times its simulated time.
- One setting for everybody (180 Hz / 500) is ahead by 0.005 (CI -0.002 to +0.012; vs learning on 1 twin +0.001 to +0.010).
- The slow swings are still smaller than in patients, so real recordings may be harder than this.

**Plain grid search with the controller's own 1358 trials** (`scripts/40_equal_grid.py`): same fluctuating learning twins (4 per run), same one-second reading
and reward. Gain on unseen twins:

| Search, 1358 trials | Gain | Minus controller (95 % CI) | Minus clinical (95 % CI) |
|---|---|---|---|
| Controller (50 settings x 20, zoom, 358 greedy) | +0.069 | - | +0.005 (-0.003 to +0.013) |
| **Grid, 24 settings + off, order mixed** | **+0.075** | **+0.007 (+0.002 to +0.013)** | **+0.012 (+0.002 to +0.021)** |
| Same grid, one setting at a time | +0.075 | +0.006 (-0.002 to +0.015) | +0.011 (+0.003 to +0.020) |
| Grid, the controller's 50 settings, order mixed | +0.070 | +0.001 (-0.005 to +0.008) | +0.006 (-0.001 to +0.014) |

- With equal data the 25-option grid beats the controller and clinical. About a third of its earlier lead (0.010) came from its extra simulated time.
- What matters is **how many settings share the trials** (25 vs 50: +0.005, CI +0.001 to +0.009), though the two lists also contain different settings.
- The order of the trials makes no clear difference (0.000, CI -0.007 to +0.007), nor does the zoom: the best setting the controller measured anywhere scores
  no better than its zoomed choice (-0.002, CI -0.013 to +0.007), and stopping after its first 1000 trials about the same (-0.003, CI -0.007 to +0.001).
- No search beats one setting for everybody (180 Hz / 500) with certainty (grid +0.001, CI -0.006 to +0.008).

**The same on twins with beta bursts** (`scripts/44_bursty_mab.py`). Each patient's 8 twins get the burst statistics and fluctuation of the same donor patient as
before, and the electrode is reset so that each twin keeps its own DBS effect. Same trials, and all settings scored again on the bursty twins:

| Setting chosen by | Gain, before | Gain, bursty | Bursty: minus clinical (95 % CI) |
|---|---|---|---|
| Controller, learning on 4 twins | +0.069 | +0.079 | +0.002 (-0.003 to +0.006) |
| Controller, learning on 1 twin | +0.068 | +0.075 | -0.002 (-0.011 to +0.004) |
| Grid, 24 settings + off, order mixed | +0.075 | +0.084 | +0.007 (+0.001 to +0.013) |
| One setting for everybody, 180 Hz / 500 | +0.074 | +0.088 | +0.011 (+0.005 to +0.019) |
| Clinical 130 Hz / 1000 | +0.064 | +0.077 | - |

- The controller still finds settings that beat no DBS in 10 of 10 patients (p_beta x0.88), and learning on 4 twins chose 0 uA in 1 of 40 runs.
- **It does not beat clinical, and is now clearly behind one setting for everybody** (-0.009, CI -0.018 to -0.003). So is the grid (-0.004, CI -0.010 to -0.000).
- The grid's lead over the controller is similar but no longer certain (+0.005, CI -0.000 to +0.012).
- One trial is slightly noisier (SD 0.112 instead of 0.108). The larger gains for all settings come from the refitted twins, not from better choices.
- These twins are somewhat too bursty: 4.0 long bursts per minute, 2.9 in the donors, 1.8 before. For one patient (PD4) the fit chose no burst input.

- All of the above rests on the twins' frequency and amplitude response, which is not validated in patients.

## Other DBS settings

### What the twins got wrong before the refit

`scripts/45_dbs_settings.py`. No openly downloadable recordings with beta at several DBS settings per patient were found (searched in December 2026). Four open-access papers print usable numbers for **other** patients (`results/dbs_settings/published.json`), so this compares groups, not individuals:
30 bursty twins, with the patients' 1/f slope put back, against the papers.

| Beta power, DBS / no DBS | Patients | Twins (GPi) |
|---|---|---|
| 130 Hz, 2 V vs 1000 uA/cm2 (Blumenfeld 2015, 14 hemispheres, spectra traced from the figure) | x0.43 | x0.71 |
| **60 Hz**, same amplitude (same hemispheres) | **x1.26, a rise** (CI 1.00 to 1.61) | **x0.78, a fall** (CI 0.71 to 0.84) |
| 60 Hz worse than 130 Hz | 14 of 14 hemispheres | 21 of 30 |
| Share of the effect at 2 V or 2 mA already present at half of it (twins: 500 vs 1000) | 7 % / 49 % at 130 Hz, 29 % at 185 Hz | 78 % / 78 % (CI 60-93 %) |

Amplitude data: Eusebio 2011 (25 sides, 1-3.5 V), Feldmann 2022 (10 hemispheres, 0.5-2.5 mA), Whitmer 2012 (13 hemispheres, 185 Hz, 0.25-3 V).

- **60 Hz is wrong in the twins** (difference 0.21 in log10 power, CI 0.11 to 0.32), also in their STN signal. Settings below 100 Hz are therefore rated too well; on the
  bursty twins 21-54 % of the searches' choices were below 100 Hz. A 2026 preprint (abstract only) reports that low-frequency DBS weakens 15-23 Hz, so patients may differ too.
- **The amplitude curve fits only with another conversion.** If 1 V or 1 mA is 125-325 uA/cm2 instead of the assumed 500, its shape matches all three papers (2-5 % or less
  unexplained), but the patients' effect is 1.8-4 times deeper. So 500 uA/cm2 may simply be an ordinary clinical amplitude: that 180 Hz / 500 beats 130 Hz / 1000 in the twins
  does **not** show that a patient's amplitude could be halved.
- **180 vs 130 Hz stays untested:** no open source compares them within patients.

### The refit (`scripts/46_dbs_response.py`, now built into `make_twin.py`)

Two numbers shared by all patients (`RESPONSE` in `pdtwin/brain.py`), then a new `coverage` so that each twin keeps its **own** patient's clinical DBS effect:
`scale` 0.6 (current acting on a cell / nominal) and `drive` 1.14 (60 Hz DBS multiplies the input reaching the STN by 2.14, fading on both sides). The rise at 60 Hz
is imposed this way, not explained by the circuit. Twin files made earlier have no `response` and run exactly as before.

| 30 twins, GPi | Patients | Before | After |
|---|---|---|---|
| Beta power at 60 Hz (tuned) | x1.26 | x0.78 | x1.23 |
| Share of the effect at half amplitude, 130 Hz (tuned) | 7-49 % | 78 % | 49 % (CI 8-77 %) |
| 185 Hz amplitude curve, unexplained (**held back**) | - | 33 % | 8 % |
| Clinical DBS effect standing / walking, error (**held back**) | - | 0.095 / 0.096 | 0.094 / 0.092 (no clear change) |

- **The STN signal is now wrong at 60 Hz:** x2.6 against x1.26 in patients, who were recorded in the STN. Use GPi p_beta.
- The papers' patients have a 1.4-4.7 times deeper effect (log scale) than the twins, which follow their own cohort.
- **`width` 0.32 is an assumption.** Only 60 and 130 Hz were measured; 90 Hz and below 60 Hz are guesses.
- The 80 twins of the controller test were not tuned themselves. They rise at 60 Hz too (x1.17, CI 0.98 to 1.38; `scripts/49_ensemble_60hz.py`), but still show about
  three quarters of the effect at half amplitude, more than the papers' patients. Low amplitudes are therefore probably still rated too well there.

### The controller again, on refitted twins (`scripts/47_response_mab.py`)

Same controller, trials, patients and seeds as in the burst test. Gain in the controller's reward over no DBS on unseen twins, 10 patients:

| Setting chosen by | Gain | p_beta | Minus clinical (95 % CI) | Choices below 100 Hz, before -> after |
|---|---|---|---|---|
| One setting for everybody, now 180 Hz / 1000 | +0.082 | x0.86 | +0.013 (+0.003 to +0.022) | 0 -> 0 % |
| Coarse search, more simulated time | +0.082 | x0.86 | +0.013 (+0.003 to +0.023) | 25 -> 0 % |
| Grid, 24 settings + off, same trials as the controller | +0.078 | x0.87 | +0.009 (-0.000 to +0.020) | 52 -> 10 % |
| Controller, learning on 4 twins | +0.073 | x0.88 | +0.004 (-0.003 to +0.011) | 22 -> 5 % |
| Clinical 130 Hz / 1000 | +0.069 | x0.89 | - | - |
| Controller, learning on 1 twin | +0.059 | x0.90 | -0.010 (-0.017 to -0.004) | 50 -> 20 % |

These settings are used on twins they were not learned on; on its own twin the controller does beat clinical (next section).
Here it is not clearly better than clinical, and slightly behind the grid (-0.005, CI -0.010 to -0.001). Learning on one twin is now worse than clinical.
The earlier winner, 180 Hz / 500, depended on the old twins' too strong response to low currents.

**Repeated with the corrected slow swings** (`scripts/62_swings_mab.py`; the scores leave the swings out, so only what the searches learn can change):

| Setting chosen by | Gain, old -> new swings | New: minus clinical (95 % CI) |
|---|---|---|
| One setting for everybody (180 Hz / 1000) | +0.082 -> +0.082 | +0.013 (+0.003 to +0.022) |
| Coarse search | +0.082 -> +0.081 | +0.012 (-0.000 to +0.024) |
| Grid | +0.078 -> +0.079 | +0.009 (-0.002 to +0.022) |
| Controller, 4 twins | +0.073 -> +0.078 | +0.009 (+0.001 to +0.017) |
| Controller, 1 twin | +0.059 -> +0.061 | -0.008 (-0.019 to +0.003) |

The picture is the same. The controller on 4 twins is now just above clinical and level with the grid (-0.001, CI -0.009 to +0.009), but it moved by only 0.005, which can be luck of the search.

### Does the winner depend on the uncertain numbers? (`scripts/48_response_sensitivity.py`, 3 twins per patient)

| Response | Best on average | 180 Hz / 1000 minus clinical (95 % CI) |
|---|---|---|
| As fitted | 180 Hz / 1000 | +0.012 (+0.002 to +0.023) |
| `scale` 0.35 (London alone) | 180 Hz / 2000 | +0.010 (-0.004 to +0.023) |
| `scale` 0.9 (Berlin alone) | 180 Hz / 500, level with 1000 | +0.014 (+0.003 to +0.025) |
| `width` 0.2 | 180 Hz / 1000, level with clinical | **+0.002 (-0.006 to +0.010)** |
| `width` 0.5 | 180 Hz / 1000 | +0.028 (+0.014 to +0.041) |

- **Most of the advantage of 180 over 130 Hz comes from the assumed `width`:** a wide one leaves some of the 60 Hz amplification at 130 Hz. It is not evidence about patients.
- **The best amplitude follows `scale`** (500, 1000 or 2000), which the two published series do not settle.

## Searching on the treated brain, and adaptive DBS

### Personal settings pay off only on the brain they were found on (`scripts/50`, `52`, `53`)

All controller tests above score a setting on **other** twins of the patient. With a real patient the search runs on the brain that is treated. Reward gain over one
setting for everybody (180 Hz / 1000), 10 patients:

| | Gain (95 % CI) |
|---|---|
| Best grid setting of each patient, found on 4 twins, used on the other 4 | +0.001 (-0.008 to +0.011) |
| Best grid setting of each single twin, used on that twin | **+0.028 (+0.018 to +0.041)** |
| Clinical 130 Hz / 1000 | -0.013 (-0.022 to -0.003) |

So twins are useful for designing and pre-training a controller; the last step has to be a short search on the patient.

### A short search (`scripts/56_short_search.py`, `57_wrong_prior.py`)

Same twin for searching and scoring, 40 runs. *Head start*: the belief about the 25 grid settings starts from the mean and covariance of the other patients' twins; each
trial goes to the best setting of one random draw from the current belief (Thompson sampling).

| Search | Trials | Minus everybody's setting | Minus clinical |
|---|---|---|---|
| Controller | 1358 | +0.028 (+0.006 to +0.057) | +0.039 (+0.022 to +0.065) |
| **Head start** | **200** | **+0.030 (+0.008 to +0.059)** | **+0.040 (+0.024 to +0.067)** |
| Head start with a wrong prior (twins from before the DBS refit) | 200 | +0.021 (+0.010 to +0.033) | +0.032 (+0.024 to +0.040) |
| Controller, 3 repeats instead of 20 | 200 | +0.020 (-0.003 to +0.049) | +0.031 (+0.013 to +0.056) |
| Controller, only 15 settings that suit other patients | 200 | +0.017 (+0.001 to +0.038) | +0.028 (+0.014 to +0.047) |

- The head start matches the full controller with about a seventh of the trials (+0.002, CI -0.004 to +0.008) and beats the controller at 200 trials
  (+0.009, CI +0.002 to +0.016). With the wrong prior that lead is gone (+0.001, CI -0.019 to +0.016), but nothing is lost either.
- Giving the unmodified controller fewer settings did not help.
- **Repeated with the corrected slow swings** (minus everybody's setting; the wrong prior was not repeated): controller with 1358 trials +0.025 (+0.004 to +0.051), head start +0.025 (+0.009 to
  +0.045), controller with 200 trials +0.012 (-0.017 to +0.042), with 15 settings +0.010 (-0.013 to +0.033). The head start still matches the full controller (-0.000, CI -0.009 to +0.008)
  and beats the short one (+0.014, CI +0.001 to +0.028).
- **Repeated with the DBS after-effect** (section on adaptive DBS), where each one-second trial still holds part of the previous setting's effect: controller with 1358 trials +0.024
  (+0.003 to +0.051), head start +0.026 (+0.005 to +0.054), controller with 200 trials +0.007 (-0.024 to +0.039). All are close to the results without it. Holding each setting for 5 s and ignoring the first
  2 s, in the same total time (40 settings), does not help: +0.024 (+0.007 to +0.043), -0.002 (-0.014 to +0.010) against one-second trials. So `find_setting.py` keeps one-second trials.
- The searches read single noisy seconds; the scores use separate, longer runs without fluctuation.

### Adaptive DBS (`scripts/51_adaptive.py`, `54_switching.py`, `55_adaptive_ramps.py`, `63_switch_course.py`)

**The answer depends on whether the DBS effect outlasts the stimulation.** Without that (first tests, below) adaptive DBS loses to constant DBS. With it, as measured in
patients, it lowers p_beta more than constant DBS of the same mean amplitude; nearly all of that comes from switching as such, not from switching at the right moments.


130 Hz, switched on (1000 uA/cm2) while the last 0.5 s of GPi beta is above its median without DBS. *Sham* replays the same amplitudes at unrelated times.

| | Mean amplitude | p_beta | Long bursts / min |
|---|---|---|---|
| No DBS | 0 | x1.00 | 3.6 |
| Constant | 500 | x0.93 | 2.5 |
| Constant | 1000 | x0.89 | 2.0 |
| Adaptive, abrupt | 483 | x0.98 | 2.4 |
| Adaptive, 0.3 s ramps | 469 | x0.98 | 2.3 |
| Sham of the one with ramps | 469 | x0.98 | 3.0 |

- Mean p_beta: worse than constant DBS with the same mean amplitude (with ramps +0.023 log, CI +0.013 to +0.032); timing adds nothing over sham (+0.001).
- Timing cuts long bursts compared with sham (with ramps -0.68 per minute, CI -1.10 to -0.34; weaker in the repeat below), but not clearly more than constant DBS with the same mean
  amplitude (-0.32, CI -0.81 to +0.03).
- Part of the reason is the twin: beta rebounds at every abrupt switch. Half a second on, half a second off gives 12-19 % of the effect of constant DBS, with ramps 33-50 %.
  The twins were never fitted to recordings of DBS being switched, so this is a property of the model, not a finding about patients. They also respond strongly
  to low constant amplitudes, which favours constant DBS.
- **Repeated with the corrected slow swings** (with ramps; `TWINS=swings`), plus a slow version that decides every 5 s from the mean beta of the last 5 s:

  | | Mean amplitude | p_beta | Long bursts / min (sham) | p_beta (log) minus constant, same mean amplitude | Long bursts minus sham |
  |---|---|---|---|---|---|
  | Fast (last 0.5 s of beta) | 443 | x0.97 | 2.4 (2.8) | +0.018 (+0.008 to +0.029) | -0.34 (-0.74 to +0.03) |
  | Slow (every 5 s) | 503 | x0.97 | 3.2 (3.1) | +0.013 (+0.002 to +0.025) | +0.14 (-0.13 to +0.51) |

  Still worse than constant DBS for mean p_beta. The effect on long bursts keeps its direction but is no longer certain. Following the slow swings does not help either, although the
  twins now have them: timing adds nothing over sham (-0.001, CI -0.004 to +0.003), and long bursts are more frequent than with constant DBS (+0.47 per minute, CI +0.06 to +0.87).
- Not modelled: side effects, symptoms, stimulation artefacts in the sensed signal, medication cycles.

**With an effect that outlasts DBS.** In patients beta falls within 0.5 s of the start of DBS but needs 8.9 +- 2.7 s to return after the end (13 STN, doi:10.1016/j.nbd.2020.105019;
another study: back by 13 s in 60 % of patients, doi:10.1038/s41531-022-00301-2). The twins lost the effect within 0.5 s. Now it fades with a time constant of 5 s:

| Share of the steady DBS effect left | 0.5-1 s after the end | 2-4 s | 4-6 s | 6-9 s | 9-13 s |
|---|---|---|---|---|---|
| Twins before | 3 % | -5 % | 5 % | -1 % | -13 % |
| Twins now | 108 % | 77 % | 67 % | 32 % | 5 % |

The start of DBS, constant DBS and no DBS do not change. The 5 s are set by hand to match the published average, the same for every patient. `make_twin.py` builds it in; twins made earlier
run as before. Adaptive DBS again (corrected slow swings, ramps, same seeds; log p_beta, 95 % CI, 10 patients):

| | Mean / rms amplitude | p_beta | minus constant, same mean amplitude | minus constant, same energy | minus sham | Long bursts / min minus sham |
|---|---|---|---|---|---|---|
| Fast, no after-effect | 443 / 609 | x0.97 | +0.018 (+0.008 to +0.029) | +0.047 (+0.020 to +0.080) | -0.005 (-0.012 to +0.000) | -0.34 (-0.74 to +0.03) |
| **Fast, 5 s** | 392 / 574 | x0.94 | **-0.037 (-0.072 to -0.008)** | -0.009 (-0.023 to +0.004) | -0.005 (-0.012 to -0.000) | **-0.44 (-0.75 to -0.14)** |
| Fast, 2.5 s | 405 / 584 | x0.94 | -0.025 (-0.055 to -0.001) | +0.004 (-0.004 to +0.013) | -0.006 (-0.014 to -0.001) | -0.40 (-0.67 to -0.18) |
| Fast, 10 s | 388 / 571 | x0.93 | -0.043 (-0.083 to -0.009) | -0.016 (-0.038 to +0.003) | -0.004 (-0.010 to -0.000) | -0.25 (-0.50 to +0.02) |
| Slow (every 5 s), 5 s | 453 / 670 | x0.95 | -0.015 (-0.042 to +0.006) | +0.022 (+0.008 to +0.038) | -0.002 (-0.005 to -0.001) | +0.13 (-0.13 to +0.38) |

- "Same energy" (same mean squared amplitude) is the fairer comparison for battery use: there the fast version only ties with constant DBS.
- Good timing lowers p_beta by only about 0.5 % more than the same pulses at unrelated times. Its real effect is fewer long bursts (8 of 10 patients).
- Constant DBS at 1000 still lowers p_beta most (x0.89 against x0.94).
- The after-effect depends on the depth of suppression reached, not on how long DBS was on. Whether that holds for stimulation of a second or less is an assumption that favours adaptive DBS and
  sham alike; recordings of short on/off switching would test it.

## Limits of the twins

- **Beta band only.** Nothing outside 13-35 Hz, no symptoms, no behaviour. "Behaves like the patient" means p_beta, beta spectrum, and its fluctuation.
- **Only recorded conditions are reliable**, plus sums of them with a wider error (moving ON: 90th percentile 28 %).
- **The beta spectrum during DBS is weaker than without it** (r = 0.63-0.66 vs 0.75-0.82), and the change DBS makes to its shape is
  predicted hardly better than assuming no change. Trust total p_beta more.
- **Amplitude and frequency response are model predictions.** Patients had one clinical setting; it is assumed to equal 130 Hz, 1000 uA/cm2.
  Closed-loop results at other settings are hypotheses. 60 Hz and the amplitude curve are tuned to other patients' published recordings, and the choice
  between 130 and 180 Hz or between amplitudes rests on assumptions (section above).
- **Slow swings** are right on average but not for each patient (5 s SD: typical error 20 %), and only swings of seconds are fitted, not minutes or hours. Different seeds differ by about 5 % over 30 s: average several.
- **After-effect of DBS**: one published average for everybody (5 s), not fitted per patient; slower changes over minutes or hours of DBS are not modelled.
- The electrode position is an effective description fitted to the response, not anatomy. The circuit parameters are not unique either (see below).

---

# Version 1: OFF/ON twins

The first version, one circuit per hemisphere with a `med` variable. Kept because the emulator, the metric and the DBS coupling come from it.

![p_beta match](figures/pbeta_match.png)

## Use version 1

```bash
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

## Results of version 1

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

## Limits of version 1

- **Parameters are not identifiable.** Two independent fits of the same patient are as far apart as fits of
  two different patients (mean distance 0.33 in both cases). Do not interpret individual values as physiology.
- **DBS calibration rests on one clinical setting per patient**, whose amplitude in model units is unknown (1000 uA/cm2 at 130 Hz assumed;
  the response is nearly flat above that). The dose curve, `spread`, and the frequency response are model predictions, not validated.
- **One 1 s window is noisier than the DBS effect** (window CV 0.12-0.20 vs a 12 % drop), so controllers need to average over several windows.
- **Observable mismatch.** Patients are recorded in STN; the twin's p_beta is from GPi voltage, as in the original code. Matching STN instead was tested on version 2 and did not clearly help.
- **Twins are less bursty** than patients (window CV 0.12 vs 0.20); version 2 fits the bursts.
- **6m9kB5** has tremor harmonics in the beta band; its "beta" is mostly tremor and its fits are the worst.
- The contact pair with the strongest OFF beta peak was used in each hemisphere, chosen on the fitting recording.

## Reproduce

Version 2: `20` and `21` (task data), `22 fit`, `24` (electrode step), then `22 report [dir]`, `23`, `25`, `27`, `28`, `38` (fluctuation), `42`, `43` (bursts), `45` (other DBS settings); twins and test runs are in `results/brains*`.
Ensembles: `30`, `32`. Controller: `31 CONTROLLER_DIR 8 4 results/mab`, the same with `results/mab_no_zero "curr_values=[102,...,5000]"` (its grid without 0), then
`33 CONTROLLER_DIR [results dir]` and `34` (other twins vs clinical); `35 CONTROLLER_DIR 2` (both changes, about 3 h), `36`; `37 run CONTROLLER_DIR` and `37 report` (fewer settings, about 2 h); `44 run CONTROLLER_DIR` and `44 report` (bursty twins, about 5 h).
After-effect: `[AFTER=5] 63 run`, `TWINS=swings AFTER=5 55 run` (also 2.5 and 10), `TWINS=swings AFTER=5 56 run CONTROLLER_DIR`; then the same with `report`.
Version 1: `scripts/01` to `14` in order; `run_rest2.sh` and `run_controls.sh` show the exact control runs. `results/fit_main.pkl` holds the released twins.
