# IoT-anomaly-detection

A lightweight botnet detector for home routers. Small one-class models are trained on normal IoT
traffic from the N-BaIoT dataset, compared against the deep autoencoder from Meidan et al. (2018),
shrunk to a few KB, stress-tested, and run on a Raspberry Pi acting as the router.

## Project Objectives
**Problem:** Infected IoT devices are hard to protect, but a router sees all their traffic. A router is small, so the detector has to be cheap.

**Baseline:** Five model types all catch about 99.9% of attacks, except isolation forest.

**Shrinking models:** How small can each model get before performance drops?

**Fewer features:** How much can we cut the traffic stats the router must calculate?

**Real hardware:** Evaluate speed and size of the smallest accurate models on a router-class device.

**Stress tests:** What can still go wrong, even with a small accurate model? Poisoned training data and slow attacks.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Data loading, the five detectors, and every experiment (baseline, low-rate, poisoning, alerting, size benchmark, shared model) |
| `scripts/` | Result summaries, model export for the Pi, figure generation, dataset duplicate check |
| `experiments/pi_replay/` | Runs on the Pi: replays saved rows through an exported model and measures speed and memory |
| `experiments/live_packet_lab/` | Runs on the Pi: live packet capture, 46-feature extractor, K-means scoring, alerting (see its README) |
| `tests/` | Unit tests (`pytest`) |
| `results/` | Every saved result; see [Where results live](#where-results-live) |
| `data/nbaiot/` | The dataset (not in git; see below) |

## Setup

Python 3.12 on the laptop:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The Raspberry Pi side needs only Python 3 and numpy.

### Dataset

Download N-BaIoT ("detection of IoT botnet attacks") from the UCI Machine Learning Repository:
http://archive.ics.uci.edu/ml/datasets/detection_of_IoT_botnet_attacks_N_BaIoT

Unpack every CSV into `data/nbaiot/` so the folder holds files named `<device>.benign.csv` and
`<device>.<botnet>.<attack>.csv` for devices 1 to 9 (for example `1.benign.csv`, `1.mirai.syn.csv`).
The `gafgyt.tcp` and `gafgyt.udp` files are skipped automatically because they are mostly duplicate
rows (`python -m scripts.check_duplicates` shows the counts).

## Running the experiments

Run everything from the repository's main folder. Each experiment takes one device (1 to 9) and one
detector (`ae`, `pca`, `ocsvm`, `kmeans`, `iforest`) and writes one JSON file.

| Experiment | Command | Output |
|---|---|---|
| Baseline detection | `python -m src.evaluate 1 pca` | `results/pca_device1.json` |
| Low-rate attacks | `python -m src.lowrate 1 pca` | `results/lowrate/pca_device1.json` |
| Training-data poisoning | `python -m src.poison 1 pca` | `results/poison/pca_device1.json` |
| Majority-vote alerting | `python -m src.alerting 1 pca` | `results/alerting/pca_device1.json` |
| Model size and feature sets | `python -m src.benchmark --devices 1 2 3 4 5 6 7 8 9` | `results/benchmark/` |
| Shared model, unseen device | `python -m src.loo` | `results/loo/` |

The reported results used devices 1 to 9 with every detector for the baseline and low-rate runs,
`ae` and `pca` for alerting, `pca` on all devices plus `ae` on devices 1, 2 and 5 for poisoning.
For example, to repeat the baseline:

```
for d in 1 2 3 4 5 6 7 8 9; do for m in ae pca ocsvm kmeans iforest; do python -m src.evaluate $d $m; done; done
```

Summaries and figures:

```
python -m scripts.summarize_lowrate      # detection floor per detector and attack
python -m scripts.summarize_poison       # recall after poisoning
python -m scripts.summarize_benchmark    # smallest working model per feature set
python -m scripts.make_figures           # figures in results/figures/
```

### Sample input and expected output

Input: `data/nbaiot/1.*.csv`. Command: `python -m src.evaluate 1 pca`. Expected output (seed 0):

```
fpr              0.0167
gafgyt.combo     1.0000
gafgyt.junk      1.0000
gafgyt.scan      1.0000
mirai.ack        1.0000
mirai.scan       1.0000
mirai.syn        1.0000
mirai.udp        1.0000
mirai.udpplain   1.0000
saved results/pca_device1.json
```

`fpr` is the share of held-out normal rows flagged; every other line is recall on that attack.

### On the Raspberry Pi

1. Export a model on the laptop, for example the small K-means model on 46 features:
   `python -m scripts.export_to_pi 1 kmeans --size 4 --features w2`
   This writes the model and `simulated_inputs.csv` to `results/pi/`.
2. Copy `experiments/pi_replay/simulate_models_on_pi.py`, the model `.npz` and
   `simulated_inputs.csv` into one folder on the Pi, then run
   `python3 simulate_models_on_pi.py kmeans_4_w2.npz`.
   Each run appends a line to `pi_results.json` in that folder. The reported runs are in
   `results/pi/pi_results.json`.
3. For the live packet test, see `experiments/live_packet_lab/README.md`. Its traffic is synthetic
   UDP sent from a laptop to our own Pi, not botnet traffic.

## Where results live

| Result | Location |
|---|---|
| Baseline per device and detector | `results/<detector>_device<N>.json` |
| Low-rate attacks | `results/lowrate/` |
| Poisoning | `results/poison/` |
| Alerting | `results/alerting/` |
| Model size and feature sets | `results/benchmark/` (log in `benchmark.log`), `results/benchmark_size_vs_accuracy.png` |
| Shared model on unseen devices | `results/loo/` (log in `loo.log`; held-out device 3 appears twice because it was run twice) |
| Pi replay | `results/pi/pi_results.json` |
| Live packet test | `results/live_packet_lab/long_run/` |
| Report figures | `results/figures/` |

## Tests

```
python -m pytest tests
```

The tests check the majority-vote alerting, the low-rate mixing math, the time-ordered data split,
and run the live lab's self test (feature math, PCAP parsing, scoring). They need no dataset.

## Raspberry Pi setup: connect the Pi to the internet over Wi-Fi (OpenWrt)

Replace the SSID and password placeholders with your own network's.

```
uci set network.wwan=interface
uci set network.wwan.proto='dhcp'
uci commit network

uci add_list firewall.@zone[1].network='wwan'
uci commit firewall

uci add wireless wifi-iface
uci set wireless.@wifi-iface[-1].device='radio0'
uci set wireless.@wifi-iface[-1].network='wwan'
uci set wireless.@wifi-iface[-1].mode='sta'
uci set wireless.@wifi-iface[-1].ssid='UPSTREAM_WIFI_SSID'
uci set wireless.@wifi-iface[-1].encryption='psk2'
uci set wireless.@wifi-iface[-1].key='UPSTREAM_WIFI_PASSWORD'
uci set wireless.@wifi-iface[-1].disabled='0'
uci commit wireless
/etc/init.d/network reload
wifi reload
```
