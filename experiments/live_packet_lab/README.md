# Live packet prototype

This experiment extends the Raspberry Pi model replay by capturing controlled
UDP traffic sent from a Mac to an OpenWrt Raspberry Pi.

## Pipeline

1. The Mac sends controlled UDP datagrams to the Pi.
2. The Pi captures traffic on the br-lan interface.
3. A custom extractor calculates 46 candidate traffic features.
4. Jake's saved shared K-means model scores those features.
5. A 25-row voting window produces a sustained alert.

The monitor is passive. It does not block traffic or quarantine a device.

## Important limitation

The controlled UDP traffic is synthetic. It is not the original N-BaIoT packet
capture and is not a real botnet attack. Live-test flag rates must not be
reported as botnet detection accuracy.


## Model files

- shared_kmeans_4_w2_unseen1.npz: saved shared K-means model used in the
  reported live test.
- shared_kmeans_w2.npz: schema-compatible file used to supply feature names
  and indices to the monitor.

## Long-history test

- Warm-up: 10 minutes, 120 packets.
- Burst: 90 seconds at 20 packets per second, 1,800 packets.
- Recovery: 2 minutes, 24 packets.
- All 1,944 test datagrams were received and scored.
- No capture-socket drops were reported.

Results:

- Warm-up: 0 of 120 rows flagged.
- Burst: 1,018 of 1,800 rows flagged.
- Recovery: 20 of 24 rows flagged.
- First flagged burst row: 39.09 seconds after the first recorded burst row.
- First sustained alert: 39.70 seconds after the first recorded burst row.
- Alert remained active at the final recorded recovery row.
- Mean measured extraction and scoring time: 1.52 ms per scored packet.
- Monitor CPU: 0.86% of one CPU core on average.
- Peak monitor resident memory: 24,612 KiB, approximately 24 MiB.


The associated files are in results/live_packet_lab/long_run/.

