#!/usr/bin/env python3
"""Summarize phase scores and a few candidate feature values, with a warm-up slice."""
import argparse
import csv
import statistics

p = argparse.ArgumentParser()
p.add_argument('--scores', required=True)
p.add_argument('--features', required=True)
a = p.parse_args()
with open(a.scores, newline='') as f:
    scores = list(csv.DictReader(f))
with open(a.features, newline='') as f:
    features = list(csv.DictReader(f))
if len(scores) != len(features):
    raise SystemExit('Score and feature row counts differ; do not pair these files.')
for s, v in zip(scores, features):
    if s['timestamp_epoch'] != v['timestamp_epoch']:
        raise SystemExit('Timestamps do not align; select matching files from the same run.')

def show(name, pairs):
    print('\n%s: %d rows' % (name, len(pairs)))
    if not pairs:
        return
    s = [float(r['score']) for r, _ in pairs]
    print('  score median %.4f; maximum %.4f; threshold %.4f' %
          (statistics.median(s), max(s), float(pairs[0][0]['threshold'])))
    print('  flags %d; alert-active rows %d' %
          (sum(int(r['flag']) for r, _ in pairs), sum(int(r['alert']) for r, _ in pairs)))
    for key in ('H_L5_weight', 'H_L0.01_weight', 'H_L5_mean', 'H_L0.01_mean'):
        if key in pairs[0][1]:
            x = [float(v[key]) for _, v in pairs]
            print('  %s median %.3f; last %.3f' % (key, statistics.median(x), x[-1]))

paired = list(zip(scores, features))
for phase in ('slow_before', 'burst', 'slow_after'):
    group = [(r,v) for r,v in paired if r['test_phase'] == phase]
    show(phase, group)
    if phase == 'slow_before' and group:
        end = float(group[-1][0]['timestamp_epoch'])
        show('last 60 seconds of warm-up', [(r,v) for r,v in group if float(r['timestamp_epoch']) >= end-60])
print('\nPrototype feature compatibility is UNVALIDATED; labels are test phases, not malware truth.')
