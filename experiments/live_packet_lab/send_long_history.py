#!/usr/bin/env python3
#Bounded UDP test to build continuous history in the existing Pi monitor
import argparse
import csv
import socket
import time

parser = argparse.ArgumentParser()
parser.add_argument('--target', required=True, help='Address of your own Pi')
parser.add_argument('--port', type=int, default=9999)
parser.add_argument('--manifest', default='manifest_long.csv')
# The defaults are deliberately modest. These options also allow short self-tests.
parser.add_argument('--warm-seconds', type=float, default=600)
parser.add_argument('--burst-seconds', type=float, default=90)
parser.add_argument('--recovery-seconds', type=float, default=120)
args = parser.parse_args()
if min(args.warm_seconds, args.burst_seconds, args.recovery_seconds) <= 0:
    parser.error('Durations must be positive')

phases = [('slow_before', args.warm_seconds, 0.2, 60),
          ('burst', args.burst_seconds, 20.0, 27),
          ('slow_after', args.recovery_seconds, 0.2, 60)]
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
with open(args.manifest, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['phase','label','start_epoch','end_epoch','sent','payload_bytes','spacing_seconds','note'])
    for phase, duration, rate, size in phases:
        count = max(1, int(round(duration * rate)))
        print('Starting %s: %s seconds, %s packets/s, %s planned packets' % (phase, duration, rate, count), flush=True)
        start_wall = time.time()
        start = time.monotonic()
        sent = 0
        try:
            for i in range(count):
                deadline = start + i / rate
                delay = deadline - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                head = ('CSC3201 %s %d ' % (phase, i)).encode('ascii')
                if len(head) > size:
                    raise ValueError('Payload label exceeds selected payload size')
                sock.sendto(head + b'x' * (size - len(head)), (args.target, args.port))
                sent += 1
            delay = start + duration - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        finally:
            writer.writerow([phase, 'synthetic_controlled', start_wall, time.time(), sent, size, 1/rate, 'not botnet traffic'])
            f.flush()
sock.close()
print('Saved', args.manifest, flush=True)
