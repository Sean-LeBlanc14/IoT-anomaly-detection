#!/usr/bin/env python3
#reports offered vs recieved lab datagrams
import argparse,csv,statistics
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--received',required=True);p.add_argument('--resources');p.add_argument('--scores');a=p.parse_args()
def read(path):
 with open(path,newline='') as f:return list(csv.DictReader(f))
sent=read(a.manifest); received=read(a.received)
print('phase, sent, unique_received, unreceived, received_payload_goodput_kbps')
for phase in sent:
 name=phase['phase'];rr=[r for r in received if r['test_phase']==name]; unique={int(r['sequence']):r for r in rr};n=int(phase['sent']);lost=max(0,n-len(unique))
 times=[float(r['timestamp_epoch']) for r in unique.values()];duration=max(times)-min(times) if len(times)>1 else 0
 # interval goodput excludes first payload since interval begins at first received packet
 byte_total=sum(int(r['payload_bytes']) for r in unique.values());first=min(unique.values(),key=lambda r:float(r['timestamp_epoch'])) if unique else None
 rate=8*(byte_total-int(first['payload_bytes']))/duration/1000 if duration>0 else None
 print(name,n,len(unique),lost,round(rate,3) if rate is not None else 'n/a')
if a.scores:
 print('\nControlled traffic score flags (not malware accuracy):')
 for phase in sent:
  rows=[r for r in read(a.scores) if r['test_phase']==phase['phase']]
  if rows:print(phase['phase'],len(rows),'rows',round(100*sum(int(r['flag']) for r in rows)/len(rows),2),'% flagged')
if a.resources:
 rows=read(a.resources)
 for key in ['system_cpu_percent','monitor_cpu_percent_one_core','monitor_rss_kib']:
  vals=[float(r[key]) for r in rows if r[key]]
  if vals: print(key,'mean',round(statistics.mean(vals),2),'peak',round(max(vals),2))
print('\nPayload goodput is application-level and not Internet or router forwarding throughput.')
