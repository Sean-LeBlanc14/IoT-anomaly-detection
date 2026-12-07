#!/usr/bin/env python3
#summarize controlled test traffic
p=argparse.ArgumentParser();p.add_argument('monitor_csv');args=p.parse_args();rows=list(csv.DictReader(open(args.monitor_csv,newline='')))
for phase in ('slow_before','burst','slow_after'):
 group=[r for r in rows if r['test_phase']==phase]
 if not group:print(phase,': no matched packets');continue
 flagged=sum(int(r['flag']) for r in group);alert=sum(int(r['alert']) for r in group)
 print('%s: %d rows; flagged %d (%.2f%%); alert active on %d rows'%(phase,len(group),flagged,100*flagged/len(group),alert))
 if phase=='burst':
  j=next((i for i,r in enumerate(group) if int(r['alert'])),None)
  if j is None:print('  No alert during burst')
  elif j==0:print('  Alert already active at burst start; onset delay is not established')
  else:print('  First alert within burst: %d source rows, %.3f seconds after first captured burst row'%(j+1,float(group[j]['timestamp_epoch'])-float(group[0]['timestamp_epoch'])))
print('These are controlled-traffic flag rates, not botnet accuracy or production false-positive rates.')
