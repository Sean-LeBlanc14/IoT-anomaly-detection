#!/usr/bin/env python3
#Sample Pi-wide CPU and optional monitor process CPU/RAM from /proc.
import argparse,csv,os,time
p=argparse.ArgumentParser();p.add_argument('--pid',type=int);p.add_argument('--seconds',type=int,default=65);p.add_argument('--out',default='resources.csv');a=p.parse_args();hz=os.sysconf('SC_CLK_TCK')
def syscpu():
 v=list(map(int,open('/proc/stat').readline().split()[1:9]));return sum(v),v[3]+v[4]
def proc(pid):
 try:
  v=open('/proc/%s/stat'%pid).read();v=v[v.rfind(')')+2:].split();ticks=int(v[11])+int(v[12]);rss=None
  for line in open('/proc/%s/status'%pid):
   if line.startswith('VmRSS:'):rss=int(line.split()[1]);break
  return ticks,rss
 except (FileNotFoundError,ProcessLookupError):return None,None
last_total,last_idle=syscpu();last_time=time.monotonic();last_ticks=proc(a.pid)[0] if a.pid else None
with open(a.out,'w',newline='') as f:
 w=csv.writer(f);w.writerow(['epoch','system_cpu_percent','monitor_cpu_percent_one_core','monitor_rss_kib'])
 for i in range(a.seconds):
  time.sleep(1);now=time.monotonic();total,idle=syscpu();delta=total-last_total
  system=100*(1-(idle-last_idle)/delta) if delta else None; ticks,rss=proc(a.pid) if a.pid else (None,None)
  cpu=100*(ticks-last_ticks)/hz/(now-last_time) if ticks is not None and last_ticks is not None else None
  w.writerow([time.time(),round(system,2) if system is not None else '',round(cpu,2) if cpu is not None else '',rss if rss is not None else '']);f.flush()
  last_total,last_idle,last_time,last_ticks=total,idle,now,ticks
print('Saved',a.out)
