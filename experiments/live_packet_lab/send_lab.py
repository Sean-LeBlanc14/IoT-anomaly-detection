#!/usr/bin/env python3
#sends a bounded test to an authorized Pi only,records phase times
import argparse,csv,socket,time
p=argparse.ArgumentParser();p.add_argument('--target',required=True);p.add_argument('--port',type=int,default=9999);p.add_argument('--manifest',default='phases.csv');a=p.parse_args();sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
with open(a.manifest,'w',newline='') as f:
 w=csv.writer(f);w.writerow(['phase','label','start_epoch','end_epoch','sent','payload_bytes','spacing_seconds','note'])
 for name,label,count,size,dt in [('slow_before','normal_pattern',40,60,.5),('burst','test_burst',100,27,.05),('slow_after','normal_pattern',40,60,.5)]:
  print('Starting',name,flush=True);start=time.time()
  for i in range(count):
   head=('CSC3201 '+name+' '+str(i)+' ').encode();sock.sendto(head+b'x'*(size-len(head)),(a.target,a.port));time.sleep(dt)
  end=time.time();w.writerow([name,label,start,end,count,size,dt,'controlled synthetic traffic, not botnet']);f.flush();time.sleep(3)
sock.close();print('Saved',a.manifest)
