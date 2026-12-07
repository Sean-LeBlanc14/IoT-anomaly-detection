#!/usr/bin/env python3
#Receive bounded lab UDP messages; never execute packet contents
import argparse,csv,socket,time
p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=9999);p.add_argument('--log',default='received.csv');a=p.parse_args()
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.bind(('0.0.0.0',a.port));print('Receiving UDP on port',a.port,'; Ctrl+C stops',flush=True)
n=0
try:
 with open(a.log,'w',newline='') as f:
  w=csv.writer(f);w.writerow(['timestamp_epoch','source_ip','source_port','payload_bytes','test_phase','sequence'])
  while True:
   data,addr=s.recvfrom(65535);fields=data.split(b' ',3)
   if len(fields)<3 or fields[0]!=b'CSC3201':continue
   phase=fields[1].decode('ascii',errors='replace');seq=fields[2].decode('ascii',errors='replace')
   if phase not in ('slow_before','burst','slow_after'):continue
   w.writerow([time.time(),addr[0],addr[1],len(data),phase,seq]);n+=1
   if n<=3 or n%25==0:f.flush();print('Received',n,'packets, phase:',phase,flush=True)
except KeyboardInterrupt:print('\nStopped. Logged',n,'packets to',a.log)
finally:s.close()
