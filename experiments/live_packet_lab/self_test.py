#!/usr/bin/env python3
"""Small independent-math and synthetic-PCAP tests; not N-BaIoT validation."""
import csv,io,json,math,os,struct,subprocess,sys,tempfile
import numpy as np
from feature_extractor import Extractor
from monitor import parse_ethernet,pcap_packets
model=np.load('shared_kmeans_w2.npz',allow_pickle=False);expected=set(model['feature_names'].astype(str))
x=Extractor();r=x.update('aa','bb','10.0.0.1','1000','10.0.0.2','9999',100,0.0)
r=x.update('aa','bb','10.0.0.1','1000','10.0.0.2','9999',200,1.0)
w=1+1/32;mean=(100/32+200)/w;variance=(10000/32+40000)/w-mean**2
assert len(r)==46 and set(r)==expected
assert math.isclose(r['H_L5_weight'],w,rel_tol=1e-12)
assert math.isclose(r['H_L5_mean'],mean,rel_tol=1e-12)
assert math.isclose(r['H_L5_variance'],variance,rel_tol=1e-12,abs_tol=1e-9)
assert math.isclose(r['HH_jit_L5_mean'],1/w,rel_tol=1e-12)
r=x.update('bb','aa','10.0.0.2','9999','10.0.0.1','1000',80,1.5)
assert len(r)==46 and all(math.isfinite(v) for v in r.values())
try:x.update('bb','aa','10.0.0.2','9999','10.0.0.1','1000',80,1.0)
except ValueError:pass
else:raise AssertionError('Out-of-order time should fail')

def make_frame(label):
 eth=bytes.fromhex('aabbccddeeff1122334455660800');payload=('CSC3201 '+label+' 1 ').encode();ip=b'\x45\x00'+struct.pack('!H',28+len(payload))+b'\0\0\0\0\x40\x11\0\0\xc0\xa8\x01\x5b\xc0\xa8\x01\x01'
 return eth+ip+struct.pack('!HHHH',1234,9999,8+len(payload),0)+payload
with tempfile.TemporaryDirectory(prefix='csc3201_test_') as d:
 p=os.path.join(d,'tiny.pcap')
 with open(p,'wb') as f:
  f.write(struct.pack('<IHHIIII',0xa1b2c3d4,2,4,0,0,65535,1))
  for i,label in enumerate(('slow_before','burst')):
   b=make_frame(label);f.write(struct.pack('<IIII',1700000000+i,0,len(b),len(b)));f.write(b)
 out=os.path.join(d,'out.csv');features=os.path.join(d,'features.csv');summary=os.path.join(d,'summary.json')
 c=[sys.executable,'monitor.py','--pcap',p,'--device-ip','192.168.1.91','--model','shared_kmeans_w2.npz','--log',out,'--features-log',features,'--summary',summary,'--ack-unvalidated']
 done=subprocess.run(c,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 if done.returncode:raise AssertionError(done.stderr)
 with open(out,newline='') as f: rows=list(csv.DictReader(f))
 with open(features,newline='') as f: fr=list(csv.reader(f))
 assert [r['test_phase'] for r in rows]==['slow_before','burst'] and len(fr[0])==47
print('PASS: 46 named features, decay math, reverse direction, timestamp rejection, PCAP parsing, model scores')
print('This does NOT validate compatibility with N-BaIoT or a real Pi live capture.')
