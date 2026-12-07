#!/usr/bin/env python3
#Experimental monitor: Ethernet IPv4 TCP/UDP -> custom candidate features -> K-means.

import argparse,csv,datetime,os,signal,socket,struct,subprocess,sys,time,types
from collections import deque
import numpy as np

def read_exact(f,n):
    blocks=[]
    while n:
        b=f.read(n)
        if not b:
            if blocks: raise ValueError('Truncated pcap record')
            return None
        blocks.append(b);n-=len(b)
    return b''.join(blocks)

def pcap_packets(f):
    h=read_exact(f,24)
    if not h: raise ValueError('Missing PCAP global header')
    patterns={b'\xd4\xc3\xb2\xa1':('<',1e6), b'\xa1\xb2\xc3\xd4':('>',1e6), b'\x4d\x3c\xb2\xa1':('<',1e9), b'\xa1\xb2\x3c\x4d':('>',1e9)}
    if h[:4] not in patterns: raise ValueError('Expected classic PCAP; pcapng is not supported')
    endian,precision=patterns[h[:4]];network=struct.unpack(endian+'I',h[20:24])[0]
    if network!=1: raise ValueError('Expected Ethernet link type 1, got %s; capture a real Ethernet interface, not any'%network)
    while True:
        rec=read_exact(f,16)
        if rec is None: return
        sec,sub,inc,orig=struct.unpack(endian+'IIII',rec)
        if inc>1048576:raise ValueError('Invalid capture length')
        packet=read_exact(f,inc)
        if packet is None:raise ValueError('Missing packet bytes')
        yield sec+sub/precision,packet,orig

def live_packets(sock):
    # Linux SO_TIMESTAMPNS supplies capture time; userspace time is a fallback.
    while True:
        frame,ancillary,flags,address=sock.recvmsg(65535,128)
        stamp=time.time()
        for level,kind,data in ancillary:
            if level==socket.SOL_SOCKET and kind==35 and len(data)>=struct.calcsize('@ll'):
                sec,nsec=struct.unpack('@ll',data[:struct.calcsize('@ll')]);stamp=sec+nsec/1e9
        if flags & getattr(socket,'MSG_TRUNC',32):continue
        yield stamp,frame,len(frame)

def parse_ethernet(frame,wirelen):
    if len(frame)<14 or len(frame)<wirelen: return None
    mac=lambda b: ':'.join('%02x'%v for v in b)
    dstmac,srcmac=mac(frame[:6]),mac(frame[6:12]); kind=struct.unpack('!H',frame[12:14])[0];off=14
    while kind in (0x8100,0x88a8,0x9100):
        if len(frame)<off+4:return None
        kind=struct.unpack('!H',frame[off+2:off+4])[0];off+=4
    if kind!=0x0800 or len(frame)<off+20:return None
    ip=frame[off:]; hlen=(ip[0]&15)*4
    if ip[0]>>4 != 4 or hlen<20 or len(ip)<hlen+4:return None
    frag=struct.unpack('!H',ip[6:8])[0]
    if frag & 0x3fff:return None
    if ip[9] not in (6,17):return None
    src='.'.join(map(str,ip[12:16]));dst='.'.join(map(str,ip[16:20]));sp,dp=struct.unpack('!HH',ip[hlen:hlen+4])
    phase=''
    if ip[9]==17:
        payload=ip[hlen+8:]
        if payload.startswith(b'CSC3201 '):
            parts=payload.split(b' ',3)
            if len(parts)>=3:
                candidate=parts[1].decode('ascii',errors='replace')
                if candidate in ('slow_before','burst','slow_after'): phase=candidate
    return srcmac,dstmac,src,str(sp),dst,str(dp),wirelen,phase

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='shared_kmeans_w2.npz');p.add_argument('--schema-model',default='shared_kmeans_w2.npz',help='Feature names/indices when the original model lacks names');p.add_argument('--device-ip',required=True)
    src=p.add_mutually_exclusive_group(required=True);src.add_argument('--interface');src.add_argument('--pcap')
    p.add_argument('--port',type=int,help='Restrict capture to a UDP port for controlled experiments');p.add_argument('--log',default='monitor.csv');p.add_argument('--features-log',default='features.csv');p.add_argument('--summary',default='monitor_summary.json');p.add_argument('--ack-unvalidated',action='store_true')
    a=p.parse_args()
    if not a.ack_unvalidated:sys.exit('Feature mapping is unvalidated. Read README and use --ack-unvalidated for lab use.')
    from feature_extractor import Extractor
    m=np.load(a.model,allow_pickle=False)
    schema=m if 'feature_names' in m.files else np.load(a.schema_model,allow_pickle=False)
    if 'feature_names' not in schema.files or 'cols' not in schema.files or 'cols' not in m.files or not np.array_equal(schema['cols'],m['cols']):sys.exit('Model and schema feature indices differ; refusing to score')
    names=list(schema['feature_names'].astype(str));mean=m['mean'];scale=m['scale'];centers=m['centers'];threshold=float(m['threshold'])
    if str(m['kind'])!='kmeans' or len(names)!=46 or centers.shape[1]!=46 or np.any(scale<=0):sys.exit('Invalid or unsupported model')
    engine=Extractor(max_states=8192)
    sock=None; stream=None
    if a.interface:
        try:
            sock=socket.socket(socket.AF_PACKET,socket.SOCK_RAW,socket.htons(3))
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1048576)
            try: sock.setsockopt(socket.SOL_SOCKET,35,1) # SO_TIMESTAMPNS (Linux)
            except OSError: print('WARNING: no kernel timestamps, using userspace time',file=sys.stderr)
            sock.bind((a.interface,0)); packets=live_packets(sock)
        except OSError as e: sys.exit('Cannot open capture interface: '+str(e))
    else:
        stream=open(a.pcap,'rb');packets=pcap_packets(stream)
    recent=deque(maxlen=25); metrics=deque(maxlen=100000);total=valid=scored=flags=alerts=0;was_alert=False
    prev_t=None
    import json
    try:
      with open(a.log,'w',newline='') as out,open(a.features_log,'w',newline='') as featout:
        fw=csv.writer(featout);fw.writerow(['timestamp_epoch']+names)
        w=csv.writer(out);w.writerow(['timestamp_epoch','source_ip','destination_ip','wire_length_bytes','test_phase','score','threshold','flag','alert','processing_ms','feature_compatibility'])
        for stamp,raw,wire in packets:
            total+=1; frame=parse_ethernet(raw,wire)
            if frame is None:continue
            sm,dm,src,sp,dst,dp,size,phase=frame
            if a.port is not None and sp!=str(a.port) and dp!=str(a.port):continue
            if src!=a.device_ip and dst!=a.device_ip:continue
            if prev_t is not None and stamp<prev_t: raise ValueError('Capture timestamps out of order')
            prev_t=stamp; valid+=1;start=time.perf_counter()
            row=engine.update(sm,dm,src,sp,dst,dp,size,float(stamp))
            if src!=a.device_ip: continue
            v=np.asarray([row[k] for k in names],dtype=np.float32)
            if not np.isfinite(v).all():raise ValueError('Nonfinite feature vector')
            fw.writerow([repr(stamp)]+v.tolist())
            scaled=(v-mean)/scale;score=float(np.sqrt(((centers-scaled)**2).sum(axis=1)).min());flag=score>threshold
            recent.append(flag);alert=len(recent)==25 and sum(recent)>12;elapsed=1000*(time.perf_counter()-start)
            metrics.append(elapsed);scored+=1;flags+=flag;alerts+=int(alert and not was_alert);was_alert=alert
            w.writerow([repr(stamp),src,dst,size,phase,score,threshold,int(flag),int(alert),elapsed,'UNVALIDATED'])
            if scored<=3 or scored%25==0:out.flush();featout.flush();print('rows=%d score=%.3f threshold=%.3f flagged=%s alert=%s'%(scored,score,threshold,flag,alert),flush=True)
    except KeyboardInterrupt:print('\nStopping.',file=sys.stderr)
    finally:
        capture_stats=None
        if sock:
            try:
                val=sock.getsockopt(263,6,8) # SOL_PACKET, PACKET_STATISTICS
                received,dropped=struct.unpack('II',val); capture_stats={'socket_packets':received,'socket_drops':dropped}
            except OSError: pass
            sock.close()
        elif stream: stream.close()
        report={'feature_compatibility':'UNVALIDATED','input_records':total,'eligible_packets_both_directions':valid,'scored_source_packets':scored,'flagged_rows':flags,'alert_episodes':alerts,'capture_socket_statistics':capture_stats,'mean_extraction_and_score_ms':float(np.mean(metrics)) if metrics else None,'p99_extraction_and_score_ms':float(np.percentile(metrics,99)) if metrics else None,'note':'Processing times only for scored packets; full packet capture, background CPU, CSV output and network impact require separate measurement.'}
        with open(a.summary,'w') as f:json.dump(report,f,indent=2)
        print(json.dumps(report,indent=2))
if __name__=='__main__':main()
