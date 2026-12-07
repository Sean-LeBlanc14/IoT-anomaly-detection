#dependency-free experimental packet feature extractor.
import math

DECAYS = (('5', 5.0), ('0.01', 0.01))

class Moments:
    def __init__(self, decay):
        self.decay=decay;self.weight=0.0;self.total=0.0;self.squares=0.0;self.timestamp=None
    def advance(self,t):
        if self.timestamp is not None:
            if t < self.timestamp: raise ValueError('Packet timestamps must be nondecreasing')
            f=2.0**(-self.decay*(t-self.timestamp));self.weight*=f;self.total*=f;self.squares*=f
        self.timestamp=t
    def insert(self,value,t):
        self.advance(t);self.weight+=1.0;self.total+=value;self.squares+=value*value
    def values(self):
        if self.weight<=1e-300:return (0.0,0.0,0.0)
        mean=self.total/self.weight;variance=max(0.0,self.squares/self.weight-mean*mean)
        return self.weight,mean,variance

class Pair:
    """Experimental reverse-direction summary with decayed residual products."""
    def __init__(self,decay):
        self.decay=decay;self.endpoints=(Moments(decay),Moments(decay));self.cross=0.0;self.cross_weight=0.0;self.last_residual=[0.0,0.0];self.timestamp=None
    def update(self,direction,value,t):
        a=self.endpoints[direction];b=self.endpoints[1-direction]
        b.advance(t);a.insert(value,t)
        if self.timestamp is not None:
            f=2.0**(-self.decay*(t-self.timestamp));self.cross*=f;self.cross_weight*=f;self.last_residual[direction]*=f
        self.timestamp=t
        residual=value-a.values()[1];self.cross+=residual*self.last_residual[1-direction];self.cross_weight+=1.0;self.last_residual[direction]=residual
        w,mean,var=a.values();_,mean2,var2=b.values()
        covariance=self.cross/self.cross_weight if self.cross_weight else 0.0
        denom=math.sqrt(var*var2);correlation=covariance/denom if denom else 0.0
        return {'weight':w,'mean':mean,'std':math.sqrt(var),'magnitude':math.hypot(mean,mean2),'radius':math.hypot(var,var2),'covariance':covariance,'pcc':correlation}

class Extractor:
    def __init__(self,max_states=8192):
        self.max_states=max_states;self.host={};self.mac={};self.jitter={};self.hh={};self.sockets={};self.previous={}
    def _get(self,db,key,factory):
        if key not in db:
            if sum(map(len,(self.host,self.mac,self.jitter,self.hh,self.sockets)))>=self.max_states:raise RuntimeError('Feature state limit reached; stopped instead of silently evicting history')
            db[key]=factory()
        return db[key]
    def _moment(self,db,key,tag,decay,value,t):
        m=self._get(db,(key,tag),lambda:Moments(decay));m.insert(value,t);return m.values()
    def _pair(self,db,source,dest,tag,decay,value,t):
        # Tuple keys preserve address/port boundaries and avoid concatenation collisions.
        endpoints=tuple(sorted((source,dest)));side=0 if source==endpoints[0] else 1
        pair=self._get(db,(endpoints,tag),lambda:Pair(decay));return pair.update(side,value,t)
    def update(self,smac,dmac,src,sp,dst,dp,size,t):
        if src==dst:raise ValueError('Same source and destination IP is not supported in this lab')
        out={};jkey=(src,dst);last=self.previous.get(jkey);delta=max(0.0,t-last) if last is not None else 0.0
        self.previous[jkey]=t
        for tag,decay in DECAYS:
            for group,db,key,value in [('MI_dir',self.mac,(smac,src),size),('H',self.host,src,size),('HH_jit',self.jitter,jkey,delta)]:
                values=self._moment(db,key,tag,decay,float(value),t)
                for name,val in zip(('weight','mean','variance'),values):out[f'{group}_L{tag}_{name}']=val
            groups=[('HH',self.hh,(src,),(dst,)),('HpHp',self.sockets,(src,sp),(dst,dp))]
            for group,db,left,right in groups:
                values=self._pair(db,left,right,tag,decay,float(size),t)
                for name,val in values.items():out[f'{group}_L{tag}_{name}']=val
        if len(out)!=46 or any(not math.isfinite(v) for v in out.values()):raise ValueError('Invalid 46-feature vector')
        return out
