"""Known tangent-gradient recovery from factor VJPs, orthogonal coordinates."""
import numpy as np

def basis(a):
    u,s,v=np.linalg.svd(np.asarray(a,dtype=np.float64),full_matrices=False);keep=s>s[0]*1e-8 if s[0]>0 else np.zeros_like(s,dtype=bool)
    return u[:,keep],s[keep],v[keep]
def recover(a,b,ga,gb):
    u,sb,vb=basis(b);ua,sa,vt=basis(a);e=(vb@ga)/(2*sb[:,None]) if len(sb) else np.empty((0,a.shape[1]));gv=(gb@ua)/(2*sa[None,:]);f=gv-u@(u.T@gv);ga2=2*(b.T@u)@e;gb2=2*(u@(e@a.T)+f@(vt@a.T));err=np.square(ga2-ga).sum()+np.square(gb2-gb).sum();den=np.square(ga).sum()+np.square(gb).sum()
    return dict(E=e,F=f,U=u,Vt=vt,rank_A=len(sa),rank_B=len(sb),reconstruction_error_squared=float(err),factor_gradient_norm_squared=float(den))
def scalar_stats(plus,minus):
    pp=sum(np.square(a['E']).sum()+np.square(a['F']).sum() for a in plus);mm=sum(np.square(a['E']).sum()+np.square(a['F']).sum() for a in minus);pm=sum(np.sum(a['E']*b['E'])+np.sum(a['F']*b['F']) for a,b in zip(plus,minus));delta=sum(np.square(a['E']-b['E']).sum()+np.square(a['F']-b['F']).sum() for a,b in zip(plus,minus));pn=np.sqrt(pp);mn=np.sqrt(mm)
    return dict(contrast=float(np.sqrt(delta)/(pn+mn)),plus_norm=float(pn),minus_norm=float(mn),cosine=float(pm/(pn*mn)),gram=[float(pp),float(mm),float(pm)],aggregate_reconstruction_relative_error=float(np.sqrt(sum(a['reconstruction_error_squared'] for a in plus+minus)/sum(a['factor_gradient_norm_squared'] for a in plus+minus))))
def unpack(vector,meta):
    out={};offset=0
    for row in meta:
        n=int(np.prod(row['shape']));out[row['name']]=np.array(vector[offset:offset+n],dtype=np.float64).reshape(row['shape']);offset+=n
    assert offset==len(vector);return out
