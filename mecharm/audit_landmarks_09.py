import json,numpy as np,cv2
from pathlib import Path
C=[[0.03080486,0.99685139,0.07306413,-39.29581687],[-0.99914027,0.02868151,0.02993493,0.0],[0.02774509,-0.07392346,0.99687789,42.72983473],[0,0,0,1]]
import argparse
ap=argparse.ArgumentParser(description="Archived tabletop feature audit; no hardware I/O.")
ap.add_argument("outputs",type=Path)
ap.add_argument("destination",type=Path)
args=ap.parse_args()
p=args.outputs/'dots_aba_y_20261215_145030'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
A=read(p/'observations.json')['samples'][0]; B=read(p/'B_stopped_readback.json')
ja=read(p/'A0/frame_0002.json'); jb=read(p/'B_stopped_diagnostic/frame_0002.json')
def M(pose):
 a,b,c=np.radians(pose[3:]); x=lambda t:(np.cos(t), np.sin(t))
 ca,sa=x(a); cb,sb=x(b); cc,sc=x(c)
 R=np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]])@np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])@np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
 H=np.eye(4); H[:3,:3]=R; H[:3,3]=pose[:3];return H@C
ma=M(A['actual_flange_pose']);mb=M(B['flange'])
xyz=lambda m,q:(m@np.r_[q,1])[:3]
intr=jb['intrinsics']; project=lambda q:np.array([intr['fx']*q[0]/q[2]+intr['ppx'],intr['fy']*q[1]/q[2]+intr['ppy']])

def load(folder,index=2,bottom=180):
 f=folder/f'frame_{index:04d}'
 j=read(f.with_suffix('.json'))
 im=cv2.imread(str(f)+'_rgb.png')
 depth=cv2.imread(str(f)+'_depth.png',cv2.IMREAD_UNCHANGED)
 gs=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 mask=np.zeros(gs.shape,np.uint8); mask[28:bottom,34:-34]=255
 # Remove color-based LEGO candidates, conservative dilation; lower arm/table edge excluded.
 hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
 yellow=cv2.inRange(hsv,(8,65,60),(45,255,255))
 mask[cv2.dilate(yellow,np.ones((29,29),np.uint8))>0]=0
 if j.get('target'):
  contour=np.zeros_like(mask); cv2.fillPoly(contour,[np.array(j['target']['contour'],np.int32)],255)
  mask[cv2.dilate(contour,np.ones((29,29),np.uint8))>0]=0
 return j,im,depth,gs,mask
def patch(im,xy):
 return cv2.getRectSubPix(im,(13,13),tuple(map(float,xy))).astype(float).ravel()
def dot(a,b):
 a=a-a.mean(); b=b-b.mean(); den=np.linalg.norm(a)*np.linalg.norm(b)
 return a@b/den if den>1e-6 else 0.0
def dept(j,d,xy):
 x,y=np.rint(xy).astype(int); z=d[y-3:y+4,x-3:x+4]; z=z[z>0]
 if len(z)<42: return None
 if np.percentile(z,90)-np.percentile(z,10)>5: return None
 return float(np.median(z)*j['depth_units_m']*1000)
def coords(j,xy,z):
 i=j['intrinsics']; return np.array([(xy[0]-i['ppx'])*z/i['fx'],(xy[1]-i['ppy'])*z/i['fy'],z])
def uv(j,q):
 i=j['intrinsics']; return np.array([q[0]*i['fx']/q[2]+i['ppx'],q[1]*i['fy']/q[2]+i['ppy']])
def track(fr0,fr1,T0,T1):
 j0,im0,d0,g0,m0=fr0; j1,im1,d1,g1,m1=fr1
 pts=cv2.goodFeaturesToTrack(g0,60,.006,20,mask=m0,blockSize=7)
 cts=dict(seed=0,forward_backward=0,inside_arrival_roi=0,patch=0,depth=0)
 if pts is None:return cts,[]
 cts['seed']=len(pts)
 opts=dict(winSize=(23,23),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,.01))
 ps,st,_=cv2.calcOpticalFlowPyrLK(g0,g1,pts,None,**opts)
 qs,st2,_=cv2.calcOpticalFlowPyrLK(g1,g0,ps,None,**opts)
 tracks=[]
 for q,x,y,ok,ok2 in zip(qs[:,0],pts[:,0],ps[:,0],st[:,0],st2[:,0]):
  if not ok or not ok2 or np.linalg.norm(q-x)>.6:continue
  cts['forward_backward']+=1
  u,v=np.rint(y).astype(int)
  if u<0 or v<0 or u>=m1.shape[1] or v>=m1.shape[0] or not m1[v,u]:continue
  cts['inside_arrival_roi']+=1
  px,py=patch(g0,x),patch(g1,y)
  similarity=float(dot(px,py))
  if min(px.std(),py.std()) < 3 or similarity < .84:continue
  cts['patch']+=1
  za,zb=dept(j0,d0,x),dept(j1,d1,y)
  if za is None or zb is None:continue
  cts['depth']+=1
  c0,c1=coords(j0,x,za),coords(j1,y,zb)
  a=xyz(T0,c0); b=xyz(T1,c1); predicted=uv(j1,xyz(np.linalg.inv(T1),a))
  tracks.append(dict(source_pixel=x.tolist(),observed_pixel=y.tolist(),predicted_pixel=predicted.tolist(),
     observed_minus_predicted_px=(y-predicted).tolist(),observed_minus_predicted_base_mm=(b-a).tolist(),
     source_depth_mm=za,observed_depth_mm=zb,patch_ncc=similarity,flow_roundtrip_px=float(np.linalg.norm(q-x))))
 return cts,tracks
def analyze():
 f0=load(p/'A0');f1=load(p/'B_stopped_diagnostic')
 cts,rs=track(f0,f1,ma,mb)
 old=p.parent/'20261214_camera_geometry_03'; ob=read(old/'observations.json')
 older=[]
 ref=next(s for s in ob['samples'] if s['directory']=='view_00')
 for sample in ob['samples']:
  name=sample['directory']
  if name=='view_00': continue
  if sample.get('actual_flange_pose') is None:
   older.append({'pose':name,'status':'missing_pose'}); continue
  c,rr=track(load(old/'view_00'),load(old/name),M(ref['actual_flange_pose']),M(sample['actual_flange_pose']))
  older.append({'pose':name,'stage_counts':c,'tracks':rr})
 return cts,rs,older,f0,f1

def repeats(folder,index,xy,bottom):
 ref=load(folder,index,bottom)[3]
 x,y=np.rint(xy).astype(int); kernel=ref[y-6:y+7,x-6:x+7]
 repeats=[]
 for i in range(1,8):
  if i==index:continue
  _,_,_,g,mask=load(folder,i,bottom)
  zone=g[y-11:y+12,x-11:x+12]
  if zone.shape!=(23,23) or not mask[y,x]: continue
  z=cv2.matchTemplate(zone,kernel,cv2.TM_CCOEFF_NORMED)
  _,peak,_,at=cv2.minMaxLoc(z)
  repeats.append({'frame':i,'ncc':float(peak),'offset_px':[at[0]-5,at[1]-5],
                  'pass':bool(peak>=.84 and max(abs(at[0]-5),abs(at[1]-5))<=2)})
 return repeats
cts,rs,older,f0,f1=analyze()
data={'note':'Diagnostic candidates only. No tracks were selected by lowest residual.',
  'old_session_same_frame_2':older,'ab_cross_pose':[],'same_pose_controls':[]}
for bottom in [180,345]:
 for i in range(1,8):
  c,t=track(load(p/'A0',i,bottom),load(p/'B_stopped_diagnostic',i,bottom),ma,mb)
  for pair in t:
   pair['source_repeat']=repeats(p/'A0',i,pair['source_pixel'],bottom)
   pair['arrival_repeat']=repeats(p/'B_stopped_diagnostic',i,pair['observed_pixel'],bottom)
  data['ab_cross_pose'].append({'frame':i,'roi_y_max':bottom,'stage_counts':c,'tracks':t})
 for nm,T in [('A0',ma),('B_stopped_diagnostic',mb)]:
  c,t=track(load(p/nm,1,bottom),load(p/nm,2,bottom),T,T)
  data['same_pose_controls'].append({'pose':nm,'roi_y_max':bottom,'stage_counts':c,'tracks':t})
args.destination.mkdir(exist_ok=False)
(args.destination/'landmarks_09.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
for a in data['ab_cross_pose']:
 for t in a['tracks']:
  print(a['roi_y_max'],a['frame'],np.round(t['observed_minus_predicted_px'],3),
    'repeat A',sum(k['pass'] for k in t['source_repeat']),len(t['source_repeat']),
    'B',sum(k['pass'] for k in t['arrival_repeat']),len(t['arrival_repeat']))
