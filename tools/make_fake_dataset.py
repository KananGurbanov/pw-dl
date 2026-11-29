"""FAKE photos for testing the pipeline code only (tools/selftest.sh). NEVER use as project data.

Usage: python tools/make_fake_dataset.py <root>/data/raw     (refuses to write into this project's data/ folder)
"""
import sys, numpy as np, cv2
from pathlib import Path
root = Path(sys.argv[1]).resolve(); rng = np.random.default_rng(0)
if Path(__file__).resolve().parents[1] in root.parents or not root.parts[-2:] == ("data", "raw"):
    sys.exit("Refusing: give a path ending in data/raw OUTSIDE this project (e.g. a temp folder).")
papers = [(245,245,240),(150,235,250),(170,240,180)]   # BGR: white, yellow, green
pens = [(20,20,20),(140,40,20),(30,30,160)]
def wobble(pts, amt):
    out=[]
    for a,b in zip(pts, np.roll(pts,-1,0)):
        for t in np.linspace(0,1,12,endpoint=False):
            out.append(a+(b-a)*t+rng.normal(0,amt,2))
    return np.array(out)
def shape_pts(cls, c, r, rot):
    if cls=="circle":
        t=np.linspace(0,2*np.pi,60,endpoint=False); p=np.c_[np.cos(t)*r*rng.uniform(.85,1.15),np.sin(t)*r]
    elif cls=="square": p=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*r*0.8
    elif cls=="triangle": p=np.array([[0,-1],[0.95,0.75],[-0.95,0.75]])*r
    else:
        t=np.arange(10)*np.pi/5-np.pi/2; rr=np.where(np.arange(10)%2==0,r,r*0.42); p=np.c_[np.cos(t)*rr,np.sin(t)*rr]
    R=np.array([[np.cos(rot),-np.sin(rot)],[np.sin(rot),np.cos(rot)]]); return p@R.T+c
sizes={1:32,2:32,3:13,4:13}   # same session plan as CAPTURE_PLAN.md
for cls in ["circle","square","triangle","star"]:
    (root/cls).mkdir(parents=True,exist_ok=True); k=0
    for s,n in sizes.items():
        paper=np.array(papers[s%3]); pen=pens[(s+1)%3]
        for i in range(n):
            k+=1; H,W=900,1200
            img=np.ones((H,W,3),np.float32)*paper
            g=np.linspace(rng.uniform(.75,.9),1.05,W)[None,:,None]; img*=g
            r=rng.uniform(120,300); c=np.array([W/2+rng.uniform(-200,200),H/2+rng.uniform(-100,100)])
            p=wobble(shape_pts(cls,c,r,np.deg2rad(rng.uniform(-12,12))), r*0.015)
            img=np.clip(img,0,255).astype(np.uint8)
            cv2.polylines(img,[p.astype(np.int32)],True,pen,int(rng.integers(3,12)),cv2.LINE_AA)
            img=np.clip(img+rng.normal(0,4,img.shape),0,255).astype(np.uint8)
            if rng.random()<0.05: img=cv2.GaussianBlur(img,(0,0),6)
            cv2.imwrite(str(root/cls/f"s{s}_{cls}_{k:02d}.jpg"),img,[cv2.IMWRITE_JPEG_QUALITY,85])
# one exact duplicate to test detection
import shutil; shutil.copy(root/"star"/"s1_star_01.jpg", root/"star"/"s1_star_99.jpg")
print("done")
