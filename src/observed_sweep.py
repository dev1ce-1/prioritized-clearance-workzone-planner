"""CPU-certified clearance against occupied raster rectangles.

Only planning observations use these kernels. The continuous truth referee
remains in geometry.py and continues to use GEOS/Shapely.
"""
import numpy as np
from numba import njit

from .geometry import BODY, CERT, HARD, PAD


@njit(cache=True)
def box_gap2(a0,a1,b0,b1,r):
    dx=max(r[0]-b0,a0-r[2],0.)
    dy=max(r[1]-b1,a1-r[3],0.)
    return dx*dx+dy*dy


@njit(cache=True)
def bounds(p,n):
    a0=b0=p[0,0]
    a1=b1=p[0,1]
    for i in range(1,n):
        a0=min(a0,p[i,0])
        a1=min(a1,p[i,1])
        b0=max(b0,p[i,0])
        b1=max(b1,p[i,1])
    return a0,a1,b0,b1


@njit(cache=True)
def polygon_gap(p,n,rects):
    """Exact Euclidean distance of a convex CCW polygon to a union of boxes."""
    best=np.inf
    a0,a1,b0,b1=bounds(p,n)
    for r in rects:
        axis_gap=box_gap2(a0,a1,b0,b1,r)
        if axis_gap>=best:
            continue
        split=axis_gap>0.
        if not split:
            for i in range(n):
                j=(i+1)%n
                dx=p[j,0]-p[i,0]
                dy=p[j,1]-p[i,1]
                xx=r[0] if dy>0. else r[2]
                yy=r[3] if dx>0. else r[1]
                if dx*(yy-p[i,1])-dy*(xx-p[i,0])<0.:
                    split=True
                    break
            if not split:
                return 0.
        for i in range(n):
            px,py=p[i,0],p[i,1]
            dx=max(r[0]-px,px-r[2],0.)
            dy=max(r[1]-py,py-r[3],0.)
            best=min(best,dx*dx+dy*dy)
            j=(i+1)%n
            vx,vy=p[j,0]-px,p[j,1]-py
            norm=vx*vx+vy*vy
            if norm==0.:
                continue
            for corner in range(4):
                qx=(r[0] if corner<2 else r[2])-px
                qy=(r[1] if corner%2==0 else r[3])-py
                t=max(0.,min(1.,(qx*vx+qy*vy)/norm))
                dx=qx-t*vx
                dy=qy-t*vy
                best=min(best,dx*dx+dy*dy)
    return np.sqrt(best)


@njit(cache=True)
def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


@njit(cache=True)
def hull_pair(p,q):
    pts=np.empty((8,2))
    pts[:4]=p
    pts[4:]=q
    for i in range(1,8):
        x,y=pts[i]
        j=i-1
        while j>=0 and (pts[j,0]>x or (pts[j,0]==x and pts[j,1]>y)):
            pts[j+1]=pts[j]
            j-=1
        pts[j+1,0],pts[j+1,1]=x,y
    hull=np.empty((16,2))
    n=0
    for i in range(8):
        while n>=2 and cross(hull[n-2],hull[n-1],pts[i])<=0.:
            n-=1
        hull[n]=pts[i]
        n+=1
    turn=n+1
    for i in range(6,-1,-1):
        while n>=turn and cross(hull[n-2],hull[n-1],pts[i])<=0.:
            n-=1
        hull[n]=pts[i]
        n+=1
    return hull,n-1


@njit(cache=True)
def shape(x,y,c,s):
    a=np.empty((4,2))
    for i in range(4):
        a[i,0]=x+BODY[i,0]*c-BODY[i,1]*s
        a[i,1]=y+BODY[i,0]*s+BODY[i,1]*c
    return a


@njit(cache=True)
def path_shape(s,i,stations,states,jerks):
    u=s-stations[i]
    l,p,a=states[i]
    j=jerks[i]
    y=l+u*(p+u*(a/2.+u*j/6.))
    slope=p+u*(a+u*j/2.)
    c=1./np.sqrt(1.+slope*slope)
    return shape(s,y,c,slope*c)


@njit(cache=True)
def certify_path(stations,states,jerks,first,second,rect_r,rect_l):
    n=len(stations)
    low=np.full((n,2),np.inf)
    high=low.copy()
    num=(n-1)*6
    ends=np.empty((num+1,4,2))
    xy=np.empty(num+1)
    distances=np.empty((num+1,2))
    for k in range(num+1):
        i=min(k//6,n-2)
        xy[k]=stations[-1] if k==num else stations[i]+(stations[i+1]-stations[i])*((k%6)/6.)
        ends[k]=path_shape(xy[k],i,stations,states,jerks)
        distances[k,0]=polygon_gap(ends[k],4,rect_r)
        distances[k,1]=polygon_gap(ends[k],4,rect_l)
    for k in range(num):
        owner=(k+3)//6
        for j in range(2):
            high[owner,j]=min(high[owner,j],distances[k,j],distances[k+1,j])
    stack=np.empty((14,3))
    for k in range(num):
        i=k//6
        owner=(k+3)//6
        a,b=xy[k],xy[k+1]
        proxy_r=max(0.,min(distances[k,0],distances[k+1,0])-first[i]*(b-a)/2.-PAD)
        proxy_l=max(0.,min(distances[k,1],distances[k+1,1])-first[i]*(b-a)/2.-PAD)
        if proxy_r>=min(high[owner,0],HARD)-CERT and proxy_l>=min(high[owner,1],HARD)-CERT:
            low[owner,0]=min(low[owner,0],proxy_r)
            low[owner,1]=min(low[owner,1],proxy_l)
            continue
        stack[0,0],stack[0,1],stack[0,2]=a,b,0
        ptr=1
        while ptr:
            ptr-=1
            a,b,depth=stack[ptr]
            p=path_shape(a,i,stations,states,jerks)
            q=path_shape(b,i,stations,states,jerks)
            hull,z=hull_pair(p,q)
            pad=second[i]*(b-a)**2/8.+PAD
            br=max(0.,polygon_gap(hull,z,rect_r)-pad)
            bl=max(0.,polygon_gap(hull,z,rect_l)-pad)
            if depth>=12 or (br>=min(high[owner,0],HARD)-CERT and bl>=min(high[owner,1],HARD)-CERT):
                low[owner,0]=min(low[owner,0],br)
                low[owner,1]=min(low[owner,1],bl)
                continue
            mid=(a+b)/2.
            cm=path_shape(mid,i,stations,states,jerks)
            high[owner,0]=min(high[owner,0],polygon_gap(cm,4,rect_r))
            high[owner,1]=min(high[owner,1],polygon_gap(cm,4,rect_l))
            stack[ptr,0],stack[ptr,1],stack[ptr,2]=a,mid,depth+1
            stack[ptr+1,0],stack[ptr+1,1],stack[ptr+1,2]=mid,b,depth+1
            ptr+=2
    return low,high


@njit(cache=True)
def arc_shape(x,y,yaw,k,s):
    t=k*s
    mid=t/2.
    d=s if abs(mid)<1e-15 else s*np.sin(mid)/mid
    h=yaw+t
    return shape(x+d*np.cos(yaw+mid),y+d*np.sin(yaw+mid),np.cos(h),np.sin(h))


@njit(cache=True)
def certified_arc_hard(x,y,yaw,k,length,second,rects):
    stack=np.empty((20,3))
    stack[0,0],stack[0,1],stack[0,2]=0.,length,0.
    ptr=1
    while ptr:
        ptr-=1
        a,b,depth=stack[ptr]
        p,q=arc_shape(x,y,yaw,k,a),arc_shape(x,y,yaw,k,b)
        pad=second*(b-a)**2/8.+PAD
        if min(polygon_gap(p,4,rects),polygon_gap(q,4,rects)) < HARD-CERT:
            return False
        hull,n=hull_pair(p,q)
        if polygon_gap(hull,n,rects)-pad>=HARD-CERT:
            continue
        if depth>=18 or b==a:
            return False
        mid=(a+b)/2.
        stack[ptr,0],stack[ptr,1],stack[ptr,2]=a,mid,depth+1
        stack[ptr+1,0],stack[ptr+1,1],stack[ptr+1,2]=mid,b,depth+1
        ptr+=2
    return True


def path_observed_clearance(path,observation):
    first,second=path.segment_bounds()
    return certify_path(path.stations,path.states,path.jerk,first,second,*observation.side_rectangles)


def arc_observed_safe(arc,observation):
    p=arc.start
    return certified_arc_hard(p.x,p.y,p.yaw,arc.curvature,arc.length,arc.second_bound,observation.rectangles)


def warm_kernels():
    station=np.array([0.,.5])
    states=np.zeros((2,3))
    bent=np.array([[1.,2.,3.,4.]])
    certify_path(station,states,np.zeros(1),np.ones(1),np.zeros(1),bent,bent)
    certified_arc_hard(0.,0.,0.,0.,.1,0.,bent)
