"""Raster observations. Planners receive only occupied cells and semantic labels."""
from dataclasses import dataclass, replace

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .geometry import HALF_WIDTH, HARD

FREE, L, H, UNKNOWN = 0, 1, 7, 255
RESOLUTIONS = (.1,.2,.4)


def index_floor(values):
    return np.floor(np.asarray(values)+1e-10).astype(int)


def rectangle_runs(mask, x, y, res):
    """Merge equal column runs to reconstruct the exact union of occupied grid cells."""
    result = []
    active = {}
    for i in range(mask.shape[0]+1):
        spans = set()
        if i<mask.shape[0]:
            edges = np.flatnonzero(np.diff(np.r_[False,mask[i],False]))
            spans = set(zip(edges[:: 2], edges[1:: 2]))
        for a,b in active.keys()-spans:
            j=active.pop((a,b))
            right=x[i] if i<len(x) else x[-1]+res
            result.append((x[j],y[a],right,y[b-1]+res))
        for span in spans-active.keys():
            active[span]=i
    return np.asarray(result,dtype=float).reshape(-1,4)


@dataclass
class ObservedMap:
    grid: np.ndarray
    res: float
    origin: tuple
    x: np.ndarray
    y: np.ndarray
    limits: np.ndarray
    labels: np.ndarray
    side_polygons: tuple
    occupied: object
    side_rectangles: tuple
    rectangles: np.ndarray
    visible_end: float = np.inf

    def restrict(self, visible_end):
        if visible_end>=self.x[-1]+self.res-1e-9:
            return self
        y1,y2=self.y[0],self.y[-1]+self.res
        unknown=np.array([[visible_end,y1,self.x[-1]+self.res,y2]])
        groups=[]
        for group in self.side_rectangles:
            known=group[group[:,0]<visible_end].copy()
            known[:,2]=np.minimum(known[:,2],visible_end)
            groups.append(np.vstack((known,unknown)))
        return replace(self,side_rectangles=tuple(groups),rectangles=np.vstack(groups),visible_end=visible_end)

    def section(self, longitudinal):
        i=index_floor((np.asarray(longitudinal)-self.x[0])/self.res)
        if (np.any(np.asarray(longitudinal)>=self.visible_end) or
                np.any((i<0)|(i>=len(self.x))) or not np.isfinite(self.limits[i]).all()):
            raise ValueError('Closed or unobserved cross-section')
        return self.limits[i],self.labels[i]

    def first_closure(self, start, finish, required_width=2*(HALF_WIDTH+HARD)):
        bad=(~np.isfinite(self.limits).all(axis=1) |
             (self.limits[:,1]-self.limits[:,0]<required_width-1e-9))
        hit=self.x[bad & (self.x+self.res>start+1e-9) & (self.x<min(finish,self.visible_end)-1e-9)]
        if len(hit):
            return float(max(start,hit[0]))
        end=min(self.visible_end,self.x[-1]+self.res)
        if finish > end+1e-9:
            return float(max(start,end))
        return None


def rasterize(layout, res, origin):
    if res not in RESOLUTIONS or tuple(origin) not in ((0.,0.),(res/2,res/2)):
        raise ValueError('Use a frozen resolution and aligned or half-cell grid origin')
    ox,oy=origin
    x=ox+res*np.arange(np.floor((-2.-ox)/res),np.ceil((65.-ox)/res))
    y=oy+res*np.arange(np.floor((-6.-oy)/res),np.ceil((6.-oy)/res))
    grid=np.zeros((len(x),len(y)),np.uint8)
    road_left,road_right=layout['road_left_y_m'],layout['road_right_y_m']
    # Any cell overlapping exterior has a conservative occupied/unknown label.
    grid[:,(y<road_right-1e-9)|(y+res>road_left+1e-9)]=UNKNOWN
    for row in sorted(layout['obstacles'],key=lambda r:r['tag']=='H'):
        p=Polygon(row['vertices'])
        a,b,c,d=p.bounds
        ii=np.flatnonzero((x<c-1e-9)&(x+res>a+1e-9))
        jj=np.flatnonzero((y<d-1e-9)&(y+res>b+1e-9))
        tag=H if row['tag']=='H' else L
        if p.equals(box(a,b,c,d)):
            grid[np.ix_(ii,jj)]=tag
        else:
            for i in ii:
                for j in jj:
                    if p.intersection(box(x[i],y[j],x[i]+res,y[j]+res)).area>1e-12:
                        grid[i,j]=tag
    return observed(grid,res,origin,x,y)


def observed(grid,res,origin,x,y):
    limits=np.full((len(x),2),np.nan)
    labels=np.zeros((len(x),2),np.uint8)
    sides=[np.zeros_like(grid,dtype=bool),np.zeros_like(grid,dtype=bool)]
    for i,col in enumerate(grid):
        cells=np.flatnonzero(col==FREE)
        if len(cells) and cells[-1]-cells[0]+1==len(cells):
            lo,hi=cells[0],cells[-1]
            limits[i]=[y[lo],y[hi]+res]
            labels[i]=[col[lo-1] if lo else UNKNOWN,col[hi+1] if hi+1<len(y) else UNKNOWN]
            sides[0][i,:lo]=True
            sides[1][i,hi+1:]=True
        else:
            # Disconnected or unobserved corridors are unavailable to the local planner.
            sides[0][i]=True
            sides[1][i]=True
    rects=tuple(rectangle_runs(mask,x,y,res) for mask in sides)
    side_polygons=tuple(unary_union([box(*r) for r in group]) for group in rects)
    return ObservedMap(grid,res,origin,x,y,limits,labels,side_polygons,unary_union(side_polygons),
                       rects,np.concatenate(rects))
