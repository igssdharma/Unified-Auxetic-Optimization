import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
L12,h34,h5,h6 = 8.0,16.0,12.0,4.0
nd={1:(-L12,0),2:(L12,0),3:(-L12,h34),4:(L12,h34),5:(0,h5),6:(0,h6)}
EDGES=[(1,6),(6,2),(2,4),(4,5),(5,3),(3,1)]
NC={1:"#1f77b4",2:"#ff7f0e",3:"#2ca02c",4:"#d62728",5:"#9467bd",6:"#8c564b"}
DC="#333333"
fig,ax=plt.subplots(figsize=(6.4,5.8))
def ext_h(y,x0,x1): ax.plot([x0,x1],[y,y],ls=":",color=DC,lw=1.1,zorder=2)
def ext_v(x,y0,y1): ax.plot([x,x],[y0,y1],ls=":",color=DC,lw=1.1,zorder=2)
for a,b in EDGES:
    ax.plot([nd[a][0],nd[b][0]],[nd[a][1],nd[b][1]],"k-",lw=3.4,solid_capstyle="round",zorder=3)
LBL={1:(-3,-9,"right","top"),2:(3,-9,"left","top"),3:(-3,9,"right","bottom"),4:(3,9,"left","bottom"),5:(0,11,"center","bottom"),6:(0,11,"center","bottom")}
for n,(x,y) in nd.items():
    ax.plot(x,y,"o",color=NC[n],ms=12,mec="k",mew=0.7,zorder=5)
    dx,dy,ha,va=LBL[n]; ax.annotate(str(n),(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=14,color=NC[n],fontweight="bold",ha=ha,va=va,zorder=6)
def clbl(x,y,letter,subs,bax,suffix=None):
    ch=[TextArea(letter,textprops=dict(color=DC,fontsize=17,fontstyle='italic',fontweight='bold',fontfamily='serif'))]
    for d in subs:
        ch.append(TextArea(d,textprops=dict(color=NC[int(d)],fontsize=12,fontweight='bold')))
    if suffix: ch.append(TextArea(suffix,textprops=dict(color=DC,fontsize=15)))
    box=HPacker(children=ch,align="bottom",pad=0,sep=0.6)
    ax.add_artist(AnnotationBbox(box,(x,y),frameon=False,box_alignment=(bax,0.5),zorder=8))
def dv(x,y0,y1,letter,subs,s):
    ax.annotate('',xy=(x,y1),xytext=(x,y0),arrowprops=dict(arrowstyle='<->',color=DC,lw=1.5))
    clbl(x+1.0*s,(y0+y1)/2,letter,subs,0.0 if s>0 else 1.0)
def dh(y,x0,x1,letter,subs):
    ax.annotate('',xy=(x1,y),xytext=(x0,y),arrowprops=dict(arrowstyle='<->',color=DC,lw=1.5))
    clbl((x0+x1)/2,y-0.9,letter,subs,0.5)
# extension lines
ext_h(h34,-L12,-L12-1.4); ext_h(0,-L12,-L12-1.4)      # h34 -> nodes 3,1
ext_h(h5,0,L12+1.4); ext_h(0,L12,L12+1.4)             # h5  -> node 5, base
ext_v(0,0,-2.0); ext_v(L12,0,-2.0)                    # L12 -> nodes (center, 2)
dv(-L12-1.4,0,h34,"h",["3","4"],-1)
dv(L12+1.4,0,h5,"h",["5"],1)
ax.annotate('',xy=(0,h6-0.45),xytext=(0,0),arrowprops=dict(arrowstyle='<->',color=DC,lw=1.5)); clbl(1.0,h6/2,"h",["6"],0.0)
dh(-2.0,0,L12,"L",["1","2"])
ax.set_aspect("equal"); ax.set_xlim(-14.5,14.5); ax.set_ylim(-4,20)
ax.grid(True,linestyle="--",alpha=0.45); ax.tick_params(labelsize=14)
ax.set_xticks([-10,0,10]); ax.set_yticks([0,5,10,15])
ax.set_title("Unit-cell parameterization",fontsize=13,fontweight="bold",pad=5)
fig.savefig("param_def.png",dpi=300,bbox_inches="tight",facecolor="white")
print("RH saved")
