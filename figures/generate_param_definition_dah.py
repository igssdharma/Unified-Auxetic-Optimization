import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
L12,h34,h5,h6 = 8.0,0.0,15.0,4.0
nd={1:(-L12,0),2:(L12,0),3:(-L12,h34),4:(L12,h34),5:(0,h5),6:(0,h6)}
EDGES=[(1,6),(6,2),(2,4),(4,5),(5,3),(3,1)]
NC={1:"#1f77b4",2:"#ff7f0e",3:"#2ca02c",4:"#d62728",5:"#9467bd",6:"#8c564b"}
DC="#333333"
fig,ax=plt.subplots(figsize=(6.4,5.8))
def ext_h(y,x0,x1): ax.plot([x0,x1],[y,y],ls=":",color=DC,lw=1.1,zorder=2)
def ext_v(x,y0,y1): ax.plot([x,x],[y0,y1],ls=":",color=DC,lw=1.1,zorder=2)
for a,b in EDGES:
    ax.plot([nd[a][0],nd[b][0]],[nd[a][1],nd[b][1]],"k-",lw=3.4,solid_capstyle="round",zorder=3)
ax.plot(-L12,0,"o",color=NC[1],ms=13,mec="k",mew=0.7,zorder=5)
ax.plot(-L12,0,"o",mfc="none",mec=NC[3],mew=2.6,ms=20,zorder=6)
ax.plot( L12,0,"o",color=NC[2],ms=13,mec="k",mew=0.7,zorder=5)
ax.plot( L12,0,"o",mfc="none",mec=NC[4],mew=2.6,ms=20,zorder=6)
ax.plot(0,h5,"o",color=NC[5],ms=13,mec="k",mew=0.7,zorder=5)
ax.plot(0,h6,"o",color=NC[6],ms=13,mec="k",mew=0.7,zorder=5)
LBL={1:(-2,-11,"right","top",NC[1]),3:(-13,3,"right","center",NC[3]),
     2:(2,-11,"left","top",NC[2]),4:(13,3,"left","center",NC[4]),
     5:(0,11,"center","bottom",NC[5]),6:(0,11,"center","bottom",NC[6])}
for n,(dx,dy,ha,va,c) in LBL.items():
    x,y=nd[n]; ax.annotate(str(n),(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=14,color=c,fontweight="bold",ha=ha,va=va,zorder=7)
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
ext_h(h5,0,L12+1.4); ext_h(0,L12,L12+1.4)     # h5 -> node 5, base
ext_v(0,0,-2.0); ext_v(L12,0,-2.0)            # L12
dv(L12+1.4,0,h5,"h",["5"],1)
ax.annotate('',xy=(0,h6-0.45),xytext=(0,0),arrowprops=dict(arrowstyle='<->',color=DC,lw=1.5)); clbl(1.0,h6/2,"h",["6"],0.0)
dh(-2.0,0,L12,"L",["1","2"])
clbl(-13.0,-2.6,"h",["3","4"],0.0,suffix=" = 0")
ax.set_aspect("equal"); ax.set_xlim(-14.5,14.5); ax.set_ylim(-4,20)
ax.grid(True,linestyle="--",alpha=0.45); ax.tick_params(labelsize=14)
ax.set_xticks([-10,0,10]); ax.set_yticks([0,5,10,15])
ax.set_title("Unit-cell parameterization",fontsize=13,fontweight="bold",pad=5)
fig.savefig("dah_def.png",dpi=300,bbox_inches="tight",facecolor="white")
print("DAH saved")
