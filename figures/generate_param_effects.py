import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
NC={1:"#1f77b4",2:"#ff7f0e",3:"#2ca02c",4:"#d62728",5:"#9467bd",6:"#8c564b"}
DC="#333333"; EDGES=[(1,6),(6,2),(2,4),(4,5),(5,3),(3,1)]
HLMAP={"h34":"#5fd0de","L12":"#ef8fc6","h5":"#ffe14d","h6":"#9bf03c"}        # cyan, magenta, yellow, neon-green
GHMAP={"h34":"#4fb8c7","L12":"#e07ab0","h5":"#e6c84d","h6":"#74c23a"}        # calm ghost tone
L12,h34,h5,h6=8.0,14.0,10.0,4.0
BASE={1:(-L12,0),2:(L12,0),3:(-L12,h34),4:(L12,h34),5:(0,h5),6:(0,h6)}
def perturbed(param):
    nd=dict(BASE)
    if param=="h34": nd[3]=(-L12,18.0); nd[4]=(L12,18.0)
    if param=="h5":  nd[5]=(0,14.5)
    if param=="h6":  nd[6]=(0,7.5)
    if param=="L12": nd[1]=(-10.5,0); nd[2]=(10.5,0); nd[3]=(-10.5,h34); nd[4]=(10.5,h34)
    return nd
AFFECT={"h34":[(2,4),(4,5),(5,3),(3,1)],"h5":[(4,5),(5,3)],"h6":[(1,6),(6,2)],"L12":EDGES}
MOVE={"h34":[3,4],"h5":[5],"h6":[6],"L12":[1,2,3,4]}
TPART={"h34":("h","34","  – re-entrant depth (nodes 3, 4)"),
       "h5":("h","5","  – apex height (node 5)"),
       "h6":("h","6","  – lower-node height (node 6)"),
       "L12":("L","12","  – cell half-width (nodes 1–4)")}
def title(ax,param):
    L,sub,desc=TPART[param]
    ch=[TextArea(L,textprops=dict(fontsize=18,fontweight='bold',fontstyle='italic',fontfamily='serif',color=DC)),
        TextArea(sub,textprops=dict(fontsize=12.5,fontweight='bold',color=DC)),
        TextArea(desc,textprops=dict(fontsize=15.5,color=DC))]
    box=HPacker(children=ch,align="bottom",pad=0,sep=0.5)
    ab=AnnotationBbox(box,(0.5,1.07),xycoords='axes fraction',frameon=False,box_alignment=(0.5,0.5),annotation_clip=False)
    ax.add_artist(ab)
def draw_panel(ax,param):
    nd=BASE; pe=perturbed(param)
    for a,b in AFFECT[param]:
        ax.plot([nd[a][0],nd[b][0]],[nd[a][1],nd[b][1]],"-",color=HLMAP[param],lw=13,solid_capstyle="round",alpha=0.95,zorder=1)
    for a,b in AFFECT[param]:
        ax.plot([pe[a][0],pe[b][0]],[pe[a][1],pe[b][1]],"--",color=GHMAP[param],lw=2.3,alpha=0.7,zorder=2)
    for a,b in EDGES:
        ax.plot([nd[a][0],nd[b][0]],[nd[a][1],nd[b][1]],"k-",lw=2.8,solid_capstyle="round",zorder=3)
    for n in MOVE[param]:
        ax.plot(*pe[n],"o",mfc="white",mec=GHMAP[param],mew=1.8,ms=10,alpha=0.85,zorder=4)
    for n,(x,y) in nd.items():
        mv=n in MOVE[param]
        ax.plot(x,y,"o",color=NC[n],ms=13 if mv else 9,mec="k",mew=1.0 if mv else 0.5,zorder=5)
        ax.annotate(str(n),(x,y),xytext=(7,7),textcoords="offset points",fontsize=14,color=NC[n] if mv else "0.45",fontweight="bold" if mv else "normal",zorder=6)
    for n in MOVE[param]:
        x0,y0=nd[n]; x1,y1=pe[n]
        ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color="#c62828",lw=2.4,mutation_scale=20),zorder=7)
    ax.set_aspect("equal"); ax.set_xlim(-13.5,13.5); ax.set_ylim(-3.5,20.5)
    ax.grid(True,linestyle="--",alpha=0.4); ax.tick_params(labelsize=14)
    ax.set_xticks([-10,0,10]); ax.set_yticks([0,5,10,15])
    title(ax,param)
fig,axes=plt.subplots(2,2,figsize=(9.6,9.0))
for ax,p in zip(axes.flat,["h34","L12","h5","h6"]):
    draw_panel(ax,p)
plt.subplots_adjust(left=0.05,right=0.99,top=0.94,bottom=0.05,wspace=0.12,hspace=0.26)
fig.savefig("param_effects.png",dpi=300,bbox_inches="tight",facecolor="white")
print("effects saved")
