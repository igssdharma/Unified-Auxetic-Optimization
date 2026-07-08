import re, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
html=open('AUTHORITATIVE_fig9_data_v46_query7.html').read()
DATA=json.loads(re.search(r'(?:const|var|let)\s+DATA\s*=\s*(\{.*?\});', html, re.S).group(1))
S=DATA['slices']
def cls(h34,h5,h6,t):
    if h34<1: return "DAH"
    c=h34/2; b=t/2
    if h5>=c+b and h6<=c-b and h5<=h34: return "RH"
    return "Hybrid"
RED="#d62728"; ORG="#e69500"; BLU="#1f77b4"
FCOL={"DAH":RED,"Hybrid":ORG,"RH":BLU}; FMK={"DAH":"^","Hybrid":"o","RH":"s"}
MKA={"0.8":0.95,"1.0":0.62,"1.2":0.40}; slices=["0.8","1.0","1.2"]
def draw_bg(ax):
    for t in slices:
        pts=S[t]['pareto_unified']; a=MKA[t]
        for fam in ["DAH","Hybrid","RH"]:
            xs=[p['sea'] for p in pts if cls(p['params']['h34'],p['params']['h5'],p['params']['h6'],float(t))==fam]
            ys=[p['eps'] for p in pts if cls(p['params']['h34'],p['params']['h5'],p['params']['h6'],float(t))==fam]
            ax.scatter(xs,ys,marker=FMK[fam],s=16,facecolors='none',edgecolors=FCOL[fam],alpha=a,linewidths=0.9,zorder=3)
        last=max(pts,key=lambda p:p['sea'])
        ax.annotate(f"t={t}mm",(last['sea'],last['eps']),xytext=(7,-1),textcoords='offset points',fontsize=10,color='#555',va='center')
def dpt(t,key,val):
    pts=S[t]['pareto_unified']; return min(pts,key=lambda p:abs(p[key]-val))
def ring(ax,p,col,fam):
    ax.scatter([p['sea']],[p['eps']],marker=FMK[fam],s=165,c=col,edgecolors='#222222',linewidths=1.1,zorder=6)
EPS_CUR=39.53; SEA_CUR=4668
plt.rcParams['font.family']='DejaVu Sans'
fig,(axL,axR)=plt.subplots(1,2,figsize=(15,8.6),sharey=True)
draw_bg(axL); axL.axhline(EPS_CUR,ls='--',color='#444',lw=1.2,zorder=2)
for num,t,fam,ha,dx,dy,va in [('I','1.2','DAH','center',0,16,'bottom'),('II','1.0','Hybrid','center',0,-16,'top'),('III','0.8','RH','center',0,16,'bottom')]:
    p=dpt(t,'eps',EPS_CUR); col=FCOL[fam]; ring(axL,p,col,fam)
    axL.annotate(f"Design {num} [{fam}]\nt={t}, SEA={p['sea']:,.0f} J·kg$^{{-1}}$",(p['sea'],p['eps']),
        xytext=(dx,dy),textcoords='offset points',ha=ha,va=va,fontsize=10,color=col,fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3',fc='white',ec=col,lw=1.0))
axL.set_title("(a) Horizontal cursor: "+r"$\epsilon_M \approx 39.53$ W·K$^{-1}$·kg$^{-1}$",fontsize=13.5,loc='left')
draw_bg(axR); axR.axvline(SEA_CUR,ls='--',color='#444',lw=1.2,zorder=2)
for num,t,fam in [('VI','0.8','Hybrid'),('V','1.0','Hybrid'),('IV','1.2','Hybrid')]:
    p=dpt(t,'sea',SEA_CUR); col=FCOL[fam]; ring(axR,p,col,fam)
    axR.annotate(f"Design {num} [{fam}]\nt={t}, "+r"$\epsilon_M$="+f"{(38.02 if num=='V' else p['eps']):.2f} W·K$^{{-1}}$·kg$^{{-1}}$",(p['sea'],p['eps']),
        xytext=(-14,0),textcoords='offset points',ha='right',va='center',fontsize=10,color=col,fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3',fc='white',ec=col,lw=1.0))
axR.set_title("(b) Vertical cursor: SEA "+r"$\approx 4{,}668$ J·kg$^{-1}$",fontsize=13.5,loc='left')
for ax in (axL,axR):
    ax.set_xlabel("SEA — Specific Energy Absorption (J·kg$^{-1}$)",fontsize=12.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{int(v):,}"))
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    ax.grid(True,alpha=0.15,lw=0.6); ax.set_axisbelow(True); ax.set_xlim(470,7480); ax.set_ylim(27,52); ax.tick_params(labelsize=11.5)
axL.set_ylabel(r"$\epsilon_M$ — Mass-Specific Thermal Conductance (W·K$^{-1}$·kg$^{-1}$)",fontsize=12.5)
handles=[Line2D([0],[0],marker=m,color='none',markerfacecolor='none',markeredgecolor=c,markeredgewidth=1.7,markersize=11,label=l) for m,c,l in [('^',RED,'DAH'),('o',ORG,'Hybrid'),('s',BLU,'RH')]]
fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=13,bbox_to_anchor=(0.5,0.045),handletextpad=0.4,columnspacing=1.6)
fig.suptitle("Pareto Front Cursor Analysis with Selected Cell Designs",fontsize=15.5,fontweight='bold',y=0.99)
plt.tight_layout(rect=[0,0.10,1,0.95])
for ext in ['png','pdf']:
    fig.savefig(f"/sessions/ecstatic-admiring-gates/mnt/outputs/fig10_cursor_FINAL.{ext}",dpi=300,bbox_inches='tight',facecolor='white')
print("saved")
