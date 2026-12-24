import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
plt.rcParams["figure.facecolor"] = "#f8fbfe"
plt.rcParams["axes.facecolor"] = "#f8fbfe"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
BLUE="#1F4E79"; ORANGE="#EDAE49"; RED="#D1495B"

# ================= Heatmap =================
N=5; goal=(4,4); idx=lambda r,c:r*N+c
probs={"R":.35,"D":.35,"L":.15,"U":.15}; mv={"R":(0,1),"D":(1,0),"L":(0,-1),"U":(-1,0)}
def build(reset=False):
    M=np.zeros((N*N,N*N))
    for r in range(N):
        for c in range(N):
            s=idx(r,c)
            if (r,c)==goal:
                if reset: M[s,idx(0,0)]=1
                continue
            for a,p in probs.items():
                r2,c2=r+mv[a][0],c+mv[a][1]
                if not(0<=r2<N and 0<=c2<N): r2,c2=r,c
                M[s,idx(r2,c2)]+=p
    return M
e0=np.zeros(N*N); e0[0]=1
d=np.linalg.solve(np.eye(N*N)-0.9*build().T,e0).reshape(N,N)
w,v=np.linalg.eig(build(True).T); st=np.real(v[:,np.argmax(np.real(w))]); st=(st/st.sum()).reshape(N,N)
fig,axs=plt.subplots(1,2,figsize=(11.5,5.2))
for a,Z,cm,t in zip(axs,(d,st),("YlOrRd","Purples"),
    (r"Start-state: $d^\pi(s)=\sum_t \gamma^t\Pr\{s_t=s\mid s_0,\pi\}$" + "\n" + r"($\gamma=0.9$)",
     r"Average-reward: $d^\pi(s)=\lim_{t\to\infty}\Pr\{s_t=s\mid s_0,\pi\}$" + "\n" + r"$\sum_s d^\pi(s)=1$")):
    im=a.imshow(Z,cmap=cm,norm=PowerNorm(0.6,vmin=0,vmax=Z.max()))
    a.set_title(t,fontsize=12,pad=10); a.set_xticks([]);a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(True)
    a.text(-.42,-.38,"S",ha="left",va="top",fontsize=14,weight="bold",color="w" if cm=="YlOrRd" else "w")
    # a.text(4.42,4.38,"T",ha="right",va="bottom",fontsize=14,weight="bold",color=BLUE)
    cb=plt.colorbar(im,ax=a,fraction=.046,pad=.03); cb.set_ticks([0,Z.max()]); cb.set_ticklabels(["low","high"]); cb.ax.tick_params(length=0)
plt.tight_layout(); plt.savefig("demo2_heatmap_two_formulations.png",dpi=160); plt.close()

