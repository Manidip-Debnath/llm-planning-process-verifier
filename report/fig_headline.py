import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
tok=[232,462,923,1870,3754]
d={
 "Random sample (average)":[7.3,7.2,6.8,6.7,6.6],
 "Self-consistency (majority vote)":[7.3,7.3,8.3,11.0,13.7],
 "No-state verifier (best-of-N)":[7.3,10.7,14.3,17.3,16.3],
 "LoRA verifier (best-of-N)":[7.3,11.0,16.0,22.3,27.0],
 "Oracle (any valid plan in N)":[7.3,11.3,16.7,24.3,30.0],
}
sty={"Random sample (average)":("#8a8a8a","o",":"),"Self-consistency (majority vote)":("#d95f02","s","-"),
     "No-state verifier (best-of-N)":("#7570b3","^","--"),"LoRA verifier (best-of-N)":("#1b9e77","D","-"),
     "Oracle (any valid plan in N)":("#000000","","-.")}
fig,ax=plt.subplots(figsize=(6.2,3.9),dpi=200)
for k,v in d.items():
    c,m,l=sty[k]; ax.plot(tok,v,color=c,marker=m,ls=l,lw=2 if "LoRA" in k else 1.5,ms=5,label=k)
for t,n in zip(tok,[1,2,4,8,16]): ax.annotate(f"N={n}",(t,0.6),ha="center",fontsize=7,color="#555")
ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(tok); ax.set_xticklabels([str(t) for t in tok])
ax.set_xlabel("Generated tokens per problem (log scale)"); ax.set_ylabel("Valid plans (% of 300 problems)")
ax.set_ylim(0,33); ax.grid(alpha=.25); ax.legend(fontsize=7.5,frameon=False,loc="upper left")
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("fig_headline.pdf"); fig.savefig("fig_headline.png")
