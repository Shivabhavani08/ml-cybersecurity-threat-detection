import matplotlib.pyplot as plt
import seaborn as sns

def plot_class_distribution(train,test,out_path):
    a=train["label"].map({0:"Normal",1:"Attack"}).value_counts(); b=test["label"].map({0:"Normal",1:"Attack"}).value_counts(); fig,ax=plt.subplots(1,2,figsize=(10,4.5)); sns.barplot(x=a.index,y=a.values,ax=ax[0]); ax[0].set_title("Training Set"); sns.barplot(x=b.index,y=b.values,ax=ax[1]); ax[1].set_title("Testing Set"); [x.set_ylabel("Records") for x in ax]; [x.set_xlabel("Class") for x in ax]; plt.tight_layout(); plt.savefig(out_path,dpi=300,bbox_inches="tight"); plt.close(fig)

def plot_risk_distribution(summary,out_path):
    order=["Critical","High","Medium","Low"]; p=summary.set_index("Risk_Level").reindex(order).reset_index(); plt.figure(figsize=(7,4.5)); sns.barplot(data=p,x="Risk_Level",y="Count"); plt.title("Strategic Cybersecurity Risk Distribution"); plt.tight_layout(); plt.savefig(out_path,dpi=300,bbox_inches="tight"); plt.close()

def plot_attack_categories(test,out_path):
    c=test.loc[test["label"]==1,"attack_cat"].fillna("Unknown").value_counts().sort_values(ascending=False); plt.figure(figsize=(9,5)); sns.barplot(x=c.values,y=c.index); plt.xlabel("Records"); plt.ylabel("Attack Category"); plt.title("Attack Category Distribution in Testing Data"); plt.tight_layout(); plt.savefig(out_path,dpi=300,bbox_inches="tight"); plt.close()
