from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve

def evaluate_predictions(y_true, y_pred, y_prob):
    return {"Accuracy": accuracy_score(y_true,y_pred), "Precision": precision_score(y_true,y_pred,zero_division=0), "Recall": recall_score(y_true,y_pred,zero_division=0), "F1": f1_score(y_true,y_pred,zero_division=0), "ROC_AUC": roc_auc_score(y_true,y_prob), "PR_AUC": average_precision_score(y_true,y_prob)}

def save_confusion_matrix(y_true,y_pred,model_name,out_dir):
    Path(out_dir).mkdir(parents=True,exist_ok=True)
    plt.figure(figsize=(5.5,4.5)); sns.heatmap(confusion_matrix(y_true,y_pred),annot=True,fmt="d",square=True,xticklabels=["Normal","Attack"],yticklabels=["Normal","Attack"]); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"{model_name}: Confusion Matrix"); plt.tight_layout(); plt.savefig(Path(out_dir)/(model_name.lower().replace(" ","_")+"_confusion_matrix.png"),dpi=300,bbox_inches="tight"); plt.close()

def save_roc_curves(predictions,y_true,out_path):
    plt.figure(figsize=(7,5.5))
    for name,v in predictions.items():
        fpr,tpr,_=roc_curve(y_true,v["probability"]); auc=roc_auc_score(y_true,v["probability"]); plt.plot(fpr,tpr,linewidth=2,label=f"{name} (AUC={auc:.3f})")
    plt.plot([0,1],[0,1],"--",linewidth=1); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve Comparison"); plt.legend(); plt.tight_layout(); plt.savefig(out_path,dpi=300,bbox_inches="tight"); plt.close()

def save_pr_curves(predictions,y_true,out_path):
    plt.figure(figsize=(7,5.5))
    for name,v in predictions.items():
        p,r,_=precision_recall_curve(y_true,v["probability"]); ap=average_precision_score(y_true,v["probability"]); plt.plot(r,p,linewidth=2,label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve Comparison"); plt.legend(); plt.tight_layout(); plt.savefig(out_path,dpi=300,bbox_inches="tight"); plt.close()

def save_model_comparison(df,out_path):
    p=df.melt(id_vars=["Model"],value_vars=["Accuracy","Precision","Recall","F1","ROC_AUC","PR_AUC"],var_name="Metric",value_name="Score")
    plt.figure(figsize=(10,5.5)); sns.barplot(data=p,x="Metric",y="Score",hue="Model"); plt.ylim(0,1.05); plt.title("Model Performance Comparison"); plt.tight_layout(); plt.savefig(out_path,dpi=300,bbox_inches="tight"); plt.close()
