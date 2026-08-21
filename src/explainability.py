from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

def explain_tree_model(model,X_test,model_name,out_dir,sample_size=1000,seed=42):
    Path(out_dir).mkdir(parents=True,exist_ok=True)
    sample=X_test.sample(n=min(sample_size,len(X_test)),random_state=seed)
    explainer=shap.TreeExplainer(model)
    values=explainer.shap_values(sample)
    if isinstance(values,list): values=values[-1]
    values=np.asarray(values)
    if values.ndim==3: values=values[:,:,-1]
    importance=pd.DataFrame({"Feature":sample.columns,"MeanAbsSHAP":np.abs(values).mean(axis=0)}).sort_values("MeanAbsSHAP",ascending=False)
    safe=model_name.lower().replace(" ","_")
    plt.figure(); shap.summary_plot(values,sample,show=False,max_display=20); plt.title(f"SHAP Summary: {model_name}"); plt.tight_layout(); plt.savefig(Path(out_dir)/f"shap_summary_{safe}.png",dpi=300,bbox_inches="tight"); plt.close()
    return importance
