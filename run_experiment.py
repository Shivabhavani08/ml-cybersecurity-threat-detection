import argparse, json, platform, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn, xgboost, shap
from src.data_loader import load_unsw_nb15, validate_dataset
from src.preprocessing import prepare_features
from src.models import build_models
from src.evaluation import evaluate_predictions, save_confusion_matrix, save_roc_curves, save_pr_curves, save_model_comparison
from src.explainability import explain_tree_model
from src.decision_intelligence import build_decision_table, summarize_risk, summarize_decision_priority
from src.statistics import create_bootstrap_table
from src.visualization import plot_class_distribution, plot_risk_distribution, plot_attack_categories

SEED=42

def args():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='data/raw'); p.add_argument('--results-dir',default='results'); p.add_argument('--models-dir',default='models'); p.add_argument('--shap-sample',type=int,default=1000); p.add_argument('--bootstrap',type=int,default=500); return p.parse_args()

def main():
    a=args(); start=time.time(); np.random.seed(SEED)
    r=Path(a.results_dir); f=r/'figures'; t=r/'tables'; m=Path(a.models_dir)
    f.mkdir(parents=True,exist_ok=True); t.mkdir(parents=True,exist_ok=True); m.mkdir(parents=True,exist_ok=True)
    print('\n[1/8] Loading UNSW-NB15...')
    train,test=load_unsw_nb15(a.data_dir); validate_dataset(train,test)
    profile=pd.DataFrame([{'Dataset':'Training','Rows':len(train),'Columns':train.shape[1],'Attack_Rate':train.label.mean(),'Missing_Cells':int(train.isna().sum().sum())},{'Dataset':'Testing','Rows':len(test),'Columns':test.shape[1],'Attack_Rate':test.label.mean(),'Missing_Cells':int(test.isna().sum().sum())}]); profile.to_csv(t/'dataset_profile.csv',index=False)
    cd=[]
    for ds,df in [('Training',train),('Testing',test)]:
        for lab,name in [(0,'Normal'),(1,'Attack')]: cd.append({'Dataset':ds,'Class':name,'Count':int((df.label==lab).sum())})
    cd=pd.DataFrame(cd); cd['Percentage']=cd.groupby('Dataset')['Count'].transform(lambda x:100*x/x.sum()); cd.to_csv(t/'class_distribution.csv',index=False)
    plot_class_distribution(train,test,f/'class_distribution.png'); plot_attack_categories(test,f/'attack_category_distribution.png')
    print('[2/8] Preprocessing...')
    Xtr,Xte,ytr,yte,prep=prepare_features(train,test); joblib.dump(prep,m/'preprocessor.joblib'); print('Processed shapes:',Xtr.shape,Xte.shape)
    print('[3/8] Training models...'); results={}; rows=[]
    for name,model in build_models(SEED).items():
        print(' ->',name); model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]; met=evaluate_predictions(yte,pred,prob); rows.append({'Model':name,**met}); results[name]={'model':model,'prediction':pred,'probability':prob}; joblib.dump(model,m/(name.lower().replace(' ','_')+'.joblib')); save_confusion_matrix(yte,pred,name,f)
    metrics=pd.DataFrame(rows); metrics.to_csv(t/'model_metrics.csv',index=False); save_model_comparison(metrics,f/'model_comparison.png'); save_roc_curves(results,yte,f/'roc_curves.png'); save_pr_curves(results,yte,f/'precision_recall_curves.png')
    print('[4/8] Bootstrap confidence intervals...'); create_bootstrap_table(results,yte,a.bootstrap,SEED).to_csv(t/'model_metrics_ci.csv',index=False)
    print('[5/8] Explainability...'); frames=[]
    for name in ['Random Forest','XGBoost']:
        imp=explain_tree_model(results[name]['model'],Xte,name,f,a.shap_sample,SEED); imp['Model']=name; frames.append(imp.head(30))
        if hasattr(results[name]['model'],'feature_importances_'):
            fi=pd.DataFrame({'Feature':Xte.columns,'Importance':results[name]['model'].feature_importances_}).sort_values('Importance',ascending=False); fi.to_csv(t/('feature_importance_'+name.lower().replace(' ','_')+'.csv'),index=False)
    pd.concat(frames,ignore_index=True).to_csv(t/'top_features.csv',index=False)
    print('[6/8] Strategic decision-intelligence layer...')
    best=metrics.sort_values(['F1','Recall','PR_AUC'],ascending=False).iloc[0]['Model']; dt=build_decision_table(test,results[best]['probability']); dt.head(1000).to_csv(t/'threat_decision_intelligence_top1000.csv',index=False); dt.to_csv(t/'threat_decision_intelligence_full.csv',index=False); rs=summarize_risk(dt); rs.to_csv(t/'risk_summary.csv',index=False); summarize_decision_priority(dt).to_csv(t/'decision_priority_summary.csv',index=False); plot_risk_distribution(rs,f/'risk_distribution.png')
    attack=pd.DataFrame({'Attack_Category':test.attack_cat.fillna('Unknown')}); attack['Threat_Probability']=results[best]['probability']; attack_analysis=attack.groupby('Attack_Category').agg(Records=('Attack_Category','size'),Mean_Threat_Probability=('Threat_Probability','mean')).reset_index(); attack_analysis['Percentage_of_Test_Set']=100*attack_analysis.Records/len(test); attack_analysis.sort_values('Records',ascending=False).to_csv(t/'attack_category_analysis.csv',index=False)
    print('[7/8] Saving metadata...'); meta={'research_topic':'Machine Learning-Based Cybersecurity Threat Detection Using Data Analytics for Strategic Decision-Making','dataset':'UNSW-NB15','binary_task':'Normal vs Attack','best_model_by_F1':best,'random_seed':SEED,'shap_sample':a.shap_sample,'bootstrap_iterations':a.bootstrap,'python':sys.version,'platform':platform.platform(),'pandas':pd.__version__,'numpy':np.__version__,'scikit_learn':sklearn.__version__,'xgboost':xgboost.__version__,'shap':shap.__version__,'runtime_seconds':round(time.time()-start,2),'risk_policy':{'Low':'<0.25','Medium':'0.25-0.4999','High':'0.50-0.7499','Critical':'>=0.75'}}; json.dump(meta,open(r/'run_metadata.json','w'),indent=2,default=str)
    print('[8/8] Complete.\n'); print(metrics.to_string(index=False)); print('\nBest model by F1:',best); print('\nRisk summary:\n',rs.to_string(index=False)); print('\nRuntime:',round(time.time()-start,2),'seconds')
if __name__=='__main__': main()
