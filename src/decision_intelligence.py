def risk_level(p):
    if p>=0.75: return "Critical"
    if p>=0.50: return "High"
    if p>=0.25: return "Medium"
    return "Low"

def recommended_action(level):
    return {"Low":"Routine monitoring","Medium":"Enhanced monitoring and analyst review","High":"Priority investigation and mitigation","Critical":"Immediate containment/escalation"}[level]

def decision_priority(level): return {"Low":1,"Medium":2,"High":3,"Critical":4}[level]

def build_decision_table(test_raw,probabilities):
    out=test_raw.copy(); out["Threat_Probability"]=probabilities; out["Risk_Score"]=100*out["Threat_Probability"]; out["Risk_Level"]=out["Threat_Probability"].apply(risk_level); out["Decision_Priority"]=out["Risk_Level"].apply(decision_priority); out["Recommended_Action"]=out["Risk_Level"].apply(recommended_action)
    return out.sort_values(["Decision_Priority","Threat_Probability"],ascending=[False,False])

def summarize_risk(table):
    s=table["Risk_Level"].value_counts().reindex(["Critical","High","Medium","Low"],fill_value=0).rename_axis("Risk_Level").reset_index(name="Count"); s["Percentage"]=100*s["Count"]/len(table); return s

def summarize_decision_priority(table):
    return table.groupby(["Risk_Level","Decision_Priority"]).size().reset_index(name="Count").sort_values("Decision_Priority",ascending=False)
