"""Part D retention brief writer; requires Part B model/features and Part C priority outputs."""
from __future__ import annotations
import json, sqlite3
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
import joblib
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import AIMessage, HumanMessage
from llm_client import call_llm, messages_to_dicts
from part_d import policy_chunks, make_collection, retrieve, POLICY_DIR, OUT, ROOT


class RetentionBrief(BaseModel):
    """Validated retention recommendation generated from policy evidence."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def read_subscriber_features(subscriber_id):
    """Read subscriber attributes and six-month recharge aggregates from SQLite."""
    db=sqlite3.connect(ROOT/"data"/"tataplay.db")
    query="""SELECT s.*, COALESCE(SUM(CASE WHEN r.status='success' THEN 1 ELSE 0 END),0) AS n_success_6m,
             COALESCE(SUM(CASE WHEN r.status='failed' THEN 1 ELSE 0 END),0) AS n_failed_6m,
             COALESCE(julianday('2026-03-31')-julianday(MAX(CASE WHEN r.status='success' THEN r.recharge_date END)),9999) AS recency_days
             FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id
             AND r.recharge_date >= date('2026-03-31','-6 months') AND r.recharge_date <= '2026-03-31'
             WHERE s.subscriber_id=? GROUP BY s.subscriber_id"""
    df=pd.read_sql_query(query,db,params=(subscriber_id,)); db.close()
    if df.empty: raise KeyError(f"Unknown subscriber_id: {subscriber_id}")
    return df.replace({None:np.nan})


def build_brief(subscriber_id, priority_row, model, features, collection):
    """Build and validate one subscriber's retention brief with retries and consistency checks."""
    df=read_subscriber_features(subscriber_id)
    tenure=int(df.iloc[0]["tenure_months"]); failed=int(df.iloc[0]["n_failed_6m"])
    feature_row=features.build_feature_row(df) if hasattr(features,"build_feature_row") else df[features.FEATURE_COLUMNS]
    rescored=float(model.predict_proba(feature_row)[0,1])
    probability=float(priority_row.churn_probability)
    assert round(rescored,4)==round(probability,4), f"Stored/model probability mismatch for {subscriber_id}: {probability} vs {rescored}"
    band="High" if probability>=0.40 else ("Medium" if probability>=0.20 else "Low")
    seg=pd.read_csv(OUT/"segments.csv").set_index("subscriber_id").loc[subscriber_id,"segment_name"]
    query=f"retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges"
    hits=retrieve(collection,query,3)
    context="\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    system="RETENTION BRIEF. Return one JSON object only. Use only the policy context; do not invent an offer or policy source."
    user=(f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\n"
          f"failed_recharges_6m: {failed}\nsegment: {seg}\n\nPOLICY CONTEXT:\n{context}")
    parser=PydanticOutputParser(pydantic_object=RetentionBrief)
    messages=[{"role":"system","content":system},{"role":"user","content":user}]
    for attempt in range(3):
        raw=call_llm(messages)
        try:
            brief=parser.parse(raw)
            if brief.subscriber_id!=subscriber_id or brief.risk_band!=band:
                raise ValueError("subscriber_id/risk_band consistency check failed")
            if brief.policy_source not in {p.name for p in POLICY_DIR.glob("*.txt")}:
                raise ValueError("policy_source is not a real policy file")
            return {"subscriber_id":subscriber_id,"risk_band":band,"tenure_months":tenure,
                    "failed_recharges_6m":failed,"segment":seg,"churn_probability":probability,
                    "attempts":attempt+1,"brief":brief.model_dump()}
        except Exception as exc:
            if attempt==2: raise
            messages.extend([{"role":"assistant","content":raw},{"role":"user","content":f"VALIDATION ERROR: {exc}"}])
    raise RuntimeError("unreachable")


def main():
    """Run build_brief for the Part C priority list and save one JSONL row per subscriber."""
    required=[OUT/"retention_priority.csv",OUT/"churn_model.joblib",OUT/"segments.csv",ROOT/"features.py"]
    missing=[str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Part D Task 5 requires missing Part B/C artifacts: "+", ".join(missing)+". Complete Part B and the Part C revenue-at-risk step first.")
    import features
    priority=pd.read_csv(OUT/"retention_priority.csv")
    model=joblib.load(OUT/"churn_model.joblib")
    _,collection=make_collection(policy_chunks(400,60),"tata_policy_for_briefs")
    results=[build_brief(r.subscriber_id,r,model,features,collection) for r in priority.itertuples(index=False)]
    with (OUT/"retention_briefs.jsonl").open("w",encoding="utf-8") as f:
        for row in results: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    frame=pd.DataFrame([r["brief"] for r in results])
    print("valid_briefs:",len(frame)); print("risk_bands:\n",frame.risk_band.value_counts().to_string())
    print("recommended_actions:\n",frame.recommended_action.value_counts().to_string())


if __name__=="__main__": main()
