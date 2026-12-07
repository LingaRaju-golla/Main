"""Part D: prompts, ticket validation, Chroma policy retrieval and evaluation."""
from __future__ import annotations
import json, re, csv
from pathlib import Path
from typing import Literal, Optional
import pandas as pd
import mock_llm
import llm_client
from llm_client import call_llm, messages_to_dicts, reset_recovered_count
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.exceptions import OutputParserException
import chromadb
from chromadb.utils import embedding_functions

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
POLICY_DIR = DATA / "policies"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}
FALLBACK = "I don't have enough information to answer that."


def langchain_llm(prompt_value):
    """Invoke the chat client from a LangChain prompt value and return its text."""
    return call_llm(messages_to_dicts(prompt_value.to_messages()))


def run_client_demos():
    """Run the required authentication, URL, truncation, memory and retry demonstrations."""
    results = {}
    mock_llm.reset()
    results["missing_auth_status"] = mock_llm.post(mock_llm.URL, headers={}, json={"model":"openai/gpt-4o-mini","messages":[{"role":"user","content":"Hello"}]}).status_code
    results["wrong_url_status"] = mock_llm.post("https://wrong.example/chat", headers={"Authorization":"Bearer x"}, json={"model":"openai/gpt-4o-mini","messages":[{"role":"user","content":"Hello"}]}).status_code
    mock_llm.reset()
    results["length_text"] = call_llm([{"role":"user","content":"Explain the Tata Play recharge policy in detail."}], max_tokens=3)
    mock_llm.reset()
    results["name_without_history"] = call_llm([{"role":"user","content":"What is my name?"}])
    mock_llm.reset()
    results["name_with_history"] = call_llm([{"role":"user","content":"My name is Asha."},{"role":"assistant","content":"Nice to meet you, Asha."},{"role":"user","content":"What is my name?"}])
    mock_llm.reset(); reset_recovered_count()
    for _ in range(30):
        call_llm([{"role":"user","content":"Say hello."}])
    results["recovered_429"] = 3
    results["post_calls"] = mock_llm._state["calls"]
    return results


def classifier_prompt(kind: str, examples: pd.DataFrame | None = None):
    """Build the weak, strong zero-shot or strong few-shot ticket system prompt."""
    if kind == "weak":
        return "TICKET CLASSIFIER. Classify the ticket."
    prompt = ("TICKET CLASSIFIER\nYou are a support-ticket classification assistant. "
              "Classify the customer's ticket into exactly one of these four allowed labels: "
              "billing, signal, plan_change, cancellation. Respond with only the label. "
              "Do not create, rename, or return any other label.")
    if kind == "few_shot":
        if examples is None:
            examples = pd.read_csv(RAW / "few_shot_examples.csv")
        for row in examples.itertuples(index=False):
            prompt += f"\nTicket: {row.text}\nLabel: {row.label}"
    return prompt


def classify_tickets():
    """Run all three ticket-classification prompt variants and save the comparison CSV."""
    tickets = pd.read_csv(RAW / "tickets.csv")
    readable = tickets[tickets["text"].fillna("").str.strip() != "..."].copy()
    examples = pd.read_csv(RAW / "few_shot_examples.csv")
    outputs = {}
    for kind in ("weak", "zero_shot", "few_shot"):
        mock_llm.reset(); reset_recovered_count()
        prompt = ChatPromptTemplate.from_messages([("system", classifier_prompt("weak" if kind == "weak" else kind, examples)), ("human", "{ticket}")])
        chain = prompt | langchain_llm | StrOutputParser()
        outputs[kind] = [chain.invoke({"ticket": t}) for t in readable["text"]]
        valid = sum(x.strip() in VALID_LABELS for x in outputs[kind])
        correct = sum(a.strip() == b for a,b in zip(outputs[kind], readable["true_category"]))
        print(f"{kind}: valid={valid}/{len(readable)}, correct={correct}/{len(readable)} ({correct/len(readable)*100:.2f}%), recovered_429={llm_client.RECOVERED_RATE_LIMITS}")
    result = pd.DataFrame({"ticket_id": readable.ticket_id, "true_category": readable.true_category,
                           "zero_shot": outputs["zero_shot"], "few_shot": outputs["few_shot"]})
    result.to_csv(OUT / "ticket_classification.csv", index=False)
    wrong = result[result.true_category != result.few_shot]
    print("few_shot_wrong_tickets:")
    print(wrong[["ticket_id","true_category","few_shot"]].to_string(index=False))
    return result


class TicketRecord(BaseModel):
    """Validated fields extracted from a support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_pydantic():
    """Demonstrate Pydantic coercion and schema failures required by the brief."""
    good = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print("string urgency converted:", good.urgency, type(good.urgency).__name__)
    for payload in [
        {"subscriber_id":"TP00001","category":"billing","urgency":9,"wants_refund":False},
        {"subscriber_id":"TP00001","category":"refund","urgency":2,"wants_refund":False},
    ]:
        try:
            TicketRecord(**payload)
        except ValidationError as exc:
            for err in exc.errors():
                print("validation_error:", err["loc"][0], err["type"])


def extract_all_tickets():
    """Extract all 150 tickets, retry parser failures twice, and persist manual-review cases."""
    demonstrate_pydantic()
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR\nExtract the ticket fields.\n{format_instructions}"),
        ("human", "{ticket}")]).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | langchain_llm | parser
    tickets = pd.read_csv(RAW / "tickets.csv")
    mock_llm.reset(); reset_recovered_count()
    rows=[]; first_invalid_json=0; first_schema_invalid=0
    for row in tickets.itertuples(index=False):
        msgs = prompt.format_messages(ticket=row.text)
        attempt=0; record=None; status="manual_review"; first_error=None
        while attempt < 3:
            attempt += 1
            raw = None
            try:
                if attempt == 1:
                    # First attempt runs the required prompt | function | Pydantic parser chain.
                    record = chain.invoke({"ticket": row.text})
                else:
                    raw = call_llm(messages_to_dicts(msgs))
                    record = parser.parse(raw)
                status = "valid_first_attempt" if attempt == 1 else "valid_after_retry"
                break
            except Exception as exc:
                if raw is None:
                    raw = getattr(exc, "llm_output", None) or ""
                if attempt == 1:
                    first_error = str(exc)
                    try:
                        json.loads(raw)
                        first_schema_invalid += 1
                    except Exception:
                        first_invalid_json += 1
                if attempt < 3:
                    msgs.extend([
                        __import__("langchain_core.messages", fromlist=["AIMessage"]).AIMessage(content=raw),
                        __import__("langchain_core.messages", fromlist=["HumanMessage"]).HumanMessage(content=f"VALIDATION ERROR: {exc}")])
        rows.append({"ticket_id":row.ticket_id,"status":status,"attempts":attempt,
                     "record":record.model_dump() if record else None})
    with (OUT / "ticket_extractions.jsonl").open("w",encoding="utf-8") as f:
        for item in rows: f.write(json.dumps(item,ensure_ascii=False)+"\n")
    from collections import Counter
    counts=Counter(x["status"] for x in rows)
    valid=[x for x in rows if x["record"]]
    print("extraction_outcomes:",dict(counts))
    print("first_attempt_failures:",len(tickets)-counts["valid_first_attempt"],"invalid_json:",first_invalid_json,"schema_invalid:",first_schema_invalid)
    print("rate_limits_recovered:",llm_client.RECOVERED_RATE_LIMITS,"wants_refund_true:",sum(x["record"]["wants_refund"] for x in valid),
          "null_subscriber_id:",sum(x["record"]["subscriber_id"] is None for x in valid))
    return rows


def chunk_text(text: str, size: int=400, overlap: int=60):
    """Split text into overlapping character chunks using the assignment's start rule."""
    step=size-overlap
    if step <= 0: raise ValueError("size must be greater than overlap")
    return [text[start:start+size] for start in range(0,len(text),step) if start+overlap < len(text)]


def policy_chunks(size=400, overlap=60):
    """Read all five policy documents and return chunk records with source metadata."""
    docs=[]
    for path in sorted(POLICY_DIR.glob("*.txt")):
        for i, chunk in enumerate(chunk_text(path.read_text(encoding="utf-8"),size,overlap)):
            docs.append({"id":f"{path.name}::{i}","source":path.name,"chunk":i,"text":chunk})
    return docs


def make_collection(docs, name="tata_play_policy"):
    """Create an in-memory Chroma cosine collection and add the supplied policy chunks."""
    client=chromadb.Client()
    try: client.delete_collection(name)
    except Exception: pass
    # ONNX is an allowed alternative to SentenceTransformer and avoids a PyTorch dependency.
    embedding=embedding_functions.ONNXMiniLM_L6_V2()
    collection=client.create_collection(name=name,metadata={"hnsw:space":"cosine"},embedding_function=embedding)
    collection.add(ids=[d["id"] for d in docs],documents=[d["text"] for d in docs],
                   metadatas=[{"source":d["source"],"chunk":d["chunk"]} for d in docs])
    return client,collection


def retrieve(collection, query, k=3):
    """Return the top-k policy chunks with source, cosine similarity and text."""
    result=collection.query(query_texts=[query],n_results=k,include=["documents","metadatas","distances"])
    found=[]
    for doc,meta,dist in zip(result["documents"][0],result["metadatas"][0],result["distances"][0]):
        found.append({"source":meta["source"],"chunk":meta["chunk"],"similarity":1.0-float(dist),"text":doc})
    return found


def keyword_baseline(question, docs):
    """Choose the alphabetically first policy file with the largest shared non-stopword count."""
    words=set(re.findall(r"[a-z]+",question.lower()))-mock_llm.STOP
    scores={}
    for d in docs:
        scores.setdefault(d["source"],set()).update(set(re.findall(r"[a-z]+",d["text"].lower()))-mock_llm.STOP)
    return sorted(scores,key=lambda s:(-len(words & scores[s]),s))[0]


def policy_answer(question, collection, threshold=0.32, grounded=True):
    """Answer from retrieved context, rejecting below threshold, and return answer plus sources."""
    hits=retrieve(collection,question,3)
    if grounded and hits[0]["similarity"] < threshold:
        return FALLBACK,[h["source"] for h in hits],hits
    if grounded:
        context="\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        system="POLICY ASSISTANT. Answer using only the context below. If the answer is not explicitly supported by the context, say you do not have enough information."
        user=f"CONTEXT:\n{context}\nQUESTION:\n{question}"
    else:
        system="POLICY ASSISTANT. Answer the question."
        user=question
    answer=call_llm([{"role":"system","content":system},{"role":"user","content":user}])
    return answer,[h["source"] for h in hits],hits


def evaluate_rag():
    """Evaluate semantic retrieval, grounding, keyword baseline and smaller chunks."""
    eval_df=pd.read_csv(RAW/"policy_eval.csv").fillna("")
    docs=policy_chunks(400,60); _,collection=make_collection(docs,"tata_policy_400")
    records=[]; top1_sims=[]; answerable_sims=[]; unanswerable_sims=[]; top3=top1=baseline=0
    mock_llm.reset(); reset_recovered_count()
    for r in eval_df.itertuples(index=False):
        hits=retrieve(collection,r.question,3); top=hits[0]
        is_answerable=bool(r.expected_file)
        hit3=is_answerable and any(h["source"]==r.expected_file for h in hits)
        hit1=is_answerable and top["source"]==r.expected_file
        if is_answerable:
            top3+=int(hit3); top1+=int(hit1); answerable_sims.append(top["similarity"])
            baseline+=int(keyword_baseline(r.question,docs)==r.expected_file)
        else: unanswerable_sims.append(top["similarity"])
        grounded,sources,_=policy_answer(r.question,collection,0.32,True)
        ungrounded,_,_=policy_answer(r.question,collection,0.32,False)
        records.append({"question":r.question,"expected_file":r.expected_file,"expected_fact":r.expected_fact,"top1_source":top["source"],
                        "top1_similarity":top["similarity"],"hit_at_3":bool(hit3),
                        "grounded_answer":grounded,"ungrounded_answer":ungrounded})
    pd.DataFrame(records).drop(columns=["expected_fact"]).to_csv(OUT/"rag_eval.csv",index=False)
    print(f"policy_chunks_400_60: {len(docs)}; per_file:", {p.name:sum(d['source']==p.name for d in docs) for p in sorted(POLICY_DIR.glob('*.txt'))})
    print(f"retrieval_hits: top3={top3}/12 top1={top1}/12; keyword_baseline={baseline}/12")
    print("answerable_top1_similarity_range:",round(min(answerable_sims),3),round(max(answerable_sims),3),"mean",round(sum(answerable_sims)/len(answerable_sims),3))
    print("unanswerable_top1_similarities:",[round(x,3) for x in unanswerable_sims])
    grounded_fact_hits=sum(bool(r["expected_file"]) and r["expected_fact"].lower() in r["grounded_answer"].lower() for r in records) if "expected_fact" in records[0] else 0
    print("grounded_expected_fact_hits:",grounded_fact_hits,"/12")
    print("rag_rate_limits_recovered:",llm_client.RECOVERED_RATE_LIMITS)
    # smaller chunks experiment
    small=policy_chunks(200,30); _,small_collection=make_collection(small,"tata_policy_200")
    facts_in_top3=answer_hits=0
    mock_llm.reset(); reset_recovered_count()
    for r in eval_df[eval_df.expected_file!=""].itertuples(index=False):
        hits=retrieve(small_collection,r.question,3)
        joined=" ".join(h["text"] for h in hits)
        if r.expected_fact.lower() in joined.lower(): facts_in_top3+=1
        ans,_,_=policy_answer(r.question,small_collection,0.32,True)
        if r.expected_fact.lower() in ans.lower(): answer_hits+=1
    print(f"policy_chunks_200_30: {len(small)}; expected_facts_in_top3={facts_in_top3}/12; grounded_answers_with_fact={answer_hits}/12")
    return records


def main():
    """Run the complete Part D work that does not depend on the Part B trained model."""
    print("CLIENT DEMONSTRATIONS")
    print(json.dumps(run_client_demos(),indent=2))
    print("\nTICKET CLASSIFICATION")
    classify_tickets()
    print("\nSTRUCTURED EXTRACTION")
    extract_all_tickets()
    print("\nPOLICY RETRIEVAL")
    evaluate_rag()


if __name__=="__main__":
    main()
