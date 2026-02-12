from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import networkx as nx
import csv
from smar_nie.utils.azure import _make_client
from smar_nie.prompts.input_parser_prompt import call_model


class UserPromptParser:
    def __init__(self, client: Optional[Any], use_cache: bool=True, temperature: float = 0.2):
        if not client:
            self.client = _make_client()
        else:
            self.client = client
        self.use_cache = use_cache
        self.temperature = temperature
        self._cache: Dict[Tuple[str, float], Dict[str, Any]] = {}
    
    def run(self, prompt: str, temperature: Optional[float] = 0.0) -> Dict[str, Any]:
        """
        Execute the full prompt → payload → DAG pipeline.

        Returns dict:
          {
            "payload": raw JSON from LLM (φ/α/ω + triples),
            "graph": nx.DiGraph (DAG),
            "kept_triples": list[(si, pi, oi)],
            "lines": ["(s) -[p]-> (o)", ...],
            "is_dag": bool
          }
        """
        temp = round(float(temperature) if temperature is not None else self.temperature, 3)
        key = (prompt, temp)

        if self.use_cache and key in self._cache:
            payload = self._cache[key]
        else:
            # first attempt
            payload = call_model(self.client, prompt_text=prompt, temperature=temp)
            # validate & single retry (deterministic + JSON strict) if needed
            try:
                self.validate_indices(payload)
            except Exception:
                # one guarded retry; avoid inflating latency on good days
                payload = call_model(
                    self.client,
                    prompt_text=prompt,
                    temperature=0.0,                  # deterministic
                )
            if self.use_cache:
                self._cache[key] = payload

        # final validation: if still broken, let it raise (rare)
        self.validate_indices(payload)
        G, kept = self.build_graph(payload)
        lines = self.triples_as_text(payload, kept)
        return {"payload": payload, "graph": G, "kept_triples": kept, "lines": lines, "is_dag": nx.is_directed_acyclic_graph(G)}

    @staticmethod
    def validate_indices(payload: Dict[str, Any]) -> None:
        subs = payload["terms"]["subjects"]
        preds = payload["terms"]["predicates"]
        objs = payload["terms"]["objects"]
        for t in payload["triples"]:
            si = t["subject_index"]; pi = t["predicate_index"]; oi = t["object_index"]; sid = t["sentence_id"]
            if not (0 <= si < len(subs)): raise ValueError(f"subject_index out of range: {si}")
            if not (0 <= pi < len(preds)): raise ValueError(f"predicate_index out of range: {pi}")
            if not (0 <= oi < len(objs)): raise ValueError(f"object_index out of range: {oi}")
            if subs[si]["sentence_id"] != sid or preds[pi]["sentence_id"] != sid or objs[oi]["sentence_id"] != sid:
                raise ValueError("Triple sentence_id mismatches term sentence_id.")

    @staticmethod
    def build_graph(payload: Dict[str, Any]) -> Tuple[nx.DiGraph, List[Tuple[int,int,int]]]:
        G = nx.DiGraph()
        subs = payload["terms"]["subjects"]
        preds = payload["terms"]["predicates"]
        objs  = payload["terms"]["objects"]
    # ("ext", f"s_o:{sl.lower()}")
        for i, s in enumerate(subs):
            G.add_node(("s", i), label=s["lemma"], role="subject", source="prompt", text=s["text"], sid=s["sentence_id"])
        for j, o in enumerate(objs):
            G.add_node(("o", j), label=o["lemma"], role="object", source="prompt", text=o["text"], sid=o["sentence_id"])

        edges = []
        for t in payload["triples"]:
            si, pi, oi = t["subject_index"], t["predicate_index"], t["object_index"]
            p_lemma = preds[pi]["lemma"]
            edges.append((("s", si), ("o", oi), {"rel": p_lemma, "p_index": pi, "sid": t["sentence_id"]}))

        H = nx.DiGraph()
        H.add_nodes_from(G.nodes(data=True))
        kept: List[Tuple[int,int,int]] = []
        for u, v, data in edges:
            H.add_edge(u, v, **data)
            if not nx.is_directed_acyclic_graph(H):
                H.remove_edge(u, v)  # drop cycle-causing
            else:
                kept.append((int(u[1]), data["p_index"], int(v[1])))
        return H, kept

    @staticmethod
    def triples_as_text(payload: Dict[str, Any], kept_triples: List[Tuple[int,int,int]]) -> List[str]:
        subs = payload["terms"]["subjects"]; preds = payload["terms"]["predicates"]; objs = payload["terms"]["objects"]
        return [f"({subs[si]['lemma']}) -[{preds[pi]['lemma']}]-> ({objs[oi]['lemma']})" for si, pi, oi in kept_triples]
    

    def export_csv(
        self,
        G: nx.DiGraph,
        csv_path: str,
    ) -> None:
        """
        Export edges to CSV and/or GraphML.
        CSV columns: subject, predicate, object
        """
        

        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["subject", "predicate", "object"])
            for u, v, data in G.edges(data=True):
                w.writerow([G.nodes[u]["label"], data.get("rel", ""), G.nodes[v]["label"]])
        print(f"Saved CSV: {csv_path}")



# -------------------------
# CLI (kept for convenience)
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Build Gp(V,E) using GPT-4o (Azure) from a prompt.")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt P")
    parser.add_argument("--temperature", type=float, default=0.2, help="LLM temperature")
    parser.add_argument("--csv", type=str, default=None, help="Export triples CSV")
    args = parser.parse_args()

    parser_obj = UserPromptParser(use_cache=True, default_temperature=args.temperature)
    out = parser_obj.run(args.prompt, temperature=args.temperature)

    print("\nTriples:")
    for line in out["lines"]:
        print(line)
    print("\nIs DAG:", out["is_dag"])

    if csv:
        parser_obj.export_csv(out["graph"], args.csv)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Error:", e, file=sys.stderr)
        sys.exit(1)
