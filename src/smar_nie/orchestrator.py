from __future__ import annotations
from typing import List, Any, Optional, Tuple
import time
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import typer
import networkx as nx
from dotenv import load_dotenv

# === our modules ===
from smar_nie.prompt_parser.user_prompt_parser import UserPromptParser
from smar_nie.prompt_parser.gp_enricher import GpEnricher
from smar_nie.domain_graph.gd_builder import DomainKGBuilder, BuildBudget
from smar_nie.kge.train_complex_model import ModelTrainer
from smar_nie.nie.latent_triples import LatentTripleDiscoverer
from smar_nie.nie.nie import NodeImportanceEstimator
from smar_nie.llm_translation.generate_idea import SMARRunner
from smar_nie.utils.azure import make_azure_embed_func, _make_client
from smar_nie.utils.local_embed import make_st_embed_func

load_dotenv()

# -------------------------
# Small helpers
# -------------------------
def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")

def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def _safe_json_dumps(obj: Any) -> str:
    """
    Safe JSON dumper to avoid crashes if any numpy types slip in.
    Converts numpy arrays -> lists, numpy scalars -> Python scalars.
    """
    try:
        import numpy as np
    except Exception:
        np = None

    def default(o):
        if np is not None:
            if isinstance(o, getattr(np, "ndarray", ())):
                return o.tolist()
            if isinstance(o, getattr(np, "floating", ())):
                return float(o)
            if isinstance(o, getattr(np, "integer", ())):
                return int(o)
        # last resort: string
        return str(o)

    return json.dumps(obj, ensure_ascii=False, indent=2, default=default)

# -------------------------
# Orchestrator
# -------------------------
class Orchestrator:
    def __init__(
        self,
        user_prompt: str,
        analogy_seeds: List[str],
        *,
        quick: bool = False,
        max_workers: int = 10,
        llm_temperature: float = 0.2,
        embed_batch: int = 100,
        epochs_override: Optional[int] = None,
    ):
        self.text_context = user_prompt
        self.analogy_seeds = [s.strip() for s in analogy_seeds if s.strip()]
        self.quick = quick
        self.max_workers = max(1, max_workers)
        self.llm_temperature = llm_temperature
        self.epochs_override = epochs_override

        # clients
        self.az_client = _make_client(type="llm")
        self.az_emb_client = _make_client(type="embedding")

        # embedding function (no cache)
        self.embed_func = make_azure_embed_func(
            self.az_emb_client,
            deployment_env_var="AZURE_OPENAI_EMBED_DEP_NAME",
            batch_size=embed_batch,
        )

        self.local_embed_func = make_st_embed_func(
            model_name="multi-qa-MiniLM-L6-cos-v1",  # or "all-mpnet-base-v2" (stronger, slower), "paraphrase-MiniLM-L3-v2" (very fast)
            batch_size=512,                          # tune by RAM
        )

        # budgets / knobs
        self.budget = BuildBudget(
            target_triples=2000,
            max_minutes=6,

            # one-shot: per_kw for both PubMed and arXiv
            start_docs_per_kw=20,   # unused
            max_docs_per_kw=200,    # drives per_kw for both sources
            docs_step=20,           # unused

            # STC
            stc_top_m_start=2600,   # prev 2000 1800
            stc_top_m_step=250,     
            stc_top_m_max=3000,     # prev 1800 2200

            # LLM IE throughput
            llm_chunk_cap=140, # prev 40 60 100
            llm_max_triples=1400, # prev 1200

            # --- NEW: PubMed controls ---
            pubmed_max_results_total=1000,  # global cap
            pubmed_page_size=200,
            pubmed_fulltext_mode="none",    # abstracts only (fast)

            # --- NEW: arXiv controls ---
            arxiv_max_results_total=400,    # keep modest; PubMed+Wiki carry most weight
            arxiv_page_size=200,
            arxiv_min_cos_after_rerank=0.2, # slightly looser to grow pool
            arxiv_max_keywords=8,          # top-8 most relevant
            arxiv_delay_seconds=2.0,       # safe, but faster than 3.0
            arxiv_parallel_keywords=True,
            arxiv_kw_max_workers=4,        # try 4 first; if stable, 5
        )

    # ----- steps -----
    def _step1(self) -> Tuple[nx.DiGraph, List[str]]:
        t0 = time.time()
        prompt_parser = UserPromptParser(self.az_client)
        gp_enricher = GpEnricher(self.az_client, self.az_emb_client, embed_func_override=self.local_embed_func)
        parsed = prompt_parser.run(self.text_context, temperature=self.llm_temperature)
        enriched = gp_enricher.enrich_gp_with_openkg(
            gp_payload=parsed["payload"],
            gp_graph=parsed["graph"],
            prompt_text=self.text_context,
            sim_threshold=0.5,
            lang="en",
            max_entities_per_k=100,
        )
        Gp = enriched["graph"]
        search_keywords = list(enriched["search_keywords"])
        print(f"[{_now()}] Step 1 DONE in {time.time()-t0:.1f}s")
        return Gp, search_keywords

    def _build_Gd(self, Gp: nx.DiGraph, search_keywords: List[str]) -> nx.DiGraph:
        kg_builder = DomainKGBuilder(self.local_embed_func, self.az_client, model_deployment="gpt-4o")
        return kg_builder.build_Gd(Gp, self.text_context, search_keywords, self.budget)

    def _build_Ga(self) -> nx.DiGraph:
        kg_builder = DomainKGBuilder(self.local_embed_func, self.az_client, model_deployment="gpt-4o")
        return kg_builder.build_Gd(nx.DiGraph(), ", ".join(self.analogy_seeds), self.analogy_seeds, self.budget)

    def _get_Ga_jit(self, Ga_future) -> nx.DiGraph:
        """Just-in-time retrieval of Ga without duplicate builds."""
        if Ga_future is not None:
            return Ga_future.result()  # wait until background is done
        # Fallback: build once now (shouldn't happen unless background wasn’t started)
        return self._build_Ga()

    def _step3(self, Gd: nx.DiGraph) -> Tuple[Any, Any]:
        t0 = time.time()
        params = dict(k=50, eta=20, lr=1e-3, p=3, lmbda=1e-4, seed=42, epochs=200, batch_size=256, verbose=False)
        if self.quick and self.epochs_override is None:
            params["epochs"] = 60
            params["batch_size"] = 192
        if self.epochs_override is not None:
            params["epochs"] = int(self.epochs_override)

        # heuristic for large graphs unless epochs is overridden
        if self.epochs_override is None:
            m = Gd.number_of_edges()
            if m > 30_000:
                params["epochs"] = min(params["epochs"], 80)
            elif m > 10_000:
                params["epochs"] = min(params["epochs"], 120)

        model_trainer = ModelTrainer(Gd)
        pkg = model_trainer.train(**params)
        complex_model, E = pkg["model"], pkg["E"]
        print(f"[{_now()}] Step 3 DONE in {time.time()-t0:.1f}s (epochs={params['epochs']})")
        return complex_model, E

    def _step4(self, Gp: nx.DiGraph, Gd: nx.DiGraph, complex_model: Any) -> Tuple[List[str], List[str], List[tuple]]:
        t0 = time.time()
        ltd = LatentTripleDiscoverer(
            Gp, Gd, complex_model, self.local_embed_func, self.az_client,
            theta=self._calib['theta_psi'], k_per_mask=20, min_score=None, topk_per_rel=15 if self.quick else 30,
            n_clusters=8 if self.quick else 12
        )
        latent = ltd.discover_latent_triples()
        Ud, Vd, Th = latent["Ud"], latent["Vd"], latent["Th"]
        print(f"[{_now()}] Step 4 DONE in {time.time()-t0:.1f}s")
        return Ud, Vd, Th

    def _step5(self, Gp: nx.DiGraph, Ud, Vd, Th):
        t0 = time.time()
        nie = NodeImportanceEstimator(
            Gp, Ud, Vd, Th, self.local_embed_func,
            sim_threshold=self._calib["sim_threshold"],
            max_depth=3 if self.quick else 4,
            max_branch=8 if self.quick else 12,
            topB_per_frontier=3 if self.quick else 4,
            sn_fn_top_k=2 if self.quick else 3,
            rank_use="max",
            soft_node_sim=self._calib["soft_node_sim"],
            backtrack_budget=1,
            alias_hop_budget=1,
            depth_decay=0.92,
            min_path_len=3,
            coverage_gate=self._calib["coverage_gate"],
        )
        res = nie.generate_idea_pathways()
        print(f"[{_now()}] Step 5 DONE in {time.time()-t0:.1f}s")
        return res

    def _step6(self, nie_results, Ga: nx.DiGraph, E):
        t0 = time.time()
        smar = SMARRunner()
        res = smar.multi_output_narrative(
            nie_results, Ga, self.local_embed_func, self.text_context, E,
            k=5, selection_key="score", chat_client=self.az_client, chat_deployment="gpt-4o"
        )
        print(f"[{_now()}] Step 6 DONE in {time.time()-t0:.1f}s")
        return res
    
    def _calibrate_cosine_gates(self, Gp: nx.DiGraph, Gd: nx.MultiDiGraph,
                                embed_func, 
                                sample_gp: int = 600, sample_gd: int = 1600,
                                seed: int = 42):
        """
        Calibrate cosine gates based on the actual cosine distribution between
        Gp labels and Gd labels for the CURRENT embedder.

        Returns dict with:
        - theta_psi       : gate for psi_disambiguation (Step 4)
        - sim_threshold   : base gate for NIE chaining (Step 5)
        - soft_node_sim   : 'alias' gate for soft node equality (Step 5)
        - coverage_gate   : replaces hard-coded 0.6 in gp_similarity_score
        """
        import numpy as np
        t0 = time.time()
        rng = np.random.default_rng(seed)

        def _labels(G):
            out = []
            for n, d in G.nodes(data=True):
                lab = d.get("label") or (n if isinstance(n, str) else None)
                if lab:
                    lab = lab.strip()
                    if lab:
                        out.append(lab)
            # de-dup while preserving order
            seen, uniq = set(), []
            for x in out:
                if x not in seen:
                    seen.add(x); uniq.append(x)
            return uniq

        gp_labs = _labels(Gp)
        gd_labs = _labels(Gd)
        if not gp_labs or not gd_labs:
            # conservative defaults that work well with MiniLM/mpnet-like models
            return dict(theta_psi=0.78, sim_threshold=0.55, soft_node_sim=0.90, coverage_gate=0.60)

        if len(gp_labs) > sample_gp:
            gp_labs = list(rng.choice(gp_labs, size=sample_gp, replace=False))
        if len(gd_labs) > sample_gd:
            gd_labs = list(rng.choice(gd_labs, size=sample_gd, replace=False))

        # Embed once
        E_gp = embed_func(gp_labs, normalize=True)
        E_gd = embed_func(gd_labs, normalize=True)
        # Cosine matrix (normalized → dot)
        S = E_gd @ E_gp.T           # shape: |gd| x |gp|
        # For “does any GP match this GD?” we use row-wise maxima
        row_max = S.max(axis=1)     # |gd|
        # For symmetry, also column maxima (how well gp items are explained by gd)
        col_max = S.max(axis=0)     # |gp|

        # Percentile gates (tune here if you like)
        # psi tends to need a stricter gate than chaining
        theta_psi     = float(np.quantile(row_max, 0.90))  # stricter
        sim_threshold = float(np.quantile(row_max, 0.80))  # base
        soft_node_sim = float(np.quantile(row_max, 0.95))  # aliasing should be high
        # Coverage gate used inside gp_similarity_score (replaces 0.6)
        coverage_gate = float(np.quantile(np.concatenate([row_max, col_max]), 0.60))

        # Safety floors/ceilings
        theta_psi     = max(0.50, min(theta_psi, 0.97))
        sim_threshold = max(0.40, min(sim_threshold, 0.95))
        soft_node_sim = max(0.70, min(soft_node_sim, 0.99))
        coverage_gate = max(0.45, min(coverage_gate, 0.90))

        print(f"[{_now()}] [Pseudo-step] Caliberation DONE in {time.time()-t0:.1f}s")

        return dict(theta_psi=theta_psi, sim_threshold=sim_threshold,
                    soft_node_sim=soft_node_sim, coverage_gate=coverage_gate)

    # ----- main orchestrate -----
    def orchestrate(self):
        print(f"[{_now()}] Run (cache-free): quick={self.quick}")

        # Start Ga in background (single build, no duplicates)
        Ga_future = None
        with ThreadPoolExecutor(max_workers=max(1, self.max_workers)) as pool:
            Ga_future = pool.submit(self._build_Ga)
            print(f"[{_now()}] Step 2 (Ga) started in background")

            # Step 1
            Gp, search_keywords = self._step1()

            # Step 2: build ONLY Gd here (Ga runs in background)
            t0 = time.time()
            Gd = self._build_Gd(Gp, search_keywords)
            print(f"[{_now()}] Step 2 (Gd) DONE in {time.time()-t0:.1f}s")

        self._calib = self._calibrate_cosine_gates(Gp, Gd, self.local_embed_func)
        print(f"[calib] theta_psi={self._calib['theta_psi']:.2f}  "
            f"sim_threshold={self._calib['sim_threshold']:.2f}  "
            f"soft_node_sim={self._calib['soft_node_sim']:.2f}  "
            f"coverage_gate={self._calib['coverage_gate']:.2f}")

        # Step 3
        complex_model, E = self._step3(Gd)

        # Step 4
        Ud, Vd, Th = self._step4(Gp, Gd, complex_model)

        # Step 5
        nie_results = self._step5(Gp, Ud, Vd, Th)

        # JIT: wait for Ga (no duplicate builds)
        Ga = self._get_Ga_jit(Ga_future)

        # Step 6
        result = self._step6(nie_results, Ga, E)

        if isinstance(result, dict) and "text" in result:
            print("\n=== GENERATED NARRATIVE (preview) ===\n")
            print(result["text"][:1200] + ("..." if len(result["text"]) > 1200 else ""))

        return result


# -------------------------
# CLI (single command)
# -------------------------
app = typer.Typer(help="End-to-end SMAR+NIE Orchestrator (cache-free)")

@app.command("run")
def cli_run(
    prompt: str = typer.Option(..., help="User prompt (text context)"),
    seeds_csv: str = typer.Option(..., help="Comma-separated analogy seed list"),
    out_json: Path = typer.Option(Path("artifacts/runs/orchestrator_result.json"), help="Where to save outputs"),
    echo_text: bool = typer.Option(True, help="Print generated narrative to stdout"),
    # knobs
    quick: bool = typer.Option(False, help="Fast iteration mode (smaller budgets/epochs)"),
    max_workers: int = typer.Option(2, help="Parallel workers (for background Ga)"),
    epochs: Optional[int] = typer.Option(100, help="Override KGE epochs"),
    llm_temperature: float = typer.Option(0.2, help="LLM temperature for Step 1 & Step 6"),
    embed_batch: int = typer.Option(100, help="Embedding batch size"),
):
    analogy_seeds = [s.strip() for s in seeds_csv.split(",") if s.strip()]

    orch = Orchestrator(
        user_prompt=prompt,
        analogy_seeds=analogy_seeds,
        quick=quick,
        max_workers=max_workers,
        epochs_override=epochs,
        llm_temperature=llm_temperature,
        embed_batch=embed_batch,
    )

    result = orch.orchestrate()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    # robust save to JSON
    out_json.write_text(_safe_json_dumps(result), encoding="utf-8")

    if echo_text and isinstance(result, dict) and "text" in result:
        print("\n=== GENERATED NARRATIVE ===\n")
        print(result["text"])

    typer.echo(f"Saved → {out_json}")

def cli():
    app()

if __name__ == "__main__":
    cli()