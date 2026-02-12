from __future__ import annotations
from typing import List, Dict, Any, Callable, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import networkx as nx
from smar_nie.smar.smar import SMAR

from smar_nie.llm_translation.llm_translation_utils import translate_with_azure_chat
from smar_nie.prompts.llm_translation_prompt import build_multi_output_narrative, build_single_output_narrative


class SMARRunner:
    def __init__(self):
        pass

    @staticmethod
    def single_output_narrative(
        nie_result: Dict[str, Any],
        Ga: nx.DiGraph,
        embed_func: Callable,
        task_context: str,
        model_embeddings: Dict[str, Any],
        chat_client=None,
        chat_deployment: Optional[str] = None,
    ) -> Dict[str, Any]:
        smar = SMAR(nie_result, Ga, embed_func, task_context, model_embeddings)
        item = smar.run_smar_on_nie_result(nie_result)
        prompt = build_single_output_narrative(task_context, item["G"], item["mapping"], item["ga_edges"])
        out = {"prompt": prompt, "mapping": item["mapping"], "ga_edges": item["ga_edges"], "G": item["G"]}
        if chat_client and chat_deployment:
            text = translate_with_azure_chat(chat_client, chat_deployment, prompt)
            out["text"] = text
        return out

    @staticmethod
    def multi_output_narrative(
        nie_results: List[Dict[str, Any]],
        Ga: nx.DiGraph,
        embed_func: Callable,
        task_context: str,
        model_embeddings: Dict[str, Any],
        k: int = 5,
        selection_key: str = "score",
        chat_client=None,
        chat_deployment: Optional[str] = None,
        max_workers: int = 15,
    ) -> Dict[str, Any]:
        
        smar = SMAR(Ga, embed_func, task_context, model_embeddings)
        chosen = smar.select_top_k_nie(nie_results, k=k, key=selection_key)
        # TODO: Added parallizability but it increases time complexity for current cases
        # TODO: Might think later on adding this afterwards.
        items = []
        for rec in chosen:
            items.append(smar.run_smar_on_nie_result(rec))
        # items: List[Dict[str, Any]] = []
        # if chosen:
        #     with ThreadPoolExecutor(max_workers=min(max_workers, len(chosen))) as pool:
        #         futs = {pool.submit(smar.run_smar_on_nie_result, rec): rec for rec in chosen}
        #         for fut in as_completed(futs):
        #             try:
        #                 items.append(fut.result())
        #             except Exception:
        #                 # best-effort: skip a failing item
        #                 continue
        prompt = build_multi_output_narrative(task_context, items)
        out = {"prompt": prompt, "items": items}
        if chat_client and chat_deployment:
            text = translate_with_azure_chat(chat_client, chat_deployment, prompt)
            out["text"] = text
        return out
