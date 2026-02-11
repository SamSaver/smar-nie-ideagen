from __future__ import annotations
import json
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import networkx as nx

# TF/Keras + AmpliGraph (pinned in your env to TF 2.12 / AmpliGraph 2.1.0)
from tensorflow.keras.optimizers import Adam
from ampligraph.latent_features.regularizers import get as get_regularizer
from ampligraph.latent_features import ScoringBasedEmbeddingModel

from smar_nie.nie.triple_utils import nx_to_triples

import typer

Triple = Tuple[str, str, str]
app = typer.Typer(help="Train ComplEx embeddings over Gd and export E/R matrices.")


def _set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        # Optional: enforce determinism further (may reduce performance)
        # os.environ["TF_DETERMINISTIC_OPS"] = "1"
    except Exception:
        pass


class ModelTrainer:
    def __init__(self, Gd: nx.DiGraph):
        self.Gd = Gd

    # ----------------------------
    # Build & compile ComplEx
    # ----------------------------
    @staticmethod
    def build_and_compile_complex(
        k: int = 50,          # Paper 150
        eta: int = 20,        # Paper 50
        lr: float = 1e-3,     # Paper 1e-4
        p: int = 3,
        lmbda: float = 1e-4,  # Paper 1e-5
        seed: int = 42,
    ):
        model = ScoringBasedEmbeddingModel(
            eta=eta,
            k=k,
            scoring_type="ComplEx",
            seed=seed,
        )
        optimizer   = Adam(learning_rate=lr)
        regularizer = get_regularizer("LP", {"p": p, "lambda": lmbda})
        model.compile(loss="nll", optimizer=optimizer, entity_relation_regularizer=regularizer)
        return model

    # ----------------------------
    # Fit on ALL + reciprocals
    # ----------------------------
    @staticmethod
    def fit_complex(
        model,
        triples: List[Triple],
        epochs: int = 200,
        batch_size: int = 256,
        verbose: bool = True,
    ):
        if len(triples) == 0:
            raise ValueError("No triples to train on (Gd produced 0 unique triples).")
        X = np.array(triples, dtype=object)

        # Add reciprocals **only for training** (not exported)
        X_recip = np.stack([X[:, 2], X[:, 1] + "_inv", X[:, 0]], axis=1)
        X_all = np.vstack([X, X_recip]).astype(object)

        history = model.fit(X_all, batch_size=batch_size, epochs=epochs, verbose=verbose)
        return history

    # ----------------------------
    # Export embeddings
    # ----------------------------
    @staticmethod
    def export_embeddings(model) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        n_e = model.get_count("e")
        n_r = model.get_count("r")
        all_entities = model.get_indexes(list(range(n_e)), "e", "ind2raw")
        all_relations = model.get_indexes(list(range(n_r)), "r", "ind2raw")
        E_mat = model.get_embeddings(all_entities, "e")
        R_mat = model.get_embeddings(all_relations, "r")
        E = {e: E_mat[i] for i, e in enumerate(all_entities)}
        R = {r: R_mat[i] for i, r in enumerate(all_relations)}
        return E, R

    # ----------------------------
    # High-level
    # ----------------------------
    def train(
        self,
        k: int = 50,
        eta: int = 20,
        lr: float = 1e-3,
        p: int = 3,
        lmbda: float = 1e-4,
        seed: int = 42,
        epochs: int = 200,
        batch_size: int = 256,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        triples = nx_to_triples(self.Gd)
        model = self.build_and_compile_complex(k=k, eta=eta, lr=lr, p=p, lmbda=lmbda, seed=seed)
        history = self.fit_complex(model, triples, epochs=epochs, batch_size=batch_size, verbose=verbose)
        E, R = self.export_embeddings(model)
        return {"model": model, "E": E, "R": R, "history": history.history, "triples": triples}


# ----------------------------
# I/O helpers
# ----------------------------
def _load_graph(graphml_in: Optional[Path], graph_pickle_in: Optional[Path]) -> nx.Graph:
    if bool(graphml_in) == bool(graph_pickle_in):
        raise typer.BadParameter("Provide exactly one of --graphml-in or --graph-pickle-in")
    if graphml_in:
        return nx.read_graphml(graphml_in)
    else:
        import pickle
        with open(graph_pickle_in, "rb") as f:
            return pickle.load(f)


def _save_embeddings(out_dir: Path, E: Dict[str, np.ndarray], R: Dict[str, np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "E.pkl", "wb") as f:
        import pickle
        pickle.dump(E, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out_dir / "R.pkl", "wb") as f:
        import pickle
        pickle.dump(R, f, protocol=pickle.HIGHEST_PROTOCOL)


def _save_metadata(out_dir: Path, config: Dict[str, Any], history: Dict[str, Any], n_triples: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "stats.json").write_text(json.dumps({"n_triples": n_triples}, indent=2), encoding="utf-8")


# ----------------------------
# CLI
# ----------------------------
@app.command("train")
def cli_train(
    graphml_in: Optional[Path] = typer.Option(None, exists=True, help="Input Gd as GraphML"),
    graph_pickle_in: Optional[Path] = typer.Option(None, exists=True, help="Input Gd as pickle (preserves tuple IDs)"),
    out_dir: Path = typer.Option(Path("artifacts/embeddings/complEx_run"), help="Output directory"),
    # hyperparams
    k: int = typer.Option(50, help="ComplEx embedding size"),
    eta: int = typer.Option(20, help="Negatives per positive (eta)"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    p: int = typer.Option(3, help="LP regularizer p"),
    lmbda: float = typer.Option(1e-4, help="LP regularizer lambda"),
    seed: int = typer.Option(42, help="Random seed"),
    epochs: int = typer.Option(200, help="Epochs"),
    batch_size: int = typer.Option(256, help="Batch size"),
    verbose: bool = typer.Option(False, help="Keras verbose flag"),
):
    """
    Train ComplEx embeddings on Gd and export E/R pickles + run metadata.
    """
    _set_seed(seed)
    Gd = _load_graph(graphml_in, graph_pickle_in)

    trainer = ModelTrainer(Gd)
    result = trainer.train(
        k=k, eta=eta, lr=lr, p=p, lmbda=lmbda, seed=seed,
        epochs=epochs, batch_size=batch_size, verbose=verbose
    )

    _save_embeddings(out_dir, result["E"], result["R"])
    _save_metadata(
        out_dir,
        config={
            "k": k, "eta": eta, "lr": lr, "p": p, "lambda": lmbda,
            "seed": seed, "epochs": epochs, "batch_size": batch_size
        },
        history=result["history"],
        n_triples=len(result["triples"]),
    )

    # Optional: persist model itself (AmpliGraph models are usually picklable;
    # if not in your env, feel free to comment this out)
    try:
        import pickle
        with open(out_dir / "model.pkl", "wb") as f:
            pickle.dump(result["model"], f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:
        typer.secho(f"WARNING: could not pickle model: {e}", fg=typer.colors.YELLOW)

    typer.secho(f"Saved embeddings to: {out_dir}", fg=typer.colors.GREEN)


def cli():
    app()


if __name__ == "__main__":
    cli()