from typing import Dict, List, Tuple
import networkx as nx


def _node_label(G: nx.DiGraph, n: str) -> str:
    return str(G.nodes[n].get("label", n))

def build_single_output_narrative(
    task_context: str,
    G_src: nx.DiGraph,
    mapping_src_to_ga: Dict[str, str],
    ga_edges_imported: List[Tuple[str, str, str, str]]
) -> str:
    # SOURCE nodes
    src_node_lines = []
    for n in G_src.nodes():
        lbl = _node_label(G_src, n)
        origin = G_src.nodes[n].get("origin","")
        src_node_lines.append(f"- {lbl}" + (f"  (origin={origin})" if origin else ""))

    # SOURCE edges
    src_edge_lines = []
    for u, v, d in G_src.edges(data=True):
        u_lbl, v_lbl = _node_label(G_src, u), _node_label(G_src, v)
        rel = d.get("rel","rel")
        src = d.get("source", set())
        src_str = ",".join(sorted(list(src))) if isinstance(src, set) else (src or "")
        src_edge_lines.append(f"- ({u_lbl}) -[{rel}; src={src_str}]-> ({v_lbl})")

    # MAPPING pairs
    mapping_lines = [f"- {_node_label(G_src, s)}  →  {g}" for s, g in mapping_src_to_ga.items()]
    # ANALOGY edges
    analogy_edge_lines = [f"- ({a}) -[{rel}; src={src}]-> ({b})" for (a,b,rel,src) in ga_edges_imported]
    if not analogy_edge_lines: analogy_edge_lines = ["- (none)"]

    return f"""
You are an expert research assistant.

Goal
Write one short analogy-driven idea narrative (6-10 sentences) that explains and justifies a potential solution in the SOURCE domain by explicitly comparing it to patterns in the ANALOGY domain.

Strict constraints
- Ground the narrative ONLY in the entities/relations and mapping I provide. Do not introduce new entities outside this list.
- Use 2-4 explicit “analogy bridges” of the form “Just as [ANALOGY_X] …, so [SOURCE_Y] …”.
- If an edge has source=ANALOGY or ANALOGY_BRIDGE, phrase it as analogy evidence; if source=ANALOGY_SYNTH, hedge appropriately (“hypothesize”, “explore whether”).
- End with a single testable next step in the SOURCE domain (≤ 20 words).

SOURCE domain context
{task_context}

SOURCE subgraph (entities with optional origin):
{chr(10).join(src_node_lines) if src_node_lines else "- (none)"}

SOURCE relations (u -[rel; src]-> v):
{chr(10).join(src_edge_lines) if src_edge_lines else "- (none)"}

ANALOGY mapping (SOURCE → ANALOGY):
{chr(10).join(mapping_lines) if mapping_lines else "- (none)"}

ANALOGY relations imported or bridged (a -[rel; src]-> b):
{chr(10).join(analogy_edge_lines)}

Write:
- One cohesive paragraph using explicit “just as … so …” constructions, weaving the mapping pairs into the narrative.
- Mention at least two mapping pairs by name (both source and analogy terms).
- Conclude with one actionable, testable next step (prefixed “Next step:”).
""".strip()

def build_multi_output_narrative(
    task_context: str,
    items: List[Dict]  # each: {"G": nx.DiGraph, "mapping": Dict, "ga_edges": List[(a,b,rel,src)]}
) -> str:
    """
    Combines multiple SMAR outputs into a single narrative that weaves several analogies.
    """
    blocks = []
    for i, it in enumerate(items, 1):
        G = it["G"]; mapping = it["mapping"]; ga_edges = it.get("ga_edges", [])
        # nodes (brief, only list)
        nodes_line = ", ".join(sorted({_node_label(G, n) for n in G.nodes()}))
        # mapping pairs
        map_lines = [f"- {_node_label(G, s)}  →  {g}" for s, g in mapping.items()]
        # analogy edges
        ga_lines = [f"- ({a}) -[{rel}; src={src}]-> ({b})" for (a,b,rel,src) in ga_edges]
        if not ga_lines: ga_lines = ["- (none)"]
        block = f"""
Pathway {i}
SOURCE entities: {nodes_line}
ANALOGY mapping:
{chr(10).join(map_lines) if map_lines else "- (none)"}
ANALOGY relations:
{chr(10).join(ga_lines)}
""".rstrip()
        blocks.append(block)

    return f"""
You are an expert research assistant.

Goal
Write one cohesive analogy-driven idea narrative (8-14 sentences) that synthesizes multiple SOURCE pathways by comparing them to patterns in an ANALOGY domain.

Strict constraints
- Use 3-6 explicit “just as [ANALOGY] …, so [SOURCE] …” bridges across the different pathways.
- Ground ONLY in the provided entities, SOURCE→ANALOGY mappings, and ANALOGY relations. No new entities.
- If an edge has source=ANALOGY_SYNTH, hedge appropriately.
- Conclude with 2-3 testable next steps (bulleted, ≤ 20 words each) that cut across the pathways.

SOURCE domain context (shared)
{task_context}

Pathway evidence
{chr(10).join(blocks)}

Write:
- A single flowing narrative (no headings), weaving multiple analogy bridges.
- End with a mini list titled "Next steps:" containing 2-3 cross-cutting, testable actions.
""".strip()