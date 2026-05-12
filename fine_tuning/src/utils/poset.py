from typing import Optional, Union
import networkx as nx
import matplotlib.pyplot as plt
import csv
from pathlib import Path

import numpy as np


class Poset:
    def __init__(self, edges: list[tuple[str, str]], label_map: dict[str, str]):
        """Initialize a poset from edges and label mapping."""
        self.graph = nx.DiGraph()
        self.graph.add_edges_from(edges)
        self.label_map = label_map

        all_ids = set(self.graph.nodes)
        missing = all_ids - set(label_map.keys())
        if missing:
            raise ValueError(f"Missing labels for: {missing}")

        if not nx.is_directed_acyclic_graph(self.graph):
            cycles = list(nx.simple_cycles(self.graph))
            cycle_str = (
                " -> ".join(map(str, cycles[0] + [cycles[0][0]]))
                if cycles
                else "unknown"
            )
            raise ValueError(
                f"Graph must be acyclic (DAG) to represent a valid poset. Cycle found: {cycle_str}"
            )

        self.hasse = nx.transitive_reduction(self.graph)
        self._upper_cache: dict[str, set[str]] = {}
        self._lower_cache: dict[str, set[str]] = {}

    @classmethod
    def from_csv(
        cls, edge_path: Union[str, Path], label_path: Union[str, Path]
    ) -> "Poset":
        """Load a poset from edge and label CSV files."""
        edges = []
        try:
            with open(edge_path, newline="") as f:
                reader = csv.DictReader(f)
                if (
                    "source" not in reader.fieldnames
                    or "target" not in reader.fieldnames
                ):
                    raise ValueError("Edge CSV must have 'source' and 'target' columns")
                for row in reader:
                    edges.append((row["source"], row["target"]))
        except FileNotFoundError:
            raise FileNotFoundError(f"Edge file not found: {edge_path}")

        label_map = {}
        try:
            with open(label_path, newline="") as f:
                reader = csv.DictReader(f)
                if "id" not in reader.fieldnames or "label" not in reader.fieldnames:
                    raise ValueError("Label CSV must have 'id' and 'label' columns")
                for row in reader:
                    label_map[row["id"]] = row["label"]
        except FileNotFoundError:
            raise FileNotFoundError(f"Label file not found: {label_path}")

        return cls(edges, label_map)

    def _validate_element(self, id_: str) -> None:
        """Raise if element is not in the poset."""
        if id_ not in self.graph.nodes:
            raise ValueError(f"Element '{id_}' not found in the poset")

    def label(self, id_: str) -> str:
        """Return the label of an element."""
        self._validate_element(id_)
        return self.label_map[id_]

    def ids(self, label: str) -> set[str]:
        """Return all element IDs that have the given label."""
        return {id_ for id_, lbl in self.label_map.items() if lbl == label}

    def elements(self) -> set[str]:
        """Return all element IDs."""
        return set(self.graph.nodes)

    def covers(self, id_: str) -> set[str]:
        """Return immediate successors of the element."""
        self._validate_element(id_)
        return set(self.hasse.successors(id_))

    def covered_by(self, id_: str) -> set[str]:
        """Return immediate predecessors of the element."""
        self._validate_element(id_)
        return set(self.hasse.predecessors(id_))

    def upper_closure(self, ids: Union[str, set[str]]) -> set[str]:
        """Return all elements ≥ the given element(s)."""
        if isinstance(ids, str):
            ids = {ids}

        result = set()
        for id_ in ids:
            self._validate_element(id_)
            if id_ in self._upper_cache:
                result.update(self._upper_cache[id_])
            else:
                closure = nx.descendants(self.graph, id_).union({id_})
                self._upper_cache[id_] = closure
                result.update(closure)

        return result

    def lower_closure(self, ids: Union[str, set[str]]) -> set[str]:
        """Return all elements ≤ the given element(s)."""
        if isinstance(ids, str):
            ids = {ids}

        result = set()
        for id_ in ids:
            self._validate_element(id_)
            if id_ in self._lower_cache:
                result.update(self._lower_cache[id_])
            else:
                closure = nx.ancestors(self.graph, id_).union({id_})
                self._lower_cache[id_] = closure
                result.update(closure)

        return result

    def is_minimal(self, id_: str) -> bool:
        """Check if the element has no predecessors."""
        self._validate_element(id_)
        return self.in_degree(id_) == 0

    def is_maximal(self, id_: str) -> bool:
        """Check if the element has no successors."""
        self._validate_element(id_)
        return self.out_degree(id_) == 0

    def in_degree(self, id_: str) -> int:
        """Return number of immediate predecessors."""
        self._validate_element(id_)
        return self.graph.in_degree(id_)

    def out_degree(self, id_: str) -> int:
        """Return number of immediate successors."""
        self._validate_element(id_)
        return self.graph.out_degree(id_)

    def minimal_elements(self) -> set[str]:
        """Return all minimal elements."""
        return {node for node in self.graph.nodes if self.is_minimal(node)}

    def maximal_elements(self) -> set[str]:
        """Return all maximal elements."""
        return {node for node in self.graph.nodes if self.is_maximal(node)}

    def minimal_dist_matrix(self) -> tuple[np.ndarray, dict[str, int]]:
        """
        Return (D, idx) where

        D   – |L|×|L| ndarray with shortest *undirected* path lengths
              between the poset’s minimal elements (the labels you predict).
              ``D[i, j] == 0``  ⇔  same node
        idx – dict {node_id -> row/col index in D}

        Result is cached after the first call, so subsequent calls are ~O(1).
        """
        # ----------- use the cached version if available ------------
        if hasattr(self, "_min_dmat"):
            return self._min_dmat, self._min_index

        leaves = list(self.minimal_elements())          # ❶ only minimal elems
        L      = len(leaves)
        idx    = {node: k for k, node in enumerate(leaves)}

        # ----------- create an undirected view of the DAG -----------
        # Needed so siblings become connected via their LCA.
        UG = self.hasse.to_undirected() if hasattr(self, "hasse") else self.graph.to_undirected()

        # Initialise with ∞; fill in distances we discover
        D = np.full((L, L), np.inf)

        # ----------- BFS from each minimal element ------------------
        # For sparse DAGs (<~3000 leaves) this is often faster than Floyd–Warshall.
        for u in leaves:
            u_idx = idx[u]
            # single-source shortest paths from u
            for v, d in nx.single_source_shortest_path_length(UG, u).items():
                if v in idx:                      # restrict to minimal elements
                    v_idx           = idx[v]
                    D[u_idx, v_idx] = d
                    D[v_idx, u_idx] = d           # symmetry

        # Diagonal zeros;
        np.fill_diagonal(D, 0)

        # ----------- cache & return --------------------------------
        self._min_dmat  = D
        self._min_index = idx
        return D, idx

    def height(self) -> int:
        """Return length of longest chain."""
        if not self.graph.nodes:
            return 0
        return nx.dag_longest_path_length(self.graph)

    def topological_sort(self) -> list[str]:
        """Return elements in topological order."""
        return list(nx.topological_sort(self.graph))

    def leq(self, a: str, b: str) -> bool:
        """Return True if a ≤ b in the poset."""
        self._validate_element(a)
        self._validate_element(b)
        if a == b:
            return True
        return b in nx.descendants(self.graph, a)

    def geq(self, a: str, b: str) -> bool:
        """Return True if a ≥ b in the poset."""
        self._validate_element(a)
        self._validate_element(b)
        if a == b:
            return True
        return a in nx.descendants(self.graph, b)

    def incomparable(self, a: str, b: str) -> bool:
        """Return True if a and b are incomparable."""
        return not (self.leq(a, b) or self.geq(a, b))

    def visualize(
        self,
        highlight_sets: Optional[dict[str, set[str]]] = None,
        colors: Optional[dict[str, str]] = None,
        title: str = "Hasse Diagram of the Poset",
        figsize: tuple[int, int] = (8, 6),
        save_path: Optional[str] = None,
        layout: str = "dot",
        format: str = "png",
    ) -> plt.Figure:
        """Draw the Hasse diagram with optional sets of highlighted nodes.

        Parameters:
            highlight_sets: Dictionary mapping set names to sets of node IDs to highlight
                Example: {'true_labels': {'A', 'B'}, 'predicted': {'A', 'C'}}
            colors: Dictionary mapping set names to colors
                Example: {'true_labels': 'lightgreen', 'predicted': 'lightblue'}
                If not provided, default colors will be used
            title: Title for the figure
            figsize: Size of the figure (width, height)
            save_path: If provided, save figure to this path
            layout: Layout algorithm ('dot', 'pydot', 'spring')
            format: Output format ('png', 'pdf', 'svg'). Use 'pdf' for LaTeX inclusion.
        """
        plt.rcParams["text.usetex"] = True  # Latex-style fonts
        pos = None

        # For backward compatibility
        if highlight_sets is None:
            highlight_sets = {}

        if colors is None:
            # Default colors for up to 5 sets
            default_colors = {
                "set1": "lightblue",
                "set2": "lightgreen",
                "set3": "lightyellow",
                "set4": "lightpink",
                "set5": "lightgray",
            }

            colors = {}
            for i, set_name in enumerate(highlight_sets.keys()):
                if i < 5:
                    colors[set_name] = default_colors[f"set{i+1}"]
                else:
                    # Fallback for more than 5 sets
                    colors[set_name] = "white"

        if layout == "dot" and self.hasse.number_of_edges() > 0:
            try:
                pos = nx.nx_agraph.graphviz_layout(
                    self.hasse, prog="dot", args="-Grankdir=BT"
                )
            except ImportError:
                layout = "pydot"

        if layout == "pydot" and self.hasse.number_of_edges() > 0:
            try:
                pos = nx.nx_pydot.pydot_layout(self.hasse, prog="dot")
            except ImportError:
                layout = "spring"

        if pos is None or self.hasse.number_of_edges() == 0:
            pos = nx.spring_layout(self.hasse, seed=42)

        labels = {node: self.label_map[node] for node in self.hasse.nodes}

        fig, ax = plt.subplots(figsize=figsize)

        # Draw edges first to prevent overlap
        nx.draw_networkx_edges(self.hasse, pos, arrows=False, width=1.2, ax=ax)

        # Add a legend for the highlighted sets
        legend_elements = []
        if highlight_sets:
            from matplotlib.patches import Patch

            # Add entries for individual sets
            for set_name, color in colors.items():
                if set_name in highlight_sets:
                    legend_elements.append(
                        Patch(facecolor=color, edgecolor="black", label=set_name)
                    )

            # Check if we have any overlapping nodes
            has_overlap = any(
                len(
                    [
                        set_name
                        for set_name, node_set in highlight_sets.items()
                        if node in node_set
                    ]
                )
                > 1
                for node in self.hasse.nodes
            )

            # Add a legend entry for overlapping elements
            if has_overlap and len(highlight_sets) > 1:
                legend_elements.append(
                    Patch(facecolor="#90EE90", edgecolor="black", label="Overlap")
                )

        # Determine node colors based on set membership
        for node, (x, y) in pos.items():
            # Check which sets this node belongs to
            node_sets = [
                set_name
                for set_name, node_set in highlight_sets.items()
                if node in node_set
            ]

            fontweight = "bold" if node_sets else "normal"

            # Determine node color based on set membership
            if not node_sets:
                facecolor = "white"  # Default color for nodes not in any set
            elif len(node_sets) == 1:
                # Node belongs to exactly one set
                facecolor = colors[node_sets[0]]
            else:
                # Node belongs to multiple sets - create a hatched or mixed appearance
                # Using a different default color to indicate overlap
                facecolor = "#90EE90"  # Distinct color for nodes in multiple sets

            # Draw the node with appropriate styling
            ax.text(
                x,
                y,
                labels[node],
                fontsize=10,
                ha="center",
                va="center",
                fontweight=fontweight,
                bbox=dict(
                    boxstyle="round,pad=0.4",
                    facecolor=facecolor,
                    edgecolor="black",
                    linewidth=1,
                ),
            )

        # Add legend if we have highlighted sets
        if legend_elements:
            ax.legend(handles=legend_elements, loc="upper right")

        ax.set_title(title, fontsize=12)
        ax.axis("off")
        plt.tight_layout()

        if save_path:
            # If no extension is provided in save_path, use the format parameter
            if "." not in save_path.split("/")[-1]:
                save_path = f"{save_path}.{format}"

            # For PDF output, we may want to set additional parameters for LaTeX compatibility
            if format == "pdf" or save_path.endswith(".pdf"):
                plt.savefig(save_path, bbox_inches="tight", format="pdf", dpi=300)
            else:
                plt.savefig(save_path, bbox_inches="tight")

        return fig

    def visualize_radial_tree(
        self,
        root_elements: Optional[set[str]] = None,
        figsize: tuple[int, int] = (14, 14),
        title: Optional[str] = "Radial Tree Visualization",
        highlight_sets: Optional[dict[str, set[str]]] = None,
        colors: Optional[dict[str, str]] = None,
        node_color: Optional[dict[str, str]] = None,
        scalar_mappable=None,
        overlap_color: str = "#90EE90",
        edge_color: str = "black",
        font_size: int = 9,
        radial_spacing: float = 4.0,
        min_dist: float = 0.8,
        radial_weight: float = 0.2,
        collision_iterations: int = 100,
        save_path: Optional[str] = None,
        dpi: int = 300,
    ) -> plt.Figure:
        """Draw a radial Hasse diagram with logic identical to ``visualize`` for node colouring.

        Parameters
        ----------
        root_elements
            A set of maximal elements to be placed on the outer‑most circle.  If *None*
            (default) all maximal elements are used.
        figsize, title, edge_color, font_size, radial_spacing, min_dist, radial_weight,
        collision_iterations, save_path, dpi
            See ``Poset.visualize`` for details.
        highlight_sets, colors, overlap_color
            Same semantics as in :py:meth:`Poset.visualize`.  *colors* can be omitted – a
            deterministic pastel palette is then chosen for up to five sets.  Whenever a
            node belongs to more than one highlighted set, *overlap_color* is used.
        """
        import matplotlib.pyplot as plt
        import numpy as np

        # ---------- prepare nodes -------------------------------------------------
        if root_elements is None:
            root_elements = self.maximal_elements()

        root_elements = sorted(root_elements)
        pos: dict[str, np.ndarray] = {}
        node_color = node_color or {}

        def assign_radial(node: str, depth: int, a_min: float, a_max: float):
            children = sorted(self.covered_by(node))
            mid = (a_min + a_max) / 2.0
            pos[node] = np.array(
                [
                    depth * radial_spacing * np.cos(mid),
                    depth * radial_spacing * np.sin(mid),
                ]
            )
            if not children:
                return
            span = (a_max - a_min) / len(children)
            for i, c in enumerate(children):
                assign_radial(c, depth + 1, a_min + i * span, a_min + (i + 1) * span)

        step = 2 * np.pi / max(len(root_elements), 1)
        for i, r in enumerate(root_elements):
            assign_radial(r, 1, i * step, (i + 1) * step)

        # ---------- simple force to avoid overlaps --------------------------------
        def relax(p: dict[str, np.ndarray]):
            keys = list(p)
            pts = np.stack([p[k] for k in keys])
            original = pts.copy()
            for _ in range(collision_iterations):
                disp = np.zeros_like(pts)
                for i in range(len(pts)):
                    delta = pts[i] - pts  # vector to every other point
                    dist = np.linalg.norm(delta, axis=1)
                    mask = (dist < min_dist) & (dist > 1e-9)
                    push = (delta[mask].T / dist[mask] * (min_dist - dist[mask])).T
                    disp[i] += push.sum(axis=0) * 0.5
                disp += radial_weight * (original - pts)
                pts += disp
            return {k: pts[i] for i, k in enumerate(keys)}

        pos = relax(pos)

        # ---------- colour handling ----------------------------------------------
        highlight_sets = highlight_sets or {}

        # default pastel palette up to five sets
        if colors is None:
            palette = [
                "#add8e6",  # light blue
                "#90ee90",  # light green
                "#fffacd",  # light yellow
                "#ffb6c1",  # light pink
                "#d3d3d3",  # light grey
            ]
            colors = {k: palette[i % 5] for i, k in enumerate(highlight_sets)}

        # ---------- draw ----------------------------------------------------------
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        ax.axis("off")

        # edges first (behind nodes)
        for u, v in self.hasse.edges():
            ax.plot(*zip(pos[u], pos[v]), color=edge_color, linewidth=1, zorder=1)

        labels = {n: self.label_map[n] for n in self.hasse.nodes}

        for node, (x, y) in pos.items():
            membership = [s for s, elems in highlight_sets.items() if node in elems]
            if not membership:
                face = "white"
            elif len(membership) == 1:
                face = colors[membership[0]]
            else:
                face = overlap_color
            
            # —— choose face colour ——————————————————————————
            if node in node_color:
                face = node_color[node]
            else:
                membership = [s for s, elems in highlight_sets.items() if node in elems]
                if not membership:
                    face = "white"
                elif len(membership) == 1:
                    face = colors[membership[0]]
                else:
                    face = overlap_color
            # ————————————————————————————————————————————————

            ax.text(
                x,
                y,
                labels[node],
                fontsize=font_size,
                ha="center",
                va="center",
                zorder=3,
                bbox=dict(boxstyle="round,pad=0.4", facecolor=face, edgecolor="black"),
            )

        # legend ------------------------------------------------------------------
        if highlight_sets:
            from matplotlib.patches import Patch

            patches = [
                Patch(facecolor=colors[s], edgecolor="black", label=s)
                for s in highlight_sets
            ]
            if any(
                sum(node in s for s in highlight_sets.values()) > 1
                for node in self.hasse.nodes
            ):  # overlaps present
                patches.append(
                    Patch(facecolor=overlap_color, edgecolor="black", label="Overlap"),
                )
            ax.legend(handles=patches, loc="upper right")

        if scalar_mappable is not None:
            cbar = plt.colorbar(scalar_mappable, ax=ax,
                                fraction=0.046, pad=0.04)
            cbar.set_label("Hierarchical Fβ", rotation=270, labelpad=15)

        if title:
            ax.set_title(title, fontsize=font_size + 2)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=dpi)

        return fig

    def induced_subposet(self, ids: set[str]) -> "Poset":
        """Return a subposet induced by the given element IDs."""
        for id_ in ids:
            self._validate_element(id_)

        sub_edges = [(u, v) for u, v in self.graph.edges if u in ids and v in ids]
        sub_label_map = {id_: self.label_map[id_] for id_ in ids}

        # Manually construct the poset
        poset = Poset.__new__(Poset)  # Bypass __init__
        poset.graph = nx.DiGraph()
        poset.graph.add_nodes_from(ids)
        poset.graph.add_edges_from(sub_edges)
        poset.label_map = sub_label_map

        if not nx.is_directed_acyclic_graph(poset.graph):
            raise ValueError("Induced subposet is not a DAG")

        poset.hasse = nx.transitive_reduction(poset.graph)
        poset._upper_cache = {}
        poset._lower_cache = {}
        return poset

    def __len__(self) -> int:
        """Return number of elements."""
        return len(self.graph.nodes)

    def __contains__(self, id_: str) -> bool:
        """Check if element exists."""
        return id_ in self.graph.nodes

    def __str__(self) -> str:
        """Short description of the poset."""
        return f"Poset with {len(self)} elements and {len(self.graph.edges)} relations"
