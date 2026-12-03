from pathlib import Path
from pyvis.network import Network


def visualize_graph(graph, output_file="outputs/graphs/patient_graph.html"):
    network = Network(
        height="750px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#000000",
        cdn_resources="remote"
    )

    color_map = {
        "Patient": "#E74C3C",
        "Admission": "#3498DB",
        "admission": "#3498DB",
        "diagnosis": "#9B59B6",
        "lab": "#F39C12",
        "treatment": "#2ECC71",
        "outcome": "#95A5A6"
    }

    for node, data in graph.nodes(data=True):
        node_type = data.get("node_type", "unknown")
        label = data.get("event_name", node)

        network.add_node(
            node,
            label=str(label),
            title=str(data),
            color=color_map.get(node_type, "#BDC3C7")
        )

    for source, target, data in graph.edges(data=True):
        network.add_edge(
            source,
            target,
            label=data.get("relation", "")
        )

    html = network.generate_html()

    if output_file:
        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as file:
            file.write(html)

    return html