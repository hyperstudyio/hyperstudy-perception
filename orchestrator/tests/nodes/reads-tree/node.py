from pathlib import Path

from perception_node import Node, NodeError

with Node() as node:
    if node.config["fail_unless"] and not Path(node.config["fail_unless"]).exists():
        raise NodeError("input", "failing until told otherwise")
    tree = node.input("assets")
    node.write_json("out", "out.json", {"value": sum(1 for p in tree.rglob("*") if p.is_file())})
