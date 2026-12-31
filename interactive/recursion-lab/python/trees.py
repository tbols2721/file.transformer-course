def node(name, value, children=()):
    return {"name": name, "value": value,
            "children": list(children)}

def validate_tree(root):
    seen = set()
    def check(t, depth):
        if id(t) in seen or depth > 4 or len(seen) >= 12:
            raise ValueError("Use 1–12 unique nodes, depth at most 4")
        seen.add(id(t))
        if type(t["value"]) is not int or not 0 <= t["value"] <= 20:
            raise ValueError("Weights must be integers from 0 to 20")
        for child in t["children"]:
            check(child, depth + 1)
    check(root, 1)

def tree_total(t):
    total = t["value"]
    for child in t["children"]:  # left-to-right order
        total += tree_total(child)
    return total               # leaf: empty loop

tree = node("A", 2, [
    node("B", 3, [node("D", 7), node("E", 11)]),
    node("C", 5, [node("F", 13)])])
validate_tree(tree)  # validate before running
print(tree_total(tree))  # 41
