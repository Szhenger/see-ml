"""Runs an export_model.py's own __main__ block with read_smf_graph wrapped to plant one defect the reader
would see in a written file. Evidence for the record, not a test. usage: plant_all.py PLANT SCRIPT ARGS..."""
import sys
plant, path = sys.argv.pop(1), sys.argv.pop(1)
src = open(path).read()
guard = '\nif __name__ == "__main__":\n'
if src.count(guard) != 1:
    raise SystemExit("plant_all.py: %d main guards, not one" % src.count(guard))
head, _, main = src.partition(guard)
ns = {"__name__": "export_model", "__file__": path}
exec(compile(head, path, "exec"), ns)
real = ns["read_smf_graph"]
def first(g, kind):
    return next(op for op in g["ops"] if op["kind"] == kind)
def change(g):
    if plant == "unproduced":
        g["ops"][-1]["inputs"][0] = "written_by_nothing"
    elif plant == "no_heads":
        first(g, ns["OP_ROPE"])["attr0"] = 0
    elif plant == "swapped":
        first(g, ns["OP_EMBEDDING"])["inputs"].reverse()
    elif plant == "one_operand":
        first(g, ns["OP_MATMUL"])["inputs"].pop()
    elif plant == "short_table":
        name = first(g, ns["OP_EMBEDDING"])["inputs"][1]
        g["tensors"][name] = g["tensors"][name][:32]
    elif plant == "short_header":
        g["seq_len"] = 8
    elif plant == "embedding_one_operand":
        first(g, ns["OP_EMBEDDING"])["inputs"].pop()
    elif plant != "none":
        raise SystemExit("unknown plant " + plant)
def read(p):
    g = real(p)
    change(g)
    return g
ns["read_smf_graph"] = read
ns["__name__"] = "__main__"
sys.argv[0] = path
exec(compile("if True:\n" + main, path, "exec"), ns)
