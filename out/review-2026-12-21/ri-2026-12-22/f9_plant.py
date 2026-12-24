"""Runs an export_model.py's own __main__ block with read_smf_graph wrapped so the written file's last op
reads a value nothing produced (an emission defect the file reader refuses). Not a test of the tree;
evidence for finding 9 of the 2026-12-24 review. usage: plant.py <export_model.py> <its arguments...>"""
import sys
path = sys.argv.pop(1)
src = open(path).read()
guard = '\nif __name__ == "__main__":\n'
if src.count(guard) != 1:
    raise SystemExit("plant.py: the script has %d main guards, not one" % src.count(guard))
head, _, main = src.partition(guard)
ns = {"__name__": "export_model", "__file__": path}
exec(compile(head, path, "exec"), ns)
real = ns["read_smf_graph"]
def unrunnable(p):
    graph = real(p)
    graph["ops"][-1]["inputs"][0] = "written_by_nothing"
    return graph
ns["read_smf_graph"] = unrunnable
ns["__name__"] = "__main__"
sys.argv[0] = path
exec(compile("if True:\n" + main, path, "exec"), ns)
