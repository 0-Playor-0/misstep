import os, re, sys, json
from multiprocessing import Pool
ROOT = "/home/user/data/mathwriting-2024"
PAT = re.compile(r'<annotation type="normalizedLabel">(.*?)</annotation>', re.S)
def read(path):
    with open(path, encoding="utf-8") as f:
        head = f.read(1500)
    m = PAT.search(head)
    return os.path.basename(path)[:-6], (m.group(1) if m else None)
TOK = re.compile(r"\\[a-zA-Z]+|\S")
ALLOWED = set(list("0123456789abcdefghijkmnpqrstuvwxyz") + list("+-=<>()|/.^{},") + ["\\frac", "\\sqrt", "\\cdot", "\\times", "\\div", "\\pm", "\\le", "\\ge", "\\leq", "\\geq", "-"])
def ok(lab):
    if not lab:
        return False
    lab = lab.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    toks = TOK.findall(lab)
    return 1 <= len(toks) <= 40 and all(t in ALLOWED for t in toks)
if __name__ == "__main__":
    out = {}
    for split in ["train", "valid", "test", "synthetic"]:
        files = [os.path.join(ROOT, split, f) for f in os.listdir(os.path.join(ROOT, split))]
        with Pool(4) as p:
            labs = p.map(read, files, chunksize=500)
        keep = {k: v.replace("&lt;", "<").replace("&gt;", ">") for k, v in labs if ok(v)}
        out[split] = keep
        print(split, len(files), "kept", len(keep))
    json.dump(out, open("/home/user/hw/kept_labels.json", "w"))
    import random
    for s in ["train", "test"]:
        print(s, random.Random(0).sample(list(out[s].values()), 15))
