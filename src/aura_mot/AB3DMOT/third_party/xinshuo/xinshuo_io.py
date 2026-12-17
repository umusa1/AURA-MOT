import os, glob

def fileparts(path):
    d = os.path.dirname(path)
    b = os.path.basename(path)
    name, ext = os.path.splitext(b)
    return d, name, ext

def mkdir_if_missing(dirname):
    if dirname and not os.path.exists(dirname):
        os.makedirs(dirname, exist_ok=True)
    return dirname

def is_path_exists(path):
    return os.path.exists(path)

def load_list_from_folder(folder, ext_filter=None):
    if not os.path.isdir(folder):
        return []
    if ext_filter is None:
        # all files (recursive)
        return sorted([p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True) if os.path.isfile(p)])
    exts = {e.lower() for e in ext_filter}
    out = []
    for root, _, names in os.walk(folder):
        for n in names:
            if os.path.splitext(n)[1].lower() in exts:
                out.append(os.path.join(root, n))
    return sorted(out)

def load_txt_file(path):
    with open(path, "r") as f:
        return [line.rstrip("\n") for line in f]

def save_txt_file(lines, path):
    mkdir_if_missing(os.path.dirname(path))
    with open(path, "w") as f:
        if isinstance(lines, (list, tuple)):
            for x in lines:
                f.write(f"{x}\n")
        else:
            f.write(str(lines))
