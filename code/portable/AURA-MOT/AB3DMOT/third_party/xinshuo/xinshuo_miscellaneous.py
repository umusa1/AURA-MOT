import sys, time

def merge_listoflist(list_of_lists):
    out = []
    for lst in list_of_lists:
        out.extend(lst)
    return out

def print_log(msg, log_file=None, also_print=True, with_time=True):
    s = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}" if with_time else str(msg)
    if also_print:
        print(s)
        sys.stdout.flush()
    if log_file:
        with open(log_file, "a") as f:
            f.write(s + "\n")
