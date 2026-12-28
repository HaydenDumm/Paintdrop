"""Changes values inside a JSON text and leaves every other character where it was: numbers, spacing, unknown keys, the order of things."""
import json, re
from json.decoder import scanstring
SPACE = re.compile(r'\s*'); PLAIN = re.compile(r'[^\s,\]}]+')

class Node:
    """A value and where it stands in the text. kids: [(start of the entry, key or None, Node), ...]"""
    def __init__(s, a): s.a, s.b, s.value, s.kids = a, a, None, []
def scan(t, i=0):
    i = SPACE.match(t, i).end(); n = Node(i); c = t[i]
    if c in '{[':
        i = SPACE.match(t, i + 1).end()
        while t[i] not in '}]':
            a, key = i, None
            if c == '{': key, i = scanstring(t, i + 1); i = SPACE.match(t, i).end() + 1
            k = scan(t, i); n.kids.append((a, key, k)); i = SPACE.match(t, k.b).end()
            if t[i] == ',': i = SPACE.match(t, i + 1).end()
        n.b = i + 1; n.value = {q: k.value for _, q, k in n.kids} if c == '{' else [k.value for _, _, k in n.kids]
    elif c == '"': n.value, n.b = scanstring(t, i + 1)
    else: n.b = PLAIN.match(t, i).end(); n.value = json.loads(t[i:n.b])
    return n

def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool): return a is b
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)): return len(a) == len(b) and all(map(same, a, b))
    return a == b
def pair(old, new):
    """Which old entry each entry of a list of another length comes from: equal ones first, what lies between them in order."""
    import difflib
    out = [None] * len(new); f = lambda q: [json.dumps(v, sort_keys=True) for v in q]
    for what, a0, a1, b0, b1 in difflib.SequenceMatcher(None, f(old), f(new), False).get_opcodes():
        for a, b in zip(range(a0, a1), range(b0, b1)): out[b] = a
    return out
def write(t, n, new):
    """The text of new, taking over from the old text whatever did not change."""
    dump = lambda v: json.dumps(v, ensure_ascii=False)
    if same(n.value, new): return t[n.a:n.b]
    if isinstance(new, dict) and isinstance(n.value, dict):
        have = {k: (a, q) for a, k, q in n.kids}; items = [(a, t[a:q.a] + write(t, q, new[k])) for k, (a, q) in have.items() if k in new] + [(None, dump(k) + ': ' + dump(v)) for k, v in new.items() if k not in have]
    elif isinstance(new, (list, tuple)) and isinstance(n.value, list):
        frm = range(len(new)) if len(new) == len(n.kids) else pair(n.value, new); items = [(None, dump(v)) if i is None else (n.kids[i][0], write(t, n.kids[i][2], v)) for i, v in zip(frm, new)]
    else: return dump(new)
    k = n.kids; big = any(isinstance(v, dict) for v in new) if isinstance(new, (list, tuple)) else False # parts stand on lines of their own, dots do not
    if not k: return t[n.a] + ('\n  ' if big else '') + (',\n  ' if big else ', ').join(s for _, s in items) + ('\n ' if big else '') + t[n.b - 1]
    before = {k[i][0]: t[k[i - 1][2].b:k[i][0]] for i in range(1, len(k))}; usual = before.get(k[-1][0], ', ' if not big else ',' + (t[n.a + 1:k[0][0]] or ' ')); out = t[n.a:k[0][0]]
    for i, (a, s) in enumerate(items): out += (before.get(a, usual) if i else '') + s
    return out + t[k[-1][2].b:n.b]
def patch(text, new):
    n = scan(text); out = text[:n.a] + write(text, n, new) + text[n.b:]
    return out if same(json.loads(out), json.loads(json.dumps(new))) else json.dumps(new, ensure_ascii=False, indent=1) # a key given twice, for example
