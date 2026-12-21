"""Tables: a grid reconstructed from boxes that touch each other (merged cells become rowspan/colspan)."""


def adjacent(a, b, gap=7):
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    ox = min(ax1, bx1) - max(ax0, bx0)
    oy = min(ay1, by1) - max(ay0, by0)
    gx = max(ax0, bx0) - min(ax1, bx1)
    gy = max(ay0, by0) - min(ay1, by1)
    # side by side: small horizontal gap and real vertical overlap; stacked: the same the other way round
    if oy > 0.3 * min(ay1 - ay0, by1 - by0) and gx <= gap:
        return True
    if ox > 0.3 * min(ax1 - ax0, bx1 - bx0) and gy <= gap:
        return True
    return False


def cluster_edges(vals, tol=7):
    vals = sorted(vals)
    out = []
    for v in vals:
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [sum(c) / len(c) for c in out]


def find_tables(boxes, min_cells=3):
    n = len(boxes)
    parent = list(range(n))

    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if adjacent(boxes[i], boxes[j]):
                parent[f(i)] = f(j)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(boxes[i])
    tables = []
    for g in groups.values():
        if len(g) < min_cells:
            continue
        xs = cluster_edges([b["bbox"][0] for b in g] + [b["bbox"][2] for b in g])
        ys = cluster_edges([b["bbox"][1] for b in g] + [b["bbox"][3] for b in g])

        def idx(arr, v):
            return min(range(len(arr)), key=lambda k: abs(arr[k] - v))

        cells = []
        for b in g:
            c0, c1 = idx(xs, b["bbox"][0]), idx(xs, b["bbox"][2])
            r0, r1 = idx(ys, b["bbox"][1]), idx(ys, b["bbox"][3])
            cells.append(dict(box=b, r0=r0, r1=r1, c0=c0, c1=c1))
        cover = sum(
            (xs[c["c1"]] - xs[c["c0"]]) * (ys[c["r1"]] - ys[c["r0"]]) for c in cells
        )
        total = (xs[-1] - xs[0]) * (ys[-1] - ys[0])
        if total <= 0 or cover / total < 0.85:
            continue
        # at least 2 rows and 2 columns, and at least one cell that is shared across rows or columns or a regular grid
        if len(ys) < 3 or len(xs) < 3:
            continue
        # a real table tiles its area: no cell may contain or overlap another, and no cell may be the whole table
        nrow, ncol = len(ys) - 1, len(xs) - 1
        if (
            any(
                (c["r1"] - c["r0"]) >= 0.8 * nrow and (c["c1"] - c["c0"]) >= 0.8 * ncol
                for c in cells
            )
            and len(cells) > 1
        ):
            continue
        overl = False
        for i_, a_ in enumerate(cells):
            for b_ in cells[i_ + 1 :]:
                A, B = a_["box"]["bbox"], b_["box"]["bbox"]
                ix = max(0, min(A[2], B[2]) - max(A[0], B[0]))
                iy = max(0, min(A[3], B[3]) - max(A[1], B[1]))
                if ix * iy > 0.2 * min(
                    (A[2] - A[0]) * (A[3] - A[1]), (B[2] - B[0]) * (B[3] - B[1])
                ):
                    overl = True
        if overl:
            continue
        tables.append(
            dict(
                xs=xs,
                ys=ys,
                cells=cells,
                bbox=[int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])],
                cover=cover / total,
            )
        )
    return tables


def table_markdown(t):
    nr, nc = len(t["ys"]) - 1, len(t["xs"]) - 1
    lines = []
    for c in sorted(t["cells"], key=lambda c: (c["r0"], c["c0"])):
        rs, cs = c["r1"] - c["r0"], c["c1"] - c["c0"]
        span = (f" rowspan={rs}" if rs > 1 else "") + (
            f" colspan={cs}" if cs > 1 else ""
        )
        lines.append(f"  row {c['r0']+1}, col {c['c0']+1}{span}: {c['box']['text']}")
    return (
        f"TABLE {nr} rows x {nc} columns at [x{t['bbox'][0]}-{t['bbox'][2]} y{t['bbox'][1]}-{t['bbox'][3]}]\n"
        + "\n".join(lines)
    )
