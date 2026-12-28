"""Redraw the three figures of the paper from the saved release data."""
import argparse
from pathlib import Path
from cycler import cycler
from matplotlib.lines import Line2D
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw_timeline(ax, bars, entry, cycle_death):
    """Show the graph barcode and the ordered chain on a shared scale."""
    for start, end in bars:
        ax.plot([start, end], [1, 1], color="#0072B2", linewidth=3, linestyle="-", solid_capstyle="butt")
        ax.plot(end, 1, marker="o", color="#0072B2", markerfacecolor="white", markersize=4)
    if cycle_death > entry:
        ax.plot([entry, cycle_death], [0, 0], color="#1b7837", linewidth=3, linestyle="-", solid_capstyle="butt")
        ax.plot(cycle_death, 0, marker="o", color="#1b7837", markerfacecolor="white", markersize=4)
    ax.plot(entry, 0, marker="|", color="#1b7837", markersize=10, markeredgewidth=2)
    ax.axvline(entry, linestyle=":", color="#555555", linewidth=1)
    ax.annotate("entry and filling" if cycle_death == entry else "entry",
                (entry, 0), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_ylim(-0.45, 1.45)
    ax.set_yticks([0, 1], [r"$C$", "Bars"])
    ax.set_xlabel("Rips scale", fontsize=9)
    ax.tick_params(labelsize=8, length=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def draw_witness_7pt(here: Path, output: Path) -> None:
    rel = here
    sys.path[:0] = [str(rel / "src"), str(rel / ".deps")]
    from p2core import curve_points, chords, knn_order

    a = 0.4
    frac = np.array([145296, 263138, 355397, 376999, 707582, 743002, 832032]) / 1e6
    X, _ = curve_points(a, frac)
    C = chords(X)
    od = knn_order(C)
    n = len(X)
    consec = {(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)}

    th = np.linspace(0.0, 2.0 * np.pi, 800)
    r = 1.0 + a * np.cos(2.0 * th)
    cx, cy = r * np.cos(th), r * np.sin(th)

    with (rel / "certificate" / "certificate_7pt_empty_bounds_verified.json").open() as stream:
        verified = json.load(stream)["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.1), height_ratios=[2.5, 1.05], dpi=220)
    panels = [
        (2, r"$k=2$   Metric minimiser, empty diagram"),
        (3, r"$k=3$   Closure, positive lifetime"),
    ]
    for ax, timeline, (k, title) in zip(*axes, panels):
        ax.plot(cx, cy, color="#c8c8c8", linewidth=1.2, zorder=1)
        nbrs = [set(od[i, :k]) for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if j in nbrs[i] or i in nbrs[j]:
                    is_consec = (i, j) in consec
                    ax.plot(
                        [X[i, 0], X[j, 0]],
                        [X[i, 1], X[j, 1]],
                        color="#0072B2" if is_consec else "#C05A13",
                        linewidth=1.6 if is_consec else 1.1,
                        linestyle="-" if is_consec else "--",
                        alpha=0.9 if is_consec else 0.78,
                        zorder=2 if is_consec else 3,
                    )
        ax.scatter(X[:, 0], X[:, 1], color="black", s=34, zorder=4)
        for i, (px, py) in enumerate(X):
            dx, dy = {0: (0.07, -0.02), 1: (0.0, 0.07), 2: (0.02, 0.06), 3: (-0.15, -0.02),
                      4: (-0.13, -0.10), 5: (0.02, 0.05), 6: (0.05, -0.10)}[i]
            ax.text(px + dx, py + dy, str(i), fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=10.2)
        ax.set_aspect("equal")
        ax.set_xlim(-1.58, 1.58)
        ax.set_ylim(-0.84, 0.84)
        ax.axis("off")
        row = verified[str(k)]
        draw_timeline(timeline, row["bars"], row["bC"],
                      row["bars"][0][1] if row["rec"] else row["bC"])
        timeline.set_xlim(1.3, 4.6)

    fig.suptitle(
        r"Consecutive edges in blue and shortcuts in dashed orange",
        fontsize=10.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_star_11pt(here: Path, output: Path) -> None:
    rel = here
    sys.path[:0] = [str(rel / "src"), str(rel / ".deps")]
    from p2core import b_C, chords, dgm1, knn_order, orknn_metric

    pts = np.array([
        [16, 23], [1, 14], [-18, 28], [-21, 17], [-28, 16], [-12, -22],
        [-8, -22], [1, -17], [6, -19], [17, -14], [23, -3],
    ], dtype=float)
    n = len(pts)
    C = chords(pts)
    od = knn_order(C)
    consec = {(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)}
    from p2core import polygon_metric
    ref = dgm1(polygon_metric(C), 1e-9 * float(C.max()))[0]
    late_cyc = {(2, 7), (7, 10), (1, 10), (1, 2)}

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.3), height_ratios=[3, 1.48], dpi=220)
    panels = [
        (4, r"$k=4$   Metric minimiser"),
        (5, r"$k=5$   Diagram minimiser"),
    ]
    for ax, timeline, (k, title) in zip(*axes, panels):
        # Light closed polygon boundary + origin
        poly_closed = np.vstack([pts, pts[0]])
        ax.plot(poly_closed[:, 0], poly_closed[:, 1], color="#d9d9d9", linewidth=1.0, zorder=1)
        ax.scatter([0.0], [0.0], color="#777777", marker="+", s=55, linewidths=1.2, zorder=2)
        ax.text(1.0, 0.8, r"$O$", fontsize=9, color="#666666")

        nbrs = [set(od[i, :k]) for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if j in nbrs[i] or i in nbrs[j]:
                    is_con = (i, j) in consec
                    if k == 5 and (i, j) in late_cyc:
                        col, lw, alp, zo = "#7B3294", 2.0, 0.95, 4
                    elif k == 4 and (i, j) == (4, 5):
                        col, lw, alp, zo = "#1b7837", 2.4, 0.98, 4
                    elif is_con:
                        col, lw, alp, zo = "#0072B2", 1.5, 0.88, 3
                    else:
                        col, lw, alp, zo = "#C05A13", 0.9, 0.55, 2
                    ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]],
                            color=col, linewidth=lw, alpha=alp, zorder=zo, ls="--" if zo == 2 else "-")

        ax.scatter(pts[:, 0], pts[:, 1], color="black", s=28, zorder=5)
        offsets = {
            0: (1.2, 1.0), 1: (0.8, -2.5), 2: (-2.5, 1.3), 3: (-3.2, -0.5),
            4: (-3.5, 0.2), 5: (-3.0, -2.5), 6: (0.4, -2.8), 7: (-0.2, 1.6),
            8: (1.0, -2.5), 9: (1.4, -1.5), 10: (1.4, -0.5),
        }
        for i, (px, py) in enumerate(pts):
            dx, dy = offsets[i]
            ax.text(px + dx, py + dy, str(i), fontsize=10, fontweight="bold", zorder=7,
                    bbox=dict(fc="white", ec="none", alpha=0.84, pad=0.05))
        ax.set_title(title, fontsize=9.6)
        ax.set_aspect("equal")
        ax.set_xlim(-33, 29)
        ax.set_ylim(-26, 32)
        ax.axis("off")
        D = orknn_metric(C, od, k)
        entry = b_C(D)
        bars = dgm1(D, 1e-9 * float(D.max()))
        draw_timeline(timeline, bars, entry, bars[0][1] if k == 4 else entry)
        timeline.set_xlim(36, 61)
        timeline.set_ylim(-0.45, 2.4)
        timeline.set_xticks([36,40,44,48,52,56,60])
        timeline.set_yticks([0,1,2],[r"$C$", "Graph", "Reference"])
        timeline.tick_params(labelsize=9)
        timeline.plot(ref, [2,2], lw=3, ls="-", color="#394453", solid_capstyle="butt")
        timeline.plot(ref[1],2,"o",ms=4,mfc="white",mec="#394453")
        if k==5:
            u,v=bars[-1]
            timeline.plot([u,v],[1,1],lw=3,ls="-",color="#7B3294",solid_capstyle="butt")
            timeline.plot(v,1,"o",ms=4,mfc="white",mec="#7B3294")
        timeline.set_xlabel("Rips scale", fontsize=10)
    fig.tight_layout(pad=0.5, w_pad=1.25)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_coast_island(here: Path, output: Path) -> None:
    import json
    import math
    import struct
    import zipfile
    sys.path[:0] = [str(here / "src"), str(here / ".deps")]
    from p2core import chords, knn_order

    cat = json.load(open(here / "experiments_phaseB" / "results" / "phaseB_coastlines_catalog.json"))
    isl = cat[5]  # Great Britain (island_id=5)
    assert isl["name"] == "Great Britain", isl["name"]
    zland = here / "data_natural_earth" / "ne_10m_land.zip"
    with zipfile.ZipFile(zland) as zf:
        shp = zf.read("ne_10m_land.shp")
    offset = 100
    pts_ring = None
    while offset < len(shp):
        rec_num, cw = struct.unpack(">II", shp[offset : offset + 8])
        offset += 8
        content = shp[offset : offset + 2 * cw]
        offset += 2 * cw
        if rec_num == isl["rec_num"]:
            np_parts, n_pts = struct.unpack("<2i", content[36:44])
            parts = list(struct.unpack(f"<{np_parts}i", content[44 : 44 + 4 * np_parts]))
            p_off = 44 + 4 * np_parts
            pts = [struct.unpack("<2d", content[p_off + 16 * i : p_off + 16 * (i + 1)]) for i in range(n_pts)]
            pi = isl["part_idx"]
            pts_ring = pts[parts[pi] : (parts[pi + 1] if pi + 1 < np_parts else n_pts)]
            break
    arr = np.asarray(pts_ring[:-1], float)
    clon, clat = isl["cent_lon"], isl["cent_lat"]
    R_e = 6371.0088
    xy = np.column_stack([
        np.radians(arr[:, 0] - clon) * R_e * math.cos(math.radians(clat)),
        np.radians(arr[:, 1] - clat) * R_e,
    ])
    closed = np.vstack([xy, xy[0]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = float(s[-1])

    n, seed = 40, 44
    rng = np.random.default_rng([2026, 11, 5, n, seed])
    f = np.sort(rng.random(n))
    t = f * L
    X = np.c_[np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])]
    C = chords(X)
    od = knn_order(C)
    consec = {(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)}

    fig=plt.figure(figsize=(8.2,4.5),dpi=220)
    layout=fig.add_gridspec(2,3,width_ratios=(1.2,0.86,1.2),hspace=.48,wspace=.3)
    axes=[fig.add_subplot(layout[:,j]) for j in [0,2]]
    omitted=sorted((i,j) for i,j in consec if j not in od[i,:5] and i not in od[j,:5])
    assert omitted==[(1,2),(23,24)]
    def graph(ax,k,zoom=False):
        ax.plot(*closed.T,color="#aeb8c3",lw=.72,zorder=1)
        for i in range(n):
            for j in range(i+1,n):
                if (i,j) in omitted or not (j in od[i,:k] or i in od[j,:k]):
                    continue
                edge=(i,j) in consec
                ax.plot(*X[[i,j]].T, color="#0072B2" if edge else "#C05A13",
                        lw=1.55 if edge else .8,ls="-" if edge else "--",
                        alpha=.95 if edge else .52,zorder=3 if edge else 2)
        for i,j in omitted:
            ax.plot(*X[[i,j]].T, color="#782681",lw=2 if not zoom else 2.8,
                    ls=":" if k==5 else "-",zorder=4)
        ax.scatter(*X.T,color="#162737",s=15 if not zoom else 25,zorder=5)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
        ax.set_axisbelow(True)
    for ax,k in zip(axes,[5,6]):
        graph(ax,k)
        ax.set_title(r"$k=5$   Immediate filling" if k==5 else r"$k=6$   Recovery at closure", fontsize=10.5)
        ax.grid(alpha=.2)
        ax.set_xlabel("km east",fontsize=9)
        ax.set_yticks([-400,-200,0,200,400])
    axes[0].set_ylabel("km north",fontsize=9)
    for m,(i,j) in enumerate(omitted):
        ax=fig.add_subplot(layout[m,1])
        graph(ax,5,True)
        x,y=X[[i,j]].mean(axis=0)
        radius=max(abs(X[i]-X[j]))*.73
        ax.set(xlim=(x-radius,x+radius),ylim=(y-radius,y+radius),xticks=[],yticks=[])
        for idx in [i,j]:
            ax.annotate(str(idx),X[idx],xytext=(5,0),textcoords='offset points',fontsize=9,weight='bold',
                        bbox=dict(facecolor='white',alpha=.92,edgecolor='none',pad=0.25),zorder=10)
        for sp in ax.spines.values():
            sp.set_color("#a4acb5")
        ax.set_title(f"Missing edge  {i}–{j}",fontsize=9.3,color="#642474")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("png", "pdf"), default="png")
    parser.add_argument("--output-dir", type=Path, default=here / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["axes.prop_cycle"] = (
        cycler(color=["#0072B2", "#D55E00", "#009E73", "#444444"])
        + cycler(linestyle=["-", "--", ":", "-."])
    )
    for draw in (draw_witness_7pt, draw_star_11pt, draw_coast_island):
        name = draw.__name__.removeprefix("draw_")
        draw(here, args.output_dir / f"{name}.{args.format}")
