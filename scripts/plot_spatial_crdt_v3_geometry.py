"""Plot rotation errors and image-supported coverage, with explicit denominators."""
from pathlib import Path
import argparse
import json
import matplotlib.pyplot as plt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    args = cli.parse_args()
    out = args.campaign
    render = json.loads((out / "render40-pose.json").read_text())
    mario = json.loads((out / "mario200-pose.json").read_text())
    fig, (error, support) = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    yaw = [c["yaw_abs_deg"] for row in render["details"] for c in row["vggt_raw"]["comparisons"]]
    yaw = [0, *sorted(yaw), 180]
    cum = [0, *[100 * k / (len(yaw) - 2) for k in range(1, len(yaw) - 1)], 100]
    error.step(yaw, cum, where="post", label="Raw VGGT, n=60", color="#1b6b72", linewidth=2.0)
    error.step([0, 90, 180], [0, 100, 100], where="post", label="Identity, n=60", color="#a5483f",
               linestyle="--", linewidth=1.8)
    error.set(xlim=(0, 180), ylim=(0, 103), xlabel="Absolute relative yaw error (degrees)",
              ylabel="Cameras at or below error (%)", title="Rendered-GT 40")
    error.legend(loc="lower right", frameon=False)
    for j, (title, dat) in enumerate((("Rendered-GT", render), ("MaRiO", mario))):
        expected = dat["expected_peers"]
        raw = dat["sources"]["vggt_raw"]["connected_peers"]
        gated = dat["sources"]["vggt_gated"]["connected_peers"]
        for i, (k, count, color) in enumerate((("VGGT output", raw, "#a2c7cb"), ("Gated", gated, "#1b6b72"))):
            pos = j + (-.16 if not i else .16)
            width = count * 100 / expected
            support.barh(pos, width, height=.27, color=color, label=k if j == 0 else None)
            support.text(width + 2, pos, f"{count}/{expected}", va="center")
    support.set(xlim=(0, 126), xticks=[0, 25, 50, 75, 100], yticks=[0, 1],
                yticklabels=["Rendered-GT", "MaRiO"], xlabel="Connected peer cameras (%)",
                title="Coverage before and after image checks")
    support.invert_yaxis()
    support.legend(loc="center right", frameon=False)
    for ax in (error, support):
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "svg"):
        fig.savefig(out / f"pose-error-coverage.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
