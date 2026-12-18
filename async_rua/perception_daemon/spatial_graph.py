"""Tabletop topology in base coordinates (+x right, +y away from the viewer)."""
from itertools import combinations

from async_rua.contracts.types_v3 import SceneObjectV3


def annotate_relations(objects: list[SceneObjectV3]) -> list[SceneObjectV3]:
    """Annotate in place. Only consider neighbours on the same level for between."""
    for obj in objects:
        rel = obj.relations
        rel.clear()
        if obj.status == "stale":
            continue
        x, y, z = obj.pos_xyz
        w, d, h = obj.bbox_xyz
        peers = []
        for other in objects:
            if obj is other or other.status == "stale":
                continue
            ox, oy, oz = other.pos_xyz
            ow, od, oh = other.bbox_xyz
            dx, dy = ox-x, oy-y
            key = other.short_id
            top = other.top_z if other.top_z is not None else oz+oh/2
            if (z > oz and abs(z-h/2-top) <= .015 and
                    abs(dx) <= ow/2 + .01 and abs(dy) <= od/2 + .01):
                rel.append("on:" + key)
                continue
            if dx > max(.01, (ow+w)/4):
                rel.append("left_of:" + key)
            if dy > max(.01, (od+d)/4):
                rel.append("front_of:" + key)
            if abs((z-h/2) - (oz-oh/2)) < .025 and dx*dx + dy*dy > .0004:
                peers.append((key, dx, dy))
        for (a, ax, ay), (b, bx, by) in combinations(sorted(peers), 2):
            # Opposite rays within ~17 degrees, including diagonal layouts.
            dot = ax*bx + ay*by
            if dot < 0 and abs(ax*by-ay*bx) <= -.3*dot:
                rel.append(f"between({a},{b})")
    return objects
