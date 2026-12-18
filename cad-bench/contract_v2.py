"""Contract v2: the unchanged v1 request plus CadQuery 2.7 API constraints."""

from baseline import request_for as request_v1

# Plane names are the keys of cadquery.occ_impl.geom.Plane.named in CadQuery 2.7.0.
API_CONSTRAINTS = (
    "API constraints (CadQuery 2.7):\n"
    '- Plane name strings accepted by cq.Workplane(): "XY", "YZ", "ZX", "XZ", "YX", "ZY", '
    '"front", "back", "left", "right", "top", "bottom".\n'
    "- Import only cadquery; no other third-party imports.\n"
    "- Output bare Python only: no markdown code fence, and no prose before or after the program.\n"
    "- Keep the program under 80 lines."
)


def request_for(case):
    return f"{request_v1(case)}\n\n{API_CONSTRAINTS}"
