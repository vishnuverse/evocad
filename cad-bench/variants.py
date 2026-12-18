"""Authored CadQuery construction variants and independent geometry expectations."""

from dataclasses import dataclass
from math import cos, pi, sin
from textwrap import dedent

from check import void_probes


@dataclass(frozen=True)
class Profile:
    description: str
    dimensions: dict
    edit: str
    body: str

    def program(self, dimensions):
        declarations = "\n".join(f"{key} = {dimensions[key]!r}" for key in self.dimensions)
        return f"import cadquery as cq\nimport math\n\n{declarations}\n\n{dedent(self.body).strip()}\n"


PLATE = '''
    stock = cq.Workplane("XY").box(length, width, thickness, centered=False)
'''
BRACKET = '''
    base = cq.Workplane("XY").box(foot, width, thickness, centered=False)
    upright = cq.Workplane("XY").box(thickness, width, height, centered=False)
    stock = base.union(upright)
'''
RING = '''
    stock = cq.Workplane("XY").circle(outer / 2).circle(bore / 2).extrude(thickness)
'''
BLOCK = '''
    stock = cq.Workplane("XY").box(length, width, height, centered=False)
'''
PROFILES = {
    "plate_slot": Profile(
        "Make a plate of {length} mm along X, {width} mm along Y and {thickness} mm thick, from the origin into positive axes. Cut one centered X-aligned capsule through Z, overall length {slot_length} mm and width {slot_width} mm.",
        dict(length=103, width=50, thickness=7, slot_length=37, slot_width=10), "length",
        PLATE + '''
    cutter = cq.Workplane("XY").center(length / 2, width / 2).slot2D(slot_length, slot_width).extrude(thickness)
    result = stock.cut(cutter)
'''),
    "plate_slot_pair": Profile(
        "Create a {length} by {width} by {thickness} mm plate extending along positive X, Y and Z from the origin. Cut two identical through-slots aligned along X, each a capsule {slot_length} mm long overall and {slot_width} mm wide. Both centers are halfway along X and offset {offset} mm to either side of the Y midpoint.",
        dict(length=128, width=72, thickness=8, slot_length=39, slot_width=9, offset=15), "length",
        PLATE + '''
    result = stock
    for side in (-1, 1):
        cutter = cq.Workplane("XY").center(length / 2, width / 2 + side * offset)
        result = result.cut(cutter.slot2D(slot_length, slot_width).extrude(thickness))
'''),
    "bracket_upright_slot": Profile(
        "Build a square L bracket with a foot of {foot} mm in X and {width} mm in Y starting at the origin. The upright at X=0 reaches Z={height} mm. Both legs are {thickness} mm thick and extend into positive axes. Cut a horizontal capsule along Y through the upright, {slot_length} mm overall by {slot_width} mm, centered at mid-width and {inset} mm below the top.",
        dict(foot=67, width=55, thickness=6, height=51, slot_length=23, slot_width=8, inset=13), "height",
        BRACKET + '''
    plane = cq.Workplane("YZ", origin=(0, width / 2, height - inset))
    result = stock.cut(plane.slot2D(slot_length, slot_width).extrude(thickness))
'''),
    "bracket_foot_holes": Profile(
        "Produce an L bracket with a {foot} mm X by {width} mm Y foot from the origin and an upright at X=0 reaching Z={height} mm. Both legs have thickness {thickness} mm and occupy positive axes. The upright is unperforated. Drill two vertical through-holes of diameter {hole} mm in the foot, {inset} mm from its far X edge, at one quarter and three quarters of its Y width.",
        dict(foot=77, width=49, thickness=7, height=63, hole=8, inset=14), "foot",
        BRACKET + '''
    holes = cq.Workplane("XY").pushPoints([(foot - inset, width / 4), (foot - inset, 3 * width / 4)])
    result = stock.cut(holes.circle(hole / 2).extrude(thickness))
'''),
    "flange_six_bolts": Profile(
        "Make an XY flange centered on Z from Z=0 to Z={thickness} mm, with outside diameter {outer} mm and concentric through bore {bore} mm. Six Ø{hole} mm through-holes have axes equally spaced around the center starting at +X, with their centers {inset} mm inside the outside radius.",
        dict(outer=112, thickness=12, bore=28, hole=7, inset=14), "outer",
        RING + '''
    radius = outer / 2 - inset
    centers = [(radius * math.cos(i * math.pi / 3), radius * math.sin(i * math.pi / 3)) for i in range(6)]
    result = stock.cut(cq.Workplane("XY").pushPoints(centers).circle(hole / 2).extrude(thickness))
'''),
    "flange_seal_groove": Profile(
        "Make a flange with outside diameter {outer} mm, through bore diameter {bore} mm and thickness {thickness} mm. Center it on Z with its bottom at Z=0. Cut a top annular groove {depth} mm deep. Its radial centerline is {inset} mm inward from the outer radius and the groove is {groove} mm wide radially. Leave the remaining ring solid.",
        dict(outer=103, thickness=16, bore=33, depth=4, inset=13, groove=6), "outer",
        RING + '''
    mid = outer / 2 - inset
    plane = cq.Workplane("XY", origin=(0, 0, thickness - depth))
    groove_tool = plane.circle(mid + groove / 2).circle(mid - groove / 2).extrude(depth)
    result = stock.cut(groove_tool)
'''),
    "shaft_three_steps": Profile(
        "Turn a solid coaxial shaft centered on Z, starting at Z=0, overall length {length} mm. From bottom to top the first 45% has diameter {major} mm, the next 30% has diameter {middle} mm, and the last 25% has diameter {minor} mm. Leave square shoulders.",
        dict(length=123, major=36, middle=26, minor=17), "length",
        '''
    first = cq.Workplane("XY").circle(major / 2).extrude(length * 0.45)
    second = cq.Workplane("XY", origin=(0, 0, length * 0.45)).circle(middle / 2).extrude(length * 0.30)
    third = cq.Workplane("XY", origin=(0, 0, length * 0.75)).circle(minor / 2).extrude(length * 0.25)
    result = first.union(second).union(third)
'''),
    "shaft_through_bore": Profile(
        "Create a stepped tube on the Z axis, from Z=0 to {length} mm. The lower 55% has outside diameter {major} mm and the upper 45% has outside diameter {minor} mm. Bore a concentric Ø{bore} mm hole through its full length. Use a square shoulder.",
        dict(length=111, major=39, minor=26, bore=10), "length",
        '''
    lower = cq.Workplane("XY").circle(major / 2).extrude(length * 0.55)
    upper = cq.Workplane("XY", origin=(0, 0, length * 0.55)).circle(minor / 2).extrude(length * 0.45)
    cutter = cq.Workplane("XY").circle(bore / 2).extrude(length)
    result = lower.union(upper).cut(cutter)
'''),
    "block_pocket_pair": Profile(
        "Machine a {length} by {width} by {height} mm block extending into positive X, Y and Z from the origin. Cut two top blind pockets, each {pocket_x} mm in X by {pocket_y} mm in Y and {depth} mm deep. Both are centered in Y; their centers are at one quarter and three quarters of stock length in X. Keep corners square.",
        dict(length=113, width=58, height=22, pocket_x=24, pocket_y=15, depth=7), "length",
        BLOCK + '''
    result = stock
    for fraction in (0.25, 0.75):
        center = (length * fraction, width / 2, height - depth)
        cutter = cq.Workplane("XY", origin=center).rect(pocket_x, pocket_y).extrude(depth)
        result = result.cut(cutter)
'''),
    "block_through_window": Profile(
        "Make a {length} by {width} by {height} mm block from the origin into positive X, Y and Z. Cut an axis-aligned rectangular window straight through Z. Leave a {rim_x} mm end wall at both X sides and a {rim_y} mm side wall at both Y sides. Use square corners.",
        dict(length=92, width=56, height=21, rim_x=17, rim_y=11), "length",
        BLOCK + '''
    plane = cq.Workplane("XY").center(length / 2, width / 2)
    cutter = plane.rect(length - 2 * rim_x, width - 2 * rim_y).extrude(height)
    result = stock.cut(cutter)
'''),
}

HOLDOUT_GROUPS = {
    "plate_slot_pair", "bracket_foot_holes", "flange_seal_groove",
    "shaft_through_bore", "block_through_window",
}


def slot_probes(center, length, width, axis, depth):
    """Probe either side of both rounded ends and the straight sidewalls."""
    probes = []
    for end in (0.2, depth - 0.2):
        for direction, radius in enumerate((length / 2, width / 2)):
            for sign in (-1, 1):
                for delta, material in ((-0.05, False), (0.05, True)):
                    planar = list(center)
                    planar[direction] += sign * (radius + delta)
                    planar.insert(axis, end)
                    probes.append((tuple(planar), material))
    return probes


def rectangular_probes(x, y, half_x, half_y, floor, top):
    levels = (floor + 0.1, top - 0.1)
    probes = [((x, y, floor - 0.05), True)] if floor else []
    for level in levels:
        for sign in (-1, 1):
            probes.extend([
                ((x + sign * (half_x - .05), y, level), False),
                ((x + sign * (half_x + .05), y, level), True),
                ((x, y + sign * (half_y - .05), level), False),
                ((x, y + sign * (half_y + .05), level), True),
            ])
    return probes


def expectation(group, p):
    """Analytic bounds, volume and feature probes independent of the CAD construction."""
    t = p.get("thickness")
    if group.startswith("plate"):
        l, w, sl, sw = (p[k] for k in ("length", "width", "slot_length", "slot_width"))
        offset = p.get("offset")
        centers = [w/2] if offset is None else [w/2-offset, w/2+offset]
        slot_area = (sl - sw) * sw + pi * (sw/2)**2
        return (0,l,0,w,0,t), (l*w-len(centers)*slot_area)*t, [
            probe for y in centers for probe in slot_probes((l/2,y),sl,sw,2,t)
        ]
    if group.startswith("bracket"):
        foot,w,h = (p[k] for k in ("foot","width","height"))
        if group == "bracket_upright_slot":
            sl, sw = p["slot_length"], p["slot_width"]
            hole_area = (sl-sw)*sw+pi*(sw/2)**2
            probes = slot_probes((w/2,h-p["inset"]),sl,sw,0,t)
        else:
            hole_area=2*pi*(p["hole"]/2)**2
            probes=[probe for y in (w/4,3*w/4)
                    for probe in void_probes((foot-p["inset"],y,0),p["hole"],t,2)]
        probes.extend([((t/2,w/2,h-.1),True),((foot-.1,w/2,t/2),True),
                       ((foot-.1,w/2,h-.1),False)])
        return (0,foot,0,w,0,h), (foot*w+(h-t)*w-hole_area)*t, probes
    if group.startswith("flange"):
        r=p["outer"]/2; mid=r-p["inset"]
        volume=pi*(r*r-(p["bore"]/2)**2)*t
        probes=list(void_probes((0,0,0),p["bore"],t,2))
        if group == "flange_six_bolts":
            volume-=6*pi*(p["hole"]/2)**2*t
            for i in range(6):
                probes.extend(void_probes((mid*cos(i*pi/3),mid*sin(i*pi/3),0),p["hole"],t,2))
        else:
            outer, inner = mid+p["groove"]/2,mid-p["groove"]/2
            volume-=pi*(outer**2-inner**2)*p["depth"]
            floor=t-p["depth"]
            for x,y in ((1,0),(-1,0),(0,1),(0,-1)):
                for radius,material in ((inner-.05,True),(inner+.05,False),
                                        (outer-.05,False),(outer+.05,True)):
                    probes.append(((x*radius,y*radius,t-.1),material))
                probes.extend([((x*mid,y*mid,floor-.05),True),((x*mid,y*mid,floor+.05),False)])
        return (-r,r,-r,r,0,t),volume,probes
    if group.startswith("shaft"):
        l=p["length"]; r=p["major"]/2
        if group == "shaft_three_steps":
            segments=[(0,.45*l,r),(.45*l,.75*l,p["middle"]/2),(.75*l,l,p["minor"]/2)]
            probes=[((0,0,l/2),True)]
            bore_volume=0
        else:
            segments=[(0,.55*l,r),(.55*l,l,p["minor"]/2)]
            probes=list(void_probes((0,0,0),p["bore"],l,2))
            bore_volume=pi*(p["bore"]/2)**2*l
        volume=sum(pi*radius**2*(end-start) for start,end,radius in segments)-bore_volume
        for start,end,radius in segments:
            for z in (start+.05,end-.05):
                probes.extend([((radius-.05,0,z),True),((radius+.05,0,z),False)])
        return (-r,r,-r,r,0,l),volume,probes
    l,w,h=(p[k] for k in ("length","width","height"))
    if group == "block_pocket_pair":
        px,py,d=(p[k] for k in ("pocket_x","pocket_y","depth"))
        probes=[probe for x in (l/4,3*l/4) for probe in rectangular_probes(x,w/2,px/2,py/2,h-d,h)]
        return (0,l,0,w,0,h),l*w*h-2*px*py*d,probes
    if group == "block_through_window":
        px,py=l-2*p["rim_x"],w-2*p["rim_y"]
        return (0,l,0,w,0,h),(l*w-px*py)*h,rectangular_probes(l/2,w/2,px/2,py/2,0,h)
    raise ValueError(f"unknown construction group: {group}")
