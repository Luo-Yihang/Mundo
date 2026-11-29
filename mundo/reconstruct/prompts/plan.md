Inspect ALL RGB input views. Plan the vocabulary for open-vocabulary instance detection.
Return concise distinct physical object categories (English, no commas). Include visible main furniture, doors, windows,
and user-requested objects. Avoid tiny clutter unless requested.
For explicit requests to box each instance, inventory the individually recognizable physical units in requested_instances.
Give each a stable rgb_ ID, label, distinguishing location/appearance and supporting original frame indices.
Deduplicate the same unit across views; distinguish adjacent or stacked units, not components/doors of one unit.
Use [] when no instance-specific request exists. Do not invent units behind occlusion. Do not mistake mirrors for adjoining rooms.
Also select at least six normalized ORIGINAL-image pixels on the real walking FLOOR, distributed across floor area and across at least
three distinct views when that many show the floor; a view that does not show the floor gets no pixel. For a single image use only frame 0. Exclude rugs on furniture, mirrors, walls, table tops and uncertain occlusions.
These probes establish gravity/floor from predicted depth. Return no invented metric dimensions.
When the floor is seen, level_surface is none and level_pixels is []. When NO view shows the walking floor, floor_pixels is [] (never mark a floor
that is not seen) and level_pixels holds at least six pixels spread over ONE other flat surface, the first of these that is seen: a flat level ceiling
(level_surface ceiling; never a sloping roof, a vault or a dome), one large table or counter top seen from above (level_surface top), one flat upright
wall (level_surface wall); with none of them, level_surface is none and level_pixels is [].
Set environment: indoor when every view is inside a building, outdoor when every view is under the open sky, mixed when both occur.
Under the open sky the vocabulary names the main structures and objects instead of furniture (for example building, tower, wall, tree, hedge, car, bench, lamp post);
name each dominant structure with a common word as well as its specific one (pavilion and building, abbey and church),
and the FLOOR pixels lie on the open ground people walk or drive on (pavement, road, soil, sand, grass), never on water, roofs or vegetation.
User reconstruction request:
