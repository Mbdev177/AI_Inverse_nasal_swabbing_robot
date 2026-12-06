import json

# New recorded points, joints 1 to 8
points = {
    "initial":    [2033, 1007, 2173, 3005, 1851, 1783, 2158, 2151],
    "above_tool": [2975, 2170, 2976, 1054,  876, 1084, 2960, 2151],
    "at_tool":    [2989, 2434, 2920,  950,  848, 1082, 2960, 2151],
    "grasp":      [2989, 2434, 2920,  950,  848, 1082, 2960, 1464],
    "lift":       [2989, 2083, 2878, 1073,  831, 1080, 3131, 1464],
    "near_nose":  [2035, 1697, 3191, 1243,  821, 1945, 3214, 1464],
    "home":       [2032, 1009, 1951, 3090,  801, 1926, 3189, 1464],
}

poses = []
for name, values in points.items():
    old = values[6]
    values[6] = min(max(old, 1180), 2920)  # keep joint 7 inside 1158..2938
    if values[6] != old:
        degrees = (values[6] - old) * 360 / 4096
        print(f"{name}: joint 7 changed {old} -> {values[6]} ({degrees:+.0f} degrees)")
    poses.append({"name": name, "joints": {str(i): v for i, v in enumerate(values, 1)}})

with open("poses_spot1.json", "w") as f:
    json.dump(poses, f, indent=2)
print("Wrote poses_spot1.json with", len(poses), "points")