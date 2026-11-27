from nuscenes.nuscenes import NuScenes

nusc = NuScenes(
    version="v1.0-mini",
    dataroot="data/raw/nuscenes",
    verbose=True
)

#Explore scenes
print("\n NUmber of Scenes:", len(nusc.scene))

#get the first scene
scene = nusc.scene[0]

print("\nScene name:",scene["name"])
print("\nScene description:",scene["description"])

#Get the first sample of this scene
sample = nusc.get(
    "sample",
    scene["first_sample_token"]
)

print("\nSensor channels:")

for channel, token in sample["data"].items():
    print(channel, "->", token)