import os

dataset_path = "dataset/PlantVillage"

classes = os.listdir(dataset_path)

print("\nNumber of classes:", len(classes))

print("\nDisease Classes:\n")

for cls in classes:
    print(cls)